"""Signed reciprocal order masses for XY periodic cells and external lattices."""

from dataclasses import dataclass
import math

import numpy as np
import xarray as xr

from ._beam import BeamFrame
from ._detector_geometry import HC_EV_NM
from ._morphology_hdf5 import json_record
from .backends._cupy_energy_basis import build_energy_basis
from .backends._cupy_rays import _cross_powers, _polarized_field
from .backends._cupy_structure_fields import occupied_tensor, signed_tensor, spatial_basis
from .backends._cupy_structure_options import check_morphology, check_options, host_coefficients
from .backends.cupy_rsoxs import require_cupy_modules
from . import structure


@dataclass(frozen=True)
class Periodic:
    vectors_nm: tuple | None
    basis: tuple
    sites: int


def periodic_lattice(*, vectors_nm, fractional_basis=None):
    """Declare a planar external lattice and a basis of identical motifs."""
    settings = dict(structure.lattice(vectors_nm=vectors_nm, repeats=(1, 1),
                                     fractional_basis=fractional_basis).parameters)
    vectors = settings["vectors_nm"]
    if any(row[2] != 0. for row in vectors) or np.linalg.cond(np.asarray(vectors)[:, :2]) > 1e8:
        raise ValueError("Ideal orders require well-conditioned translation vectors in specimen XY.")
    return Periodic(vectors, settings["fractional_basis"], len(settings["fractional_basis"]))


def repeat_cell(*, axes="xy", sites_per_cell=1, ideal=True):
    """Use the entire unpadded input as one periodic fundamental cell."""
    if axes != "xy" or ideal is not True:
        raise ValueError("Ideal periodic voxel cells currently repeat in XY.")
    sites = structure._counts(sites_per_cell, 1)[0]
    return Periodic(None, (), sites)


def reciprocal_orders(vectors, rho_cap):
    vectors = np.asarray(vectors, dtype=np.float64)
    reciprocal = 2*np.pi*np.linalg.solve(vectors @ vectors.T, vectors)
    large_bounds = np.ceil(np.linalg.norm(vectors, axis=1)*rho_cap/(2*np.pi))
    if not np.isfinite(large_bounds).all() or ((2*large_bounds+1).prod() > 250_000):
        raise ValueError("Order enumeration exceeds the bounded signed grid. Reduce the requested acceptance.")
    bounds = large_bounds.astype(int)
    counts = 2*bounds+1
    indices = np.indices(tuple(counts)).reshape(2, -1).T-bounds
    nonforward = np.any(indices != 0, axis=1)
    indices = indices[nonforward]
    g = indices @ reciprocal
    rho = np.linalg.norm(g, axis=1)
    inside = rho <= rho_cap
    return indices[inside], g[inside], rho[inside], float(np.linalg.norm(np.cross(*vectors)))


def _layers(cp, basis, index, g, lateral, qz, shape, pitch):
    gy, gx = lateral.T
    z, y, x = shape
    reflect = gx < 0
    yy = cp.where(reflect, -gy, gy) % y
    values = basis.values[:, :, yy, cp.abs(gx)]
    values = cp.where(reflect[None, None, :], values.conj(), values)
    centered_z = pitch*(cp.arange(z)-(z-1)/2)
    phase_z = cp.exp(-1j*centered_z[:, None]*qz)
    transformed = cp.einsum("rzn,zn->rn", values, phase_z)
    lateral_center_nm = pitch*cp.asarray(((x-1)/2, (y-1)/2))
    transformed *= cp.exp(1j*(g[:, :2] @ lateral_center_nm))
    return basis.coefficients[index].astype(cp.complex128) @ transformed


def orders(morphology, periodic, *, host, q_max_nm_inv, normalization="per_site"):
    """Compute signed complex order tensors and their integrated optical masses."""
    if not isinstance(periodic, Periodic):
        raise ValueError("Use an ideal external lattice or repeat_cell to request signed orders.")
    if normalization not in ("per_site", "per_cell"):
        raise ValueError("Choose per_site or per_cell normalization.")
    if morphology.backend != "cupy-rsoxs":
        raise ValueError("Signed orders require the cupy-rsoxs backend.")
    opts = morphology._backend_options
    check_options(opts)
    check_morphology(morphology, host)
    if (opts.get("k_in", (0., 0., 1.)) != (0., 0., 1.) or opts.get("powder", "none") != "none"
            or any(key in opts for key in ("sample_rotation_angles", "structure_factor", "detector", "q_max",
                                           "virtual_z_pad_to", "virtual_3d_pad_to", "interpolation"))):
        raise ValueError("Signed orders require an unpadded, normal-incidence unit motif and explicit order acceptance.")
    if not (isinstance(host, int) and host > 0 or host in ("vacuum", "already_excess")):
        raise ValueError("Choose an isotropic material ID, 'vacuum' or 'already_excess'.")
    if isinstance(host, int):
        morphology.check_materials()
    cap = structure._positive(q_max_nm_inv, "q_max_nm_inv")
    runtime = morphology._backend_runtime
    runtime._validate_supported_config(morphology)
    from .backends._cupy_materials import validate_material_metadata
    shape = tuple(morphology.NumZYX)
    validate_material_metadata(morphology, shape)
    energies = tuple(map(float, morphology.Energies))
    pitch = float(morphology.PhysSize)
    vectors = np.asarray(periodic.vectors_nm if periodic.vectors_nm is not None else
                         ((shape[2]*pitch, 0, 0), (0, shape[1]*pitch, 0)))
    max_k = 2*np.pi*max(energies)/HC_EV_NM
    indices, g, rho, area = reciprocal_orders(vectors, min(cap, max_k))
    cp, _ = require_cupy_modules()
    recorder = runtime._segment_recorder(morphology, cp)
    lateral_grid = g[:, [1, 0]] / (2*np.pi / (pitch*np.asarray(shape[1:])))
    lateral = np.rint(lateral_grid).astype(int)
    native = np.all(np.abs(lateral_grid-lateral) <= 2e-10, axis=1)
    native &= np.all(np.abs(lateral) <= np.asarray(shape[1:])//2, axis=1)
    support_lateral = np.all(np.abs(g[:, :2]) <= (np.pi/pitch), axis=1)
    native &= support_lateral
    external = ~native & support_lateral
    host_column = host_coefficients(morphology, host, energies)
    if native.any():
        mats = runtime._runtime_material_views(morphology, cp, required_components=tuple(range(6)))
        layer_basis = build_energy_basis(runtime, morphology, cp, mats, energies, None, "compact_r2c",
                                         recorder.execution, recorder=recorder, raw_dc=True, layer_spectra=True,
                                         host_optical=host_column, layer_components=tuple(range(6)))
    if external.any():
        if math.prod(shape)*np.count_nonzero(external) > 2**28:
            raise ValueError("Targeted off-grid order sums exceed the bounded work model. Reduce the order acceptance.")
        direct_basis = spatial_basis(runtime, morphology, cp, energies, host_column, recorder)
    e0 = np.asarray(BeamFrame.build(polarization=opts.get("polarization"),
                                   angle_deg=opts.get("polarization_angle_deg", morphology.EAngleRotation[0])).electric_field)
    e1 = np.cross((0, 0, 1), e0)
    beta = np.arctan2(g @ e1, g @ e0)
    factor = (2*np.pi)**2 / area / (periodic.sites if normalization == "per_site" else 1)
    amplitude = np.full((len(energies), len(g), 6), np.nan+1j*np.nan, dtype=np.complex128)
    q_depth = np.full((len(energies), len(g)), np.nan)
    absolute = q_depth.copy()
    h0, hc, hs, fixed = (q_depth.copy() for _ in range(4))
    support = np.zeros(q_depth.shape, dtype=bool)
    for i, e in enumerate(energies):
        k = 2*np.pi*e/HC_EV_NM
        depth = -rho*rho/(k + np.sqrt(np.maximum(0., k*k-rho*rho)))
        norm = np.hypot(rho, depth)
        live = (rho < k) & (norm <= cap) & support_lateral
        support[i] = live
        q_depth[i] = np.where(rho < k, depth, np.nan)
        absolute[i] = np.where(rho < k, norm, np.nan)
        q = cp.asarray(np.column_stack((g[:, :2], depth)))
        tensor = cp.zeros((6, len(g)), dtype=cp.complex128)
        mask = live & native
        if mask.any():
            for ids in np.array_split(np.flatnonzero(mask), max(1, math.ceil(mask.sum()/512))):
                tensor[:, ids] = _layers(cp, layer_basis, i, q[ids], cp.asarray(lateral[ids]), q[ids, 2], shape, pitch)
        mask = live & external
        if mask.any():
            xyz, rows = occupied_tensor(cp, direct_basis, i, pitch)
            tensor[:, mask] = signed_tensor(cp, q[mask], xyz, rows)
        if periodic.basis:
            positions = cp.asarray(np.asarray(periodic.basis) @ vectors)
            tensor *= cp.exp(-1j*(q @ positions.T)).sum(axis=1)
        tensor *= pitch**3
        amplitude[i, live] = cp.asnumpy(tensor[:, live].T)
        h = (q/k + cp.asarray((0, 0, 1))).T
        x, y, z = cp.asnumpy(_cross_powers(
            _polarized_field(tensor, tuple(range(6)), e0, cp),
            _polarized_field(tensor, tuple(range(6)), e1, cp), h, cp,
        ))
        scale = factor*(k*k/(4*np.pi))**2
        a, b, c = (x+y)/2, (x-y)/2, z/2
        fixed[i, live] = x[live]*scale
        h0[i, live] = a[live]*scale
        hc[i, live] = (b*np.cos(2*beta)+c*np.sin(2*beta))[live]*scale
        hs[i, live] = (b*np.sin(2*beta)-c*np.cos(2*beta))[live]*scale
    return xr.Dataset(
        data_vars=dict(tensor=(("energy", "order", "component"), amplitude),
                       qz=(("energy", "order"), q_depth), q_abs=(("energy", "order"), absolute),
                       supported=(("energy", "order"), support), mass=(("energy", "order"), fixed),
                       H0=(("energy", "order"), h0), Hc=(("energy", "order"), hc), Hs=(("energy", "order"), hs)),
        coords=dict(energy=list(energies), order=np.arange(len(g)), h=("order", indices[:, 0]),
                    k=("order", indices[:, 1]), Gx=("order", g[:, 0]), Gy=("order", g[:, 1]),
                    rho=("order", rho), component="xx xy xz yy yz zz".split()),
        attrs=dict(cell_area_nm2=area, sites_per_cell=periodic.sites, normalization=normalization,
                   positional_measure="(2*pi)^2 / cell area in d2q_parallel",
                   order_kind="complete_periodic_cell" if periodic.vectors_nm is None else "external_identical_motifs",
                   Fourier_origin="occupied_voxel_center", q_unit="nm^-1",
                   operator="signed continuous Ewald depth", host=host,
                   beam_field_lab=json_record(e0), native_order_count=int(native.sum()),
                   direct_order_count=int(external.sum())),
    )


def order_powder(table, *, q_edges_nm_inv, radial="rho", wedge_deg=90., density=False):
    """Accumulate signed order masses into annuli or accepted-area densities."""
    edges = np.asarray(q_edges_nm_inv, dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Supply increasing, nonnegative finite acceptance edges.")
    if radial not in ("rho", "q_abs") or not 0 < wedge_deg <= 180:
        raise ValueError("Choose rho or q_abs edges and an opposite-sector width in (0, 180] degrees.")
    value = np.broadcast_to(table.rho.values, table.q_abs.shape) if radial == "rho" else table.q_abs.values
    half = math.radians(wedge_deg)/2
    h0, hc = table.H0.values, table.Hc.values
    power = np.stack((h0, (2*half*h0+np.sin(2*half)*hc)/np.pi,
                      (2*half*h0-np.sin(2*half)*hc)/np.pi))
    summed = np.zeros((3, len(table.energy), len(edges)-1), dtype=np.float64)
    lost = np.zeros(len(table.energy))
    for i, e in enumerate(table.energy.values):
        bin_index = np.searchsorted(edges, value[i], side="right")-1
        bin_index[value[i] == edges[-1]] = len(edges)-2
        live = table.supported.values[i] & (bin_index >= 0) & (bin_index < len(edges)-1)
        lost[i] = np.nansum(h0[i, ~live])
        for j in range(3):
            np.add.at(summed[j, i], bin_index[live], power[j, i, live])
        if density:
            radius = edges
            if radial == "q_abs":
                k = 2*np.pi*e/HC_EV_NM
                cap = np.minimum(edges, math.sqrt(2)*k)
                radius = cap*np.sqrt(1-(cap/(2*k))**2)
            area = np.pi*np.diff(radius*radius)
            scales = np.stack((area, area*2*half/np.pi, area*2*half/np.pi))
            summed[:, i] = np.divide(summed[:, i], scales, out=np.full_like(scales, np.nan), where=scales > 0)
    total, para, perp = summed
    anisotropy = np.divide(para-perp, para+perp, out=np.full_like(para, np.nan), where=para+perp > 0)
    dims = ("energy", "bin")
    return xr.Dataset(
        dict(I=(dims, total), I_para=(dims, para), I_perp=(dims, perp), A=(dims, anisotropy),
             lost_mass=("energy", lost)),
        coords=dict(energy=table.energy.values, bin=np.arange(len(edges)-1),
                    q_lower=("bin", edges[:-1]), q_upper=("bin", edges[1:])),
        attrs=dict(radial=radial, measure="mean_per_transverse_area" if density else "accepted_mass",
                   normalization=table.attrs["normalization"], total_chi_wedge_deg=wedge_deg),
    )
