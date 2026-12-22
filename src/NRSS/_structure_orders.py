"""Signed reciprocal order masses for XY periodic cells and external lattices."""

from dataclasses import dataclass
import json
import math

import numpy as np
import xarray as xr

from ._annular_aperture import aperture_moments, detector_planes, transverse_area
from ._beam import BeamFrame
from ._detector_geometry import HC_EV_NM
from ._morphology_hdf5 import json_record, to_host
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
    opts = morphology._backend_options
    radial = hasattr(morphology, "_prepare_radial_response")
    if (tuple(opts.get("k_in", (0., 0., 1.))) != (0., 0., 1.) or opts.get("powder", "none") != "none"
            or opts.keys() & {"sample_rotation_angles", "structure_factor", "detector", "q_max",
                              "virtual_z_pad_to", "virtual_3d_pad_to", "interpolation", "structure_sampling"}):
        raise ValueError("Signed orders require an unpadded, normal-incidence unit motif and explicit order acceptance.")
    cap = structure._positive(q_max_nm_inv, "q_max_nm_inv")
    if radial:
        if periodic.vectors_nm is None:
            raise ValueError("Radial signed orders require explicit external lattice vectors in nm.")
        if len(morphology.case_ids) != 1 or host != "exterior":
            raise ValueError("Radial orders require one selected case and host='exterior'.")
        energies = tuple(map(float, morphology._config.get("Energies", ())))
        if not energies or not all(math.isfinite(e) and e > 0. for e in energies):
            raise ValueError("Supply config with positive finite Energies for the radial orders.")
        with morphology._stream(None) as stream:
            if stream is not None:
                morphology.wait_on(stream)
            morphology._columns(energies)
        cp = morphology._xp
        vectors = np.asarray(periodic.vectors_nm)
        angle = 0.
        source_attrs = dict(Fourier_origin="radial_profile_center", power_origin="physical_volume_already_integrated",
                            case_id=morphology.case_ids[0], tensor_units="nm^3", mass_units="dimensionless")
    else:
        if morphology.backend != "cupy-rsoxs":
            raise ValueError("Cartesian signed orders require the cupy-rsoxs backend.")
        check_options(opts)
        check_morphology(morphology, host)
        if not (isinstance(host, int) and host > 0 or host in ("vacuum", "already_excess")):
            raise ValueError("Choose an isotropic material ID, 'vacuum' or 'already_excess'.")
        if isinstance(host, int):
            morphology.check_materials()
        runtime = morphology._backend_runtime
        runtime._validate_supported_config(morphology)
        from .backends._cupy_materials import validate_material_metadata

        shape = tuple(morphology.NumZYX)
        validate_material_metadata(morphology, shape)
        energies = tuple(map(float, morphology.Energies))
        pitch = float(morphology.PhysSize)
        vectors = np.asarray(periodic.vectors_nm if periodic.vectors_nm is not None else
                             ((shape[2]*pitch, 0, 0), (0, shape[1]*pitch, 0)))
        cp, _ = require_cupy_modules()
        angle = morphology.EAngleRotation[0]
        source_attrs = dict(Fourier_origin="occupied_voxel_center", lateral_nyquist_nm_inv=np.pi/pitch)
    max_k = 2*np.pi*max(energies)/HC_EV_NM
    indices, g, rho, area = reciprocal_orders(vectors, min(cap, max_k))
    if radial:
        native = np.zeros(len(g), dtype=bool)
        support_lateral = external = ~native
    else:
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
                                   angle_deg=opts.get("polarization_angle_deg", angle)).electric_field)
    e1 = np.cross((0, 0, 1), e0)
    beta = np.arctan2(g @ e1, g @ e0)
    factor = (2*np.pi)**2 / area / (periodic.sites if normalization == "per_site" else 1)
    if periodic.basis:
        angle_cycles = (indices @ np.asarray(periodic.basis).T) % 1.
        phasors = np.exp(-2j*np.pi*angle_cycles)
        phasors[angle_cycles == .5] = -1.
        structure_amplitude = cp.asarray(phasors.sum(axis=1))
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
            if radial:
                rows = morphology.form_tensor(q_xyz_nm_inv=q[mask], energy_eV=[e])[0, 0]
                row, col = np.triu_indices(3)
                tensor[:, mask] = rows[:, row, col].T
            else:
                xyz, rows = occupied_tensor(cp, direct_basis, i, pitch)
                tensor[:, mask] = signed_tensor(cp, q[mask], xyz, rows)
        if periodic.basis:
            tensor *= structure_amplitude
        if not radial:
            tensor *= pitch**3
        amplitude[i, live] = to_host(tensor[:, live].T)
        h = (q/k + cp.asarray((0, 0, 1))).T
        x, y, z = to_host(_cross_powers(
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
                       q_abs_cap=("energy", np.minimum(cap, np.sqrt(2)*2*np.pi*np.asarray(energies)/HC_EV_NM)),
                       H0=(("energy", "order"), h0), Hc=(("energy", "order"), hc), Hs=(("energy", "order"), hs)),
        coords=dict(energy=list(energies), order=np.arange(len(g)), h=("order", indices[:, 0]),
                    k=("order", indices[:, 1]), Gx=("order", g[:, 0]), Gy=("order", g[:, 1]),
                    rho=("order", rho), component="xx xy xz yy yz zz".split()),
        attrs=dict(cell_area_nm2=area, sites_per_cell=periodic.sites, normalization=normalization,
                   positional_measure="(2*pi)^2 / cell area in d2q_parallel",
                   order_kind="complete_periodic_cell" if periodic.vectors_nm is None else "external_identical_motifs",
                   q_unit="nm^-1", **source_attrs,
                   operator="signed continuous Ewald depth", host=host,
                   beam_field_lab=json_record(e0), native_order_count=int(native.sum()),
                   direct_order_count=int(external.sum())),
    )


def _transverse(abs_q, k):
    q = np.minimum(abs_q, np.sqrt(2)*k)
    return q*np.sqrt(1-(q/(2*k))**2)


def order_powder(table, *, q_edges_nm_inv, radial="rho", wedge_deg=90., density=False,
                 wedge_azimuth_deg=0., detector=None):
    """Return full-aperture values, observed order sums and coverage."""
    edges = np.asarray(q_edges_nm_inv, dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] < 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Supply increasing, nonnegative finite acceptance edges.")
    if radial not in ("rho", "q_abs") or not 0 < wedge_deg <= 180 or not np.isfinite(wedge_azimuth_deg):
        raise ValueError("Choose rho or q_abs edges, a wedge width in (0, 180] degrees and a finite azimuth.")
    field = np.asarray(json.loads(table.attrs.get("beam_field_lab", "[1,0,0]")))
    planes = detector_planes(BeamFrame.build(polarization=field), detector)
    value = np.broadcast_to(table.rho.values, table.q_abs.shape) if radial == "rho" else table.q_abs.values
    harmonics = np.stack((table.H0.values, table.Hc.values, table.Hs.values), axis=-1)
    observed = np.zeros((len(table.energy), len(edges)-1, 3), dtype=np.float64)
    requested = np.empty_like(observed)
    covered = np.full_like(observed, np.nan)
    guaranteed = np.full_like(observed, np.nan)
    omitted = np.zeros(len(table.energy))

    outside_aperture = np.zeros(len(table.energy))
    radial_source = table.attrs.get("Fourier_origin") == "radial_profile_center"
    for i, energy in enumerate(table.energy.values):
        k = 2*np.pi*energy/HC_EV_NM
        radius = _transverse(edges,k) if radial == "q_abs" else edges
        bin_index = np.searchsorted(edges, value[i], side="right")-1
        bin_index[value[i] == edges[-1]] = len(edges)-2
        known = table.supported.values[i]
        live = known & (bin_index >= 0) & (bin_index < len(edges)-1)
        weights = aperture_moments(table.rho.values[live],k,field,planes,wedge_deg,wedge_azimuth_deg)
        power = np.einsum("osc,oc->os",weights,harmonics[i,live])
        np.add.at(observed[i], bin_index[live], power)
        omitted[i] = harmonics[i,known & ~live,0].sum()
        outside_aperture[i] = harmonics[i,live,0].sum()-power[:,0].sum()
        for j,(lo,hi) in enumerate(zip(radius[:-1],radius[1:],strict=True)):
            high = min(hi,k) if len(planes) else hi
            requested[i,j] = transverse_area(lo,high,k,field,planes,wedge_deg,wedge_azimuth_deg)
            if "q_abs_cap" in table and (radial_source or "lateral_nyquist_nm_inv" in table.attrs):
                cap = _transverse(table.q_abs_cap.values[i],k)
                stop = min(high,cap)
                nyquist = table.attrs.get("lateral_nyquist_nm_inv")
                covered[i,j] = transverse_area(lo,stop,k,field,planes,wedge_deg,wedge_azimuth_deg,
                                               lateral_cap=nyquist)
                # The Nyquist square belongs to the specimen. It rotates with
                # each order, whereas the detector and analysis wedges stay
                # in the lab. Only the inscribed circle is guaranteed at
                # every azimuth when the complete order catalog is unknown.
                if radial_source:
                    guaranteed[i,j] = covered[i,j]
                else:
                    guaranteed[i,j] = transverse_area(lo,min(stop,nyquist),k,field,planes,wedge_deg,wedge_azimuth_deg)
    coverage = np.clip(np.divide(covered, requested, out=np.full_like(covered,np.nan),
                                 where=requested>0.),0.,1.)
    guaranteed_fraction = np.clip(np.divide(guaranteed,requested,out=np.full_like(guaranteed,np.nan),
                                            where=requested>0.),0.,1.)
    valid = np.isclose(guaranteed_fraction,1.,rtol=0.,atol=4*np.finfo(float).eps)
    guaranteed_fraction[valid] = 1.
    coverage[np.isclose(coverage,1.,rtol=0.,atol=4*np.finfo(float).eps)] = 1.
    full = np.divide(observed, requested, out=np.full_like(observed,np.nan),where=valid) if density else np.where(
        valid, observed, np.nan,
    )
    total,para,perp = full.transpose(2,0,1)
    anisotropy = np.divide(para-perp, para+perp, out=np.full_like(para,np.nan),where=para+perp>0.)
    dims = ("energy","bin")
    return xr.Dataset(
        dict(I=(dims,total), I_para=(dims,para), I_perp=(dims,perp), A=(dims,anisotropy),
             observed_I=(dims,observed[:,:,0]), observed_I_para=(dims,observed[:,:,1]),
             observed_I_perp=(dims,observed[:,:,2]), valid=(dims,valid[:,:,0]),
             valid_para=(dims,valid[:,:,1]), valid_perp=(dims,valid[:,:,2]),
             coverage=(dims,coverage[:,:,0]), coverage_para=(dims,coverage[:,:,1]),
             coverage_perp=(dims,coverage[:,:,2]), transverse_area_nm_inv2=(dims,requested[:,:,0]),
             guaranteed_coverage=((*dims,"aperture"),guaranteed_fraction),
             accepted_area_nm_inv2=((*dims,"aperture"),requested),
             lost_mass=("energy",omitted), known_outside_aperture_mass=("energy",outside_aperture)),
        coords=dict(energy=table.energy.values, bin=np.arange(len(edges)-1),
                    aperture=["all","parallel","perpendicular"],
                    q_lower=("bin",edges[:-1]), q_upper=("bin",edges[1:])),
        attrs=dict(radial=radial, measure="mean_per_transverse_area" if density else "accepted_mass",
                   observed_measure="known_order_mass", normalization=table.attrs["normalization"],
                   coverage_measure=("radial physical support" if radial_source else "fixed laboratory square geometric diagnostic"),
                   guaranteed_coverage_measure=("instrument aperture intersected with propagating rays and q cap" if radial_source
                                                else "inscribed specimen circle intersected with instrument aperture"),
                   total_chi_wedge_deg=wedge_deg, wedge_azimuth_deg=wedge_azimuth_deg),
    )
