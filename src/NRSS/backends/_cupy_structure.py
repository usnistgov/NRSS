"""Registered finite Born responses at physical measurement nodes."""

from dataclasses import dataclass
import math

import numpy as np

from .._detector_geometry import HC_EV_NM
from .._morphology_hdf5 import json_record
from .. import structure
from ._cupy_endpoints import collect_endpoints
from ._cupy_energy_basis import build_energy_basis
from ._cupy_observations import PosePlan
from ._cupy_powder import PowderOutput
from ._cupy_rays import FourierRayPlan, _cross_powers, _intensity, _polarized_field
from ._cupy_structure_fields import occupied_tensor, signed_ring_tensor, signed_tensor, spatial_basis, tensor_rows
from ._cupy_structure_options import check_morphology, check_options, host_coefficients


_TILE = 4096
_COMPONENTS = tuple(range(6))
_DEFAULT_BYTES = 256 * 2**20
_EXACT_POINT_PAIRS = 2**22
_EXACT_RING_PAIRS = 2**25


@dataclass
class _Nodes:
    q: np.ndarray
    outgoing: np.ndarray
    live: np.ndarray
    omega: np.ndarray | None
    electric: np.ndarray
    shape: tuple
    target_map: np.ndarray | None = None
    chi: np.ndarray | None = None
    target_live: np.ndarray | None = None
    target_omega: np.ndarray | None = None
    n_angles: int = 0
    reasons: object = None


def _polar_targets(cp, output, energy):
    k = 2*np.pi*energy/HC_EV_NM
    q, h, live, omega, radius, _, _ = output.polar_rays(cp, k)
    return q, h, live, omega, radius


def _detector_targets(cp, detector, energy):
    q, h, live, omega = detector.rays(energy, cp.arange(math.prod(detector.shape)), cp)
    return q.reshape((*detector.shape, 3)), h.reshape((*detector.shape, 3)), live.reshape(detector.shape), (
        None if omega is None else omega.reshape(detector.shape)
    )


def _nodes(cp, rays, output, poses, energy, *, nodes, byte_limit):
    detector = rays.detector
    limit = output.reduction_plan if output else None
    shape = detector.shape if limit is None else (
        limit.chi.size, limit.q.size if limit.source_q_count is None else limit.source_q_count,
    )
    count = math.prod(shape) * (len(poses.angles) if poses is not None else 1)
    if 112*count > byte_limit:
        raise ValueError("The active observation exceeds the response memory budget. Reduce the measurement grid.")
    if limit is None:
        q, h, live, omega = _detector_targets(cp, detector, energy)
    else:
        q, h, live, omega, rings = _polar_targets(cp, output, energy)
    electric = cp.asarray(detector.beam.electric_field)
    if not detector.pixel_counts:
        omega = None
    if poses is not None:
        rotation = poses.rotations
        q = cp.einsum("...j,pjk->p...k", q, rotation)
        h = cp.einsum("...j,pjk->p...k", h, rotation)
        live = cp.broadcast_to(live, q.shape[:-1])
        omega = None if omega is None else cp.broadcast_to(omega, q.shape[:-1])
        electric = cp.broadcast_to((electric @ rotation)[:, None, None, :], q.shape).reshape(-1, 3)
    if rays.q_max is not None and limit is None:
        live = live & (cp.linalg.norm(q, axis=-1) <= rays.q_max)
    # The reported direct beam is an observation mask. Raw forward remains valid
    # in the form response used to correct the finite-volume mean.
    live = live & cp.any(q != 0., axis=-1)
    shape = live.shape
    if nodes:
        k = 2*np.pi*energy/HC_EV_NM
        if bool(cp.any(live & ((h @ cp.asarray(detector.beam.k_in)) < 0.))):
            raise ValueError("Active 2D powder requires a forward-facing exit ray for every accepted target.")
        if limit is None:
            radius = cp.linalg.norm(q[..., :2], axis=-1)
            rings, inverse = cp.unique(radius, return_inverse=True)
        else:
            inverse = cp.broadcast_to(cp.arange(rings.size), shape)
        if rings.size*nodes*112 > byte_limit:
            raise ValueError("Powder source nodes exceed the response memory budget. Reduce the grid or request a bounded sector measurement.")
        beta = cp.arange(nodes, dtype=cp.float64) * (2*np.pi/nodes)
        e1 = cp.cross(cp.asarray(detector.beam.k_in), electric)
        xy = rings[:, None, None] * (cp.cos(beta)[:, None]*electric[:2] + cp.sin(beta)[:, None]*e1[:2])
        dz = -rings**2/(k + cp.sqrt(cp.maximum(k*k-rings**2, 0.)))
        q_source = cp.concatenate((xy, cp.broadcast_to(dz[:, None, None], (*xy.shape[:2], 1))), axis=2)
        h_source = q_source / k + cp.asarray(detector.beam.k_in)
        source_live = cp.broadcast_to((rings <= k)[:, None], xy.shape[:2])
        chi = cp.arctan2(q @ e1, q @ electric)
        return _Nodes(q_source.reshape(-1, 3), h_source.reshape(-1, 3), source_live.ravel(),
                      None, electric, shape, inverse.ravel(), chi.ravel(), live.ravel(),
                      None if omega is None else omega.ravel(), nodes)
    return _Nodes(q.reshape(-1, 3), h.reshape(-1, 3), live.ravel(),
                  None if omega is None else omega.ravel(), electric, shape)


@dataclass
class _Endpoints:
    rays: FourierRayPlan
    grid: dict

    @property
    def components(self):
        return _COMPONENTS

    @property
    def fft_shape(self):
        return self.rays.fft_shape

    @property
    def center(self):
        z, y, x = self.fft_shape
        return ((z//2*y + y//2)*x + x//2)

    def tiles(self, energy, cp):
        source = self.grid[energy]
        for start in range(0, source.live.size, _TILE):
            span = slice(start, start+_TILE)
            yield self.rays.tile_for_rays(source.q[span], source.outgoing[span], source.live[span],
                                          None, cp, span=span)

    def endpoints(self, energies, cp, *, support_counts=None):
        sentinel = math.prod(self.fft_shape)

        def donors():
            yield cp.asarray([self.center], dtype=cp.int64)
            for energy in dict.fromkeys(energies):
                for tile in self.tiles(energy, cp):
                    for ids, _, _ in self.rays._indexed_corners(cp, tile, sentinel):
                        yield ids

        visits = 1 + 8*sum(self.grid[e].live.size for e in set(energies))
        return collect_endpoints(cp, sentinel, donors(), maximum_visits=visits)


def _box(q, shape, pitch, cp):
    cycles = q * (pitch/(2*np.pi))
    size = cp.asarray(shape[::-1])
    return cp.prod(size*cp.sinc(size*cycles)/cp.sinc(cycles), axis=1)


def _tensor(cp, basis, index, tile, q, rays, occupied, mean):
    result = cp.zeros((6, len(q)), dtype=cp.complex128)
    center = cp.asarray([n//2 for n in rays.fft_shape])
    logical = cp.asarray(rays.fft_shape)
    offset = cp.asarray([(m-n)//2 for m, n in zip(rays.fft_shape, occupied)])
    phase_shift = (offset+(cp.asarray(occupied)-1)/2)/logical
    for tensor, weight, coords in rays._tensor_corners(basis, index, cp, tile, precise=True):
        donor = (coords-center) * (2*np.pi/(logical*rays.voxel_nm))
        # For a physical singleton axis the donor is at q=0. Its mean
        # transform below is still evaluated at the actual signed q.
        constant = _box(donor[:, ::-1], occupied, rays.voxel_nm, cp)
        registered = tensor * rays._center_phase(coords, cp, shift=phase_shift)
        result += (registered - mean[:, None]*constant) * weight
    result += mean[:, None]*_box(q, occupied, rays.voxel_nm, cp)
    return result


def _local_powers(cp, basis, index, energy, endpoints, occupied, *, route):
    rays = endpoints.rays
    nodes = endpoints.grid[energy]
    scale = ((2*np.pi*energy/HC_EV_NM)**2/(4*np.pi))**2
    if route == "signed_sum":
        xyz, voxel_tensor = occupied_tensor(cp, basis, index, rays.voxel_nm)
    elif route == "ring_sum":
        ring_tensor = signed_ring_tensor(cp, nodes.q.reshape(-1, nodes.n_angles, 3),
                                         tensor_rows(cp, basis, index), rays.voxel_nm)
    else:
        dc = cp.searchsorted(basis.indices, endpoints.center)
        mean = (basis.coefficients[index].astype(cp.complex128) @ basis.values[:, dc]) / math.prod(occupied)
    powers = cp.empty((3, len(nodes.q)) if nodes.n_angles else (len(nodes.q),), dtype=cp.float64)
    nodes.reasons = cp.empty(len(nodes.q), dtype=cp.uint8)
    for tile in endpoints.tiles(energy, cp):
        span = tile.span
        q = nodes.q[span]
        if route == "signed_sum":
            tensor = signed_tensor(cp, q, xyz, voxel_tensor)
        elif route == "ring_sum":
            tensor = ring_tensor[:, span]
        else:
            tensor = _tensor(cp, basis, index, tile, q, rays, occupied, mean)
        if nodes.n_angles:
            e0 = nodes.electric
            e1 = cp.cross(cp.asarray(rays.detector.beam.k_in), e0)
            f0 = _polarized_field(tensor, _COMPONENTS, e0, cp)
            f1 = _polarized_field(tensor, _COMPONENTS, e1, cp)
            values = _cross_powers(f0, f1, tile.out, cp)
        else:
            electric = nodes.electric.T if nodes.electric.ndim == 1 else nodes.electric[span].T
            values = _intensity(_polarized_field(tensor, _COMPONENTS, electric, cp), tile.out, cp)
            if nodes.omega is not None:
                values *= nodes.omega[span]
        powers[..., span] = cp.where(tile.reason == 0, values*scale, cp.nan)
        nodes.reasons[span] = tile.reason
    return powers


def _point_route(plan, occupied):
    count = max(len(grid.q) for grid in plan.grid.values())
    voxels = math.prod(occupied)
    if count*voxels <= _EXACT_POINT_PAIRS:
        return "signed_sum"
    azimuth = min(grid.n_angles for grid in plan.grid.values())
    if azimuth and count//azimuth*voxels + count*math.prod(occupied[1:]) <= _EXACT_RING_PAIRS:
        return "ring_sum"
    return "registered_rays"


def _measure(cp, wavelengths, host_column, runtime, morphology, plan, occupied, virtual, recorder):
    route = _point_route(plan, occupied)
    if route != "registered_rays":
        basis = recorder.measure("basis_build", lambda: spatial_basis(
            runtime, morphology, cp, wavelengths, host_column, recorder,
        ))
    else:
        materials = recorder.measure("A2", lambda: runtime._runtime_material_views(
            morphology, cp, required_components=_COMPONENTS,
        ))
        basis = recorder.measure("basis_build", lambda: build_energy_basis(
            runtime, morphology, cp, materials, wavelengths, None, "compact_r2c", recorder.execution,
            shape_override=virtual, recorder=recorder, ray_plan=plan, raw_dc=True, host_optical=host_column,
        ))
    if recorder.execution is not None:
        recorder.execution.record_basis(basis)
        recorder.execution.record_tile("finite_structure_" + route, wavelengths)
    with recorder.range("D"):
        return {energy: _local_powers(cp, basis, i, energy, plan, occupied, route=route)
                for i, energy in enumerate(wavelengths)}


def _weighted(cp, nodes, power, factor, *, partial=False):
    source_valid = cp.isfinite(power[0] if nodes.n_angles else power)
    weight = cp.zeros(len(nodes.q), dtype=cp.float64)
    weight[source_valid] = structure._weights(factor, nodes.q[source_valid], cp)
    if not nodes.n_angles:
        return (power * weight).reshape(nodes.shape)
    beta = cp.arange(nodes.n_angles, dtype=cp.float64)*(2*np.pi/nodes.n_angles)
    x, y, z = (plane.reshape(-1, nodes.n_angles) for plane in power)
    w = weight.reshape(-1, nodes.n_angles)
    a, b, c = (x+y)/2, (x-y)/2, z/2
    terms = cp.stack((a, b*cp.cos(2*beta) + c*cp.sin(2*beta),
                      b*cp.sin(2*beta) - c*cp.cos(2*beta)))
    counts = source_valid.reshape(-1, nodes.n_angles).sum(axis=1)
    valid = counts > 0 if partial else counts == nodes.n_angles
    h0, hc, hs = cp.nansum(terms*w, axis=2) / cp.maximum(counts, 1)
    source = nodes.target_map
    result = h0[source] + hc[source]*cp.cos(2*nodes.chi) + hs[source]*cp.sin(2*nodes.chi)
    if nodes.target_omega is not None:
        result *= nodes.target_omega
    return cp.where(nodes.target_live & valid[source], result, cp.nan).reshape(nodes.shape)


@dataclass
class _Response:
    runtime: object
    morphology: object
    cp: object
    energies: tuple
    rays: FourierRayPlan
    output: PowderOutput
    poses: PosePlan | None
    padding: dict
    grid: dict
    powers: dict
    bytes_retained: int

    def result(self, factor):
        cp = self.cp
        morph = self.morphology
        result = []
        for i, energy in enumerate(self.energies):
            panel = _weighted(cp, self.grid[energy], self.powers[energy], factor, partial=bool(morph.RotMask))
            result.append(panel if self.poses is not None else self.output.finish(self.runtime, cp, panel, i))
        data = cp.stack(result)
        if self.runtime._result_residency(morph) == "host":
            data = cp.asnumpy(data)
        ray_metadata = {**self.rays.metadata(), "angle_policy": "coherent_identical_motif",
                        "forward_origin": "masked_measurement_raw_basis",
                        "occupied_origin": "voxel_center", "polynomial_mean": "analytic_finite_box"}
        attrs = {"structure_factor": json_record(factor.record()), "structure_normalization": "per_site"}
        if self.poses is not None:
            labels = cp.arange(len(self.rays.support_columns))
            counts = cp.stack([(self.grid[e].reasons.reshape(len(self.poses.angles), -1, 1) == labels).sum(axis=1)
                               for e in self.energies])
            result = self.poses.result(morph, data, cp.asnumpy(counts), self.energies, self.padding)
            result.attrs.update(attrs)
        else:
            plan = self.output.reduction_plan
            if self.output.radial_window is not None:
                plan = self.output.radial_window.public_plan(plan, data.shape)
            result = self.runtime._assemble_result(
                morph, data, self.energies, reduction_plan=plan, shape_override=self.rays.fft_shape,
                padding_attrs=self.padding, ray_metadata=ray_metadata, ray_detector=self.rays.detector,
            )
            getattr(result, "attrs", getattr(result, "padding_attrs", {})).update(attrs)
        return result


def prepare_response(runtime, morphology, cp, host, *, max_bytes=_DEFAULT_BYTES, factors=()):
    options = morphology._backend_options
    check_options(options)
    check_morphology(morphology, host)
    if isinstance(host, int):
        morphology.check_materials()
    energies = tuple(map(float, morphology.Energies))
    distinct = tuple(dict.fromkeys(energies))
    logical = runtime._virtual_padding_shape(morphology)
    occupied = runtime._shape_tuple(morphology)
    shape = logical or occupied
    padding = runtime._virtual_padding_metadata(morphology, logical) or {}
    rays = FourierRayPlan.build(morphology, runtime, shape)
    rays.interpolation = "linear_amplitude"
    rays.components = _COMPONENTS
    poses = PosePlan.build(runtime, morphology, cp, shape) if "sample_rotation_angles" in options else None
    if poses is not None:
        poses.rays = rays
    if min(occupied[1:]) == 1:
        rays.invariant_axes = tuple(i for i in (1, 2) if occupied[i] == 1)
    output = PowderOutput.build(runtime, morphology, cp, shape, energies,
                                runtime._result_layout(morphology), padding, rays)
    nodes = options.get("powder_azimuth_samples", 180) if options.get("powder") == "2d" else 0
    # Cap the entire collection, including q and all response components.
    limit = min(int(max_bytes), cp.cuda.runtime.memGetInfo()[0]//3)
    grid = {energy: _nodes(cp, rays, output, poses, energy, nodes=nodes,
                          byte_limit=limit//len(distinct)) for energy in distinct}
    plan = _Endpoints(rays, grid)
    # The q cap chooses detector pixels or reduced bins. Keep their source donors.
    rays.q_max = None
    for factor in factors:
        if factor.kind == "table" and dict(factor.parameters)["tail"] is None:
            for energy in distinct:
                samples = grid[energy]
                for tile in plan.tiles(energy, cp):
                    structure._weights(factor, samples.q[tile.span][tile.reason == 0], cp)
    recorder = runtime._segment_recorder(morphology, cp)
    powers = _measure(cp, distinct, host_coefficients(morphology, host, distinct), runtime,
                      morphology, plan, occupied, logical, recorder)
    seconds, segments, method = recorder.finalize()
    if recorder.selected_segments:
        morphology._backend_timings = dict(measurement=method, selected_segments=list(recorder.selected_segments),
                                           segment_seconds=seconds, segment_measurements=segments)
        if recorder.execution is not None:
            morphology._backend_timings.update(execution=recorder.execution.as_dict())
    retained = sum(arr.nbytes for item in grid.values() for arr in vars(item).values() if hasattr(arr, "nbytes"))
    retained += sum(arr.nbytes for arr in powers.values())
    return _Response(runtime, morphology, cp, energies, rays, output, poses, padding, grid, powers, retained)


def run_structure(runtime, morphology, cp, *, return_xarray):
    options = morphology._backend_options
    factor = structure._decode(options["structure_factor"])
    response = prepare_response(runtime, morphology, cp, options["structure_host"], factors=(factor,))
    result = response.result(factor)
    morphology._backend_result = result
    morphology.scatteringPattern = result
    morphology._simulated = True
    return result.to_xarray() if return_xarray else result
