"""Registered finite Born responses at physical measurement nodes."""

from dataclasses import dataclass
from contextvars import ContextVar
import json
import math

import numpy as np

from .._detector_geometry import HC_EV_NM
from .._morphology_hdf5 import json_record
from .. import structure
from ._cupy_observations import PosePlan
from ._cupy_powder import PowderOutput
from ._cupy_rays import FourierRayPlan, _cross_powers, _intensity, _polarized_field
from ._cupy_structure_fields import (
    occupied_tensor, signed_ray_tensor, signed_ring_tensor, signed_tensor, signed_workspace_minimum,
    spatial_basis, tensor_rows,
)
from ._cupy_structure_options import check_morphology, check_options, host_coefficients, normalize_sampling


_TILE = 4096
_COMPONENTS = tuple(range(6))
_DEFAULT_BYTES = 256 * 2**20
_EXACT_POINT_PAIRS = 2**22
_WORKSPACE = 16 * 2**20
_trial_sampler = ContextVar("finite_structure_trial_sampler", default=None)
_trial_compact = ContextVar("finite_compact_structure_sampler", default=None)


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
    ring_rho: object = None
    ring_q: object = None


def _polar_targets(cp, output, energy, result_index):
    k = 2*np.pi*energy/HC_EV_NM
    q, h, live, omega, radius, theta, _ = output.polar_rays(cp, k)
    live &= theta != 0.
    window = output.radial_window
    if window is not None and window.native_support is not None:
        live &= window.native_support[result_index]
    return q, h, live, omega, radius


def _detector_targets(cp, detector, energy):
    q, h, live, omega = detector.rays(energy, cp.arange(math.prod(detector.shape)), cp)
    live = live.reshape(detector.shape)
    forward = detector.forward_pixel()
    if forward is not None:
        live[forward] = False
    return q.reshape((*detector.shape, 3)), h.reshape((*detector.shape, 3)), live, (
        None if omega is None else omega.reshape(detector.shape)
    )


def _nodes(cp, rays, output, poses, energy, *, nodes, byte_limit, result_index=0):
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
        q, h, live, omega, rings = _polar_targets(cp, output, energy, result_index)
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
        if 112*(count + rings.size*nodes) > byte_limit:
            raise ValueError("Powder source nodes exceed the response memory budget. Reduce the grid or request a bounded sector measurement.")
        beta = cp.arange(nodes, dtype=cp.float64) * (2*np.pi/nodes)
        e1 = cp.cross(cp.asarray(detector.beam.k_in), electric)
        xy = rings[:, None, None] * (cp.cos(beta)[:, None]*electric[:2] + cp.sin(beta)[:, None]*e1[:2])
        dz = -rings**2/(k + cp.sqrt(cp.maximum(k*k-rings**2, 0.)))
        q_source = cp.concatenate((xy, cp.broadcast_to(dz[:, None, None], (*xy.shape[:2], 1))), axis=2)
        h_source = q_source / k + cp.asarray(detector.beam.k_in)
        contributing = cp.zeros(rings.size, dtype=cp.bool_)
        contributing[inverse[live]] = True
        source_live = cp.broadcast_to((contributing & (rings <= k))[:, None], xy.shape[:2])
        chi = cp.arctan2(q @ e1, q @ electric)
        return _Nodes(q_source.reshape(-1, 3), h_source.reshape(-1, 3), source_live.ravel(),
                      None, electric, shape, inverse.ravel(), chi.ravel(), live.ravel(),
                      None if omega is None else omega.ravel(), nodes,
                      ring_rho=rings, ring_q=cp.hypot(rings, dz))
    return _Nodes(q.reshape(-1, 3), h.reshape(-1, 3), live.ravel(),
                  None if omega is None else omega.ravel(), electric, shape)


@dataclass
class _Endpoints:
    rays: FourierRayPlan
    grid: dict
    sampling: dict | None = None

    def tiles(self, energy, cp):
        source = self.grid[energy]
        for start in range(0, source.live.size, _TILE):
            span = slice(start, start+_TILE)
            yield self.rays.tile_for_rays(source.q[span], source.outgoing[span], source.live[span],
                                          None, cp, span=span)


def _local_powers(cp, basis, index, energy, endpoints, *, route, workspace, sampler=None):
    rays = endpoints.rays
    nodes = endpoints.grid[energy]
    scale = ((2*np.pi*energy/HC_EV_NM)**2/(4*np.pi))**2
    if sampler is not None:
        sampler.start_energy(index)
    elif route == "signed_sum":
        xyz, voxel_tensor = occupied_tensor(cp, basis, index, rays.voxel_nm)
    elif route == "ring_sum":
        ring_live = nodes.live.reshape(-1, nodes.n_angles)[:, 0]
        ring_index = cp.cumsum(ring_live, dtype=cp.int64) - 1
        ring_tensor = signed_ring_tensor(cp, nodes.q.reshape(-1, nodes.n_angles, 3)[ring_live],
                                         tensor_rows(cp, basis, index), rays.voxel_nm,
                                         workspace_bytes=workspace)
    else:
        rows = cp.ascontiguousarray(tensor_rows(cp, basis, index).transpose(1, 2, 3, 0))
    powers = cp.empty((3, len(nodes.q)) if nodes.n_angles else (len(nodes.q),), dtype=cp.float64)
    nodes.reasons = cp.empty(len(nodes.q), dtype=cp.uint8)
    for tile in endpoints.tiles(energy, cp):
        span = tile.span
        q = nodes.q[span]
        nodes.reasons[span] = tile.reason
        # Donor and visibility masks also apply to the angular source rays.
        live = cp.flatnonzero(tile.reason == 0)
        positions = None
        if live.size < len(q):
            powers[..., span] = cp.nan
            if not live.size:
                continue
            q = q[live]
            if route == "ring_sum" and sampler is None:
                positions = span.start + live
        else:
            live = None
        if route == "ring_sum" and sampler is None and positions is None:
            positions = cp.arange(span.start, span.stop)
        if sampler is not None:
            if hasattr(sampler, "tensor_tile"):
                tensor = sampler.tensor_tile(q, span, live)
            else:
                tensor = sampler(q)
        elif route == "signed_sum":
            tensor = signed_tensor(cp, q, xyz, voxel_tensor, workspace_bytes=workspace)
        elif route == "ring_sum":
            ring, angle = divmod(positions, nodes.n_angles)
            tensor = ring_tensor[:, ring_index[ring] * nodes.n_angles + angle]
        else:
            tensor = signed_ray_tensor(cp, q, rows, rays.voxel_nm, workspace_bytes=workspace)
        if nodes.n_angles:
            e0 = nodes.electric
            e1 = cp.cross(cp.asarray(rays.detector.beam.k_in), e0)
            f0 = _polarized_field(tensor, _COMPONENTS, e0, cp)
            f1 = _polarized_field(tensor, _COMPONENTS, e1, cp)
            outgoing = tile.out if live is None else tile.out[:, live]
            values = _cross_powers(f0, f1, outgoing, cp)
        else:
            electric = nodes.electric.T if nodes.electric.ndim == 1 else nodes.electric[span].T
            outgoing = tile.out
            if live is not None:
                outgoing = outgoing[:,live]
                if nodes.electric.ndim != 1:
                    electric = electric[:,live]
            values = _intensity(_polarized_field(tensor, _COMPONENTS, electric, cp), outgoing, cp)
            if nodes.omega is not None:
                omega = nodes.omega[span]
                values *= omega if live is None else omega[live]
        if live is not None:
            powers[..., span][..., live] = values*scale
            continue
        powers[..., span] = cp.where(tile.reason == 0, values*scale, cp.nan)
    return powers


def _point_route(plan, occupied):
    count = max(len(grid.q) for grid in plan.grid.values())
    voxels = math.prod(occupied)
    if count*voxels <= _EXACT_POINT_PAIRS:
        return "signed_sum"
    azimuth = min(grid.n_angles for grid in plan.grid.values())
    return "ring_sum" if azimuth else "ray_sum"


def _source_bytes(morphology, occupied):
    # Material upload/reusable fields, up to ten real basis rows per material,
    # and the transient complex contractions and nonzero voxel coordinates.
    return math.prod(occupied)*(72*morphology.numMaterial + 3*6*16 + 6*8)


def _exact_workspace(route, occupied, available, *, requested, headroom, source_bytes, output_bytes):
    minimum = signed_workspace_minimum(route, occupied)
    if available < minimum:
        needed = source_bytes + output_bytes + minimum
        advice = ("Use a smaller motif or a qualified explicit compact sampling mode."
                  if needed > headroom else
                  f"Use sf.prepare with max_bytes at least {needed}, or reduce the motif or observation.")
        raise ValueError(
            f"Exact finite sampling ({route}) needs {source_bytes} source bytes, "
            f"{output_bytes} node, retained and output bytes, and {minimum} bytes for one signed tile. "
            f"Requested max_bytes={requested}, free-memory allowance={headroom}, "
            f"effective cap={min(requested,headroom)}, and available signed tile bytes={available}. {advice}"
        )
    return min(available, max(_WORKSPACE, minimum))


def _measure(cp, wavelengths, host_column, runtime, morphology, plan, occupied, recorder, *,
             byte_limit, requested, headroom, sampling):
    route = _point_route(plan, occupied)
    planner = _trial_compact.get() if sampling is None else None
    if sampling in ("compact", "compact_slab"):
        from ._cupy_structure_compact import _Planner

        planner = _Planner("band_slab" if sampling == "compact_slab" else "compact", slab=16)
    sampler = None if planner is None else planner(cp, morphology, plan, occupied, byte_limit)
    if sampler is None:
        source_bytes = _source_bytes(morphology, occupied)
        output_bytes = min(requested,headroom) - byte_limit
        if route == "ring_sum":
            # Six complex tensor components and the packed contributing q rings.
            output_bytes += max(120 * len(g.q) + 8 * (len(g.q)//g.n_angles) for g in plan.grid.values())
        available = min(requested,headroom) - source_bytes - output_bytes
        workspace = _exact_workspace(route,occupied,available,requested=requested,headroom=headroom,
                                     source_bytes=source_bytes,output_bytes=output_bytes)
        basis = recorder.measure("basis_build", lambda: spatial_basis(
            runtime, morphology, cp, wavelengths, host_column, recorder,
        ))
        factory = _trial_sampler.get()
        if factory is not None:
            sampler = factory(cp, basis, plan, available, route)
    else:
        workspace = None
        if sampler.slab_inputs:
            basis = recorder.measure("basis_build", lambda: sampler.build_slab_source(
                runtime,morphology,wavelengths,host_column,recorder,
            ))
        else:
            basis = recorder.measure("basis_build", lambda: spatial_basis(
                runtime,morphology,cp,wavelengths,host_column,recorder,capture=sampler.capture,
            ))
        sampler.bind(basis.coefficients)
    if recorder.execution is not None:
        recorder.execution.record_basis(basis)
        selected = route if sampler is None else sampler.route
        recorder.execution.record_tile("finite_structure_" + selected, wavelengths)
    with recorder.range("D"):
        powers = {energy: _local_powers(cp, basis, i, energy, plan, route=route, workspace=workspace, sampler=sampler)
                  for i, energy in enumerate(wavelengths)}
    provenance = {"method": "exact_signed_voxel_sum", "executor": route, "precision": "complex128",
                  "occupied_zyx": occupied, "logical_zyx": plan.rays.fft_shape,
                  "origin": "voxel_center", "coverage": "recorded_measurement_support", "cupy": cp.__version__}
    if sampler is not None:
        provenance = sampler.provenance
    if planner is not None and sampler is None:
        planner.record_fallback(provenance)
    plan.sampling = provenance
    return powers


def _required_rings(xp, nodes, counts, *, partial):
    eligible = counts > 0 if partial else counts == nodes.n_angles
    targets = xp.zeros(len(counts), dtype=xp.bool_)
    targets[nodes.target_map[nodes.target_live]] = True
    return eligible & targets


def _ring_radius(xp, nodes, coordinate):
    stored = getattr(nodes, "ring_" + coordinate, None)
    if stored is not None:
        return stored
    # Old banks have no pre-expansion coordinate. The first signed sample
    # supplies one deterministic radius, including when angles straddle an ULP.
    first = nodes.q[::nodes.n_angles]
    radius = xp.hypot(first[:, 0], first[:, 1])
    return radius if coordinate == "rho" else xp.hypot(radius, first[:, 2])


def _check_factors(xp, plan, factors, *, partial):
    strict = [factor for factor in factors if factor.kind == "table" and dict(factor.parameters)["tail"] is None]
    if not strict:
        return
    for energy, nodes in plan.grid.items():
        if not len(nodes.q):
            continue
        valid = xp.concatenate([tile.reason == 0 for tile in plan.tiles(energy, xp)])
        if nodes.n_angles:
            counts = valid.reshape(-1, nodes.n_angles).sum(axis=1)
            required = _required_rings(xp, nodes, counts, partial=partial)
            for factor in strict:
                settings = dict(factor.parameters)
                coordinate = _ring_radius(xp, nodes, settings["radial"])
                structure._radial_weights("table", settings, coordinate[required], xp)
        else:
            for factor in strict:
                structure._weights(factor, nodes.q[valid], xp)


def _weighted(cp, nodes, power, factor, *, partial=False):
    source_valid = cp.isfinite(power[0] if nodes.n_angles else power)
    if not nodes.n_angles:
        weight = cp.zeros(len(nodes.q), dtype=cp.float64)
        weight[source_valid] = structure._weights(factor, nodes.q[source_valid], cp)
        return (power * weight).reshape(nodes.shape)
    counts = source_valid.reshape(-1, nodes.n_angles).sum(axis=1)
    required = _required_rings(cp, nodes, counts, partial=partial)
    if factor.kind in ("unity", "table", "hardsphere"):
        settings = dict(factor.parameters)
        radius = _ring_radius(cp, nodes, settings.get("radial", "q"))
        weight = cp.zeros(len(counts), dtype=cp.float64)
        weight[required] = structure._radial_weights(factor.kind, settings, radius[required], cp)
        w = weight[:, None]
    else:
        selected = (source_valid.reshape(-1, nodes.n_angles) & required[:, None]).ravel()
        weight = cp.zeros(len(nodes.q), dtype=cp.float64)
        weight[selected] = structure._weights(factor, nodes.q[selected], cp)
        w = weight.reshape(-1, nodes.n_angles)
    beta = cp.arange(nodes.n_angles, dtype=cp.float64)*(2*np.pi/nodes.n_angles)
    x, y, z = (plane.reshape(-1, nodes.n_angles) for plane in power)
    a, b, c = (x+y)/2, (x-y)/2, z/2
    terms = cp.stack((a, b*cp.cos(2*beta) + c*cp.sin(2*beta),
                      b*cp.sin(2*beta) - c*cp.cos(2*beta)))
    h0, hc, hs = cp.nansum(terms*w, axis=2) / cp.maximum(counts, 1)
    source = nodes.target_map
    result = h0[source] + hc[source]*cp.cos(2*nodes.chi) + hs[source]*cp.sin(2*nodes.chi)
    if nodes.target_omega is not None:
        result *= nodes.target_omega
    return cp.where(nodes.target_live & required[source], result, cp.nan).reshape(nodes.shape)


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
    sampling: dict
    source_metadata: dict | None = None

    def result(self, factor, *, panels=None, spin_provenance=None):
        cp = self.cp
        morph = self.morphology
        result = []
        for i, energy in enumerate(self.energies):
            if panels is None:
                panel = _weighted(cp, self.grid[energy], self.powers[energy], factor, partial=bool(morph.RotMask))
            else:
                panel = panels[energy]
            result.append(panel if self.poses is not None else self.output.finish(self.runtime, cp, panel, i))
        data = cp.stack(result)
        if cp is not np and self.runtime._result_residency(morph) == "host":
            data = cp.asnumpy(data)
        ray_metadata = {**self.rays.metadata(), "angle_policy": "coherent_identical_motif",
                        "forward_origin": "masked_measurement_raw_basis", "finite_sampling": self.sampling["method"],
                        "support_reason_labels": self.rays.support_columns}
        if self.source_metadata is None:
            ray_metadata.update(occupied_origin="voxel_center",
                                finite_dense_pair_upper_bound=max(len(g.q) for g in self.grid.values())
                                                              * math.prod(morph.NumZYX))
        else:
            ray_metadata["occupied_origin"] = self.source_metadata["origin"]
        attrs = {"structure_factor": json_record(factor.record()), "structure_normalization": "per_site",
                 "finite_sampling": self.sampling["method"], "finite_provenance": json_record(self.sampling)}
        if spin_provenance is not None:
            attrs["spin_replay"] = spin_provenance
        if self.poses is not None:
            labels = cp.arange(len(self.rays.support_columns))
            counts = cp.stack([(self.grid[e].reasons.reshape(len(self.poses.angles), -1, 1) == labels).sum(axis=1)
                               for e in self.energies])
            result = self.poses.result(morph, data, counts if cp is np else cp.asnumpy(counts), self.energies, self.padding)
            geometry = json.loads(result.attrs["ray_geometry"])
            geometry.update(finite_sampling=self.sampling["method"],
                            forward_origin="masked_measurement_raw_basis", occupied_origin=ray_metadata["occupied_origin"])
            result.attrs.update(attrs, ray_geometry=json_record(geometry))
        else:
            plan = self.output.reduction_plan
            if self.output.radial_window is not None:
                plan = self.output.radial_window.public_plan(plan, data.shape)
            result = self.runtime._assemble_result(
                morph, data, self.energies, reduction_plan=plan, shape_override=self.rays.fft_shape,
                padding_attrs=self.padding, ray_metadata=ray_metadata, ray_detector=self.rays.detector,
            )
            result_attrs = getattr(result, "attrs", getattr(result, "padding_attrs", {}))
            if self.source_metadata is not None:
                result_attrs.pop("shape_zyx", None)
                result_attrs.pop("z_dim", None)
            result_attrs.update(attrs)
        return result


def prepare_response(runtime, morphology, cp, host, *, max_bytes=_DEFAULT_BYTES, factors=(), sampling=None):
    options = morphology._backend_options
    sampling = normalize_sampling(sampling, options)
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
                                runtime._result_layout(morphology), padding, rays, active=True)
    nodes = options.get("powder_azimuth_samples", 180) if options.get("powder") == "2d" else 0
    # Cap the entire collection, including q and all response components.
    headroom = cp.cuda.runtime.memGetInfo()[0]//3
    limit = min(int(max_bytes), headroom)
    grid = {energy: _nodes(cp, rays, output, poses, energy, nodes=nodes,
                          byte_limit=limit//len(distinct), result_index=energies.index(energy)) for energy in distinct}
    plan = _Endpoints(rays, grid)
    # The q cap chooses detector pixels or reduced bins. Keep their source donors.
    rays.q_max = None
    _check_factors(cp, plan, factors, partial=bool(morphology.RotMask))
    recorder = runtime._segment_recorder(morphology, cp)
    node_bytes = sum(value.nbytes for item in grid.values() for value in vars(item).values()
                     if hasattr(value, "nbytes"))
    result_bytes = sum(8*math.prod(grid[e].shape) for e in energies)
    power_bytes = sum(len(g.q)*(25 if g.n_angles else 9) for g in grid.values())
    powers = _measure(cp, distinct, host_coefficients(morphology, host, distinct), runtime,
                      morphology, plan, occupied, recorder,
                      byte_limit=limit-node_bytes-power_bytes-3*result_bytes,
                      requested=int(max_bytes), headroom=headroom, sampling=sampling)
    seconds, segments, method = recorder.finalize()
    if recorder.selected_segments:
        morphology._backend_timings = dict(measurement=method, selected_segments=list(recorder.selected_segments),
                                           segment_seconds=seconds, segment_measurements=segments)
        if recorder.execution is not None:
            morphology._backend_timings.update(execution=recorder.execution.as_dict())
    retained = sum(arr.nbytes for item in grid.values() for arr in vars(item).values() if hasattr(arr, "nbytes"))
    retained += sum(arr.nbytes for arr in powers.values())
    return _Response(runtime, morphology, cp, energies, rays, output, poses, padding, grid, powers, retained, plan.sampling)


def run_structure(runtime, morphology, cp, *, return_xarray):
    options = morphology._backend_options
    factor = structure._decode(options["structure_factor"])
    if "structure_annuli" in options:
        from .._structure_annuli import AnnularResult,prepare,iter_apply

        with prepare(morphology,options["structure_host"],cp,options["structure_annuli"],
                     _DEFAULT_BYTES,factors=(factor,)) as response:
            result = AnnularResult(next(iter_apply(response._meta,response._payloads,(factor,),xp=cp)))
    else:
        response = prepare_response(runtime, morphology, cp, options["structure_host"],
                                    factors=(factor,), sampling=options.get("structure_sampling"))
        count = options.get("structure_positional_samples")
        if count is None:
            result = response.result(factor)
        else:
            from .._structure_response import PreparedResponse
            from .._structure_spin_trial import SpinReplay

            with PreparedResponse.from_source(response, options["structure_host"]) as bank:
                split = SpinReplay(bank, count=count, xp=cp, resolution=options.get("structure_resolution", "unchecked"))
                panels, provenance = split._evaluate(factor)
                result = response.result(factor, panels=panels, spin_provenance=provenance)
    morphology._backend_result = result
    morphology.scatteringPattern = result
    morphology._simulated = True
    return result.to_xarray() if return_xarray else result
