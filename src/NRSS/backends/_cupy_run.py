"""Schedule one CuPy projection run and retain its result."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .._beam import use_ray_geometry
from .._detector_geometry import HC_EV_NM
from ._cupy_forward import suppressed_origin_attrs


XYZ_ENERGY_TILE_KEY = "_private_xyz_energy_tile"


def _reclaim_workspace(cp):
    cp.cuda.get_current_stream().synchronize()
    cp.fft.config.clear_plan_cache()
    cp.get_default_memory_pool().free_all_blocks()


def _try_basis(build_basis, energies, cp):
    try:
        return build_basis(energies)
    except cp.cuda.memory.OutOfMemoryError:
        # Return through a fresh frame so the failed allocation traceback can
        # release the buffers before the pool is trimmed.
        return None


def _project_smaller_basis_tiles(
    cp, energies, build_basis, project_energy, shape,
):
    start = 0
    width = max(1, len(energies) // 2)
    while start < len(energies):
        tile = energies[start:start + width]
        basis = _try_basis(build_basis, tile, cp)
        if basis is None:
            _reclaim_workspace(cp)
            if width == 1:
                free_bytes, _ = cp.cuda.runtime.memGetInfo()
                field_bytes = math.prod(shape) * np.dtype(np.float32).itemsize
                raise RuntimeError(
                    f"Compact R2C for ZYX shape {shape} exceeded available GPU memory with one energy. "
                    f"One real working field needs {field_bytes / 2**20:.0f} MiB "
                    f"and CUDA reports {free_bytes / 2**20:.0f} MiB free. "
                    "Reduce the morphology size or free GPU memory."
                )
            width = max(1, width // 2)
            continue
        for index, energy in enumerate(tile):
            yield project_energy(basis, index, energy, start + index)
        del basis
        start += len(tile)


def _allocate_result_storage(
    runtime, cp, projection, energy_count, chunk_size, host_result, batch_reduction, reduction_plan, radial_window,
):
    chunk_buffers = integrated_chunk = reduced_chunk = None
    shape = (energy_count, *projection.shape)
    if batch_reduction:
        shape = reduction_plan.result_shape
        if radial_window is not None:
            shape = (*shape[:-1], radial_window.indices.size)
        result_data = runtime._allocate_host_result_buffer(shape, np.float64)
        # The compute stream finishes reading the detector batch before
        # reusing it. A separate reduced batch is the source of each copy.
        chunk_buffers = (cp.empty((chunk_size, *projection.shape), dtype=projection.dtype),)
        integrated_chunk = cp.empty(
            (chunk_size, reduction_plan.chi.size, reduction_plan.q.size), dtype=cp.float64,
        )
        if reduction_plan.result_layout != "integrated":
            reduced_chunk = cp.empty(
                (chunk_size, *reduction_plan.result_shape[1:]), dtype=cp.float64,
            )
    elif host_result:
        result_data = runtime._allocate_host_result_buffer(shape, projection.dtype)
        if chunk_size > 1:
            chunk_buffers = tuple(
                cp.empty((chunk_size, *projection.shape), dtype=projection.dtype) for _ in range(2)
            )
    else:
        result_data = cp.empty(shape, dtype=projection.dtype)
    return result_data, chunk_buffers, integrated_chunk, reduced_chunk


def run_projection(runtime, morphology, cp, ndimage, *, stdout, stderr, return_xarray):
    options = morphology._backend_options
    if "structure_factor" in options:
        from ._cupy_structure import run_structure

        return run_structure(runtime, morphology, cp, return_xarray=return_xarray)
    if "depth_sampling" in options:
        from ._cupy_continuous_depth import run_continuous_depth

        return run_continuous_depth(runtime, morphology, cp, return_xarray=return_xarray)
    if ("sample_rotation_angles" in options
            or options.get("detector", {}).get("kind") == "fourier_section"):
        from ._cupy_observations import run_observation

        return run_observation(runtime, morphology, cp, return_xarray=return_xarray)
    recorder = runtime._segment_recorder(morphology, cp)
    morphology._backend_timings = {}
    runtime._update_kernel_reports(morphology)

    energies = tuple(float(energy) for energy in morphology.Energies)
    result_residency = runtime._result_residency(morphology)
    result_layout = runtime._result_layout(morphology)
    host_result = result_residency == "host"
    reduced_result = runtime._uses_reduced_result_layout(result_layout)
    chunk_size = runtime._result_chunk_size(
        morphology,
        energy_count=len(energies),
    )
    copy_stream = cp.cuda.Stream(non_blocking=True) if host_result else None
    pending_copy_done = None
    pending_host_projection = None
    chunk_buffers = None
    integrated_chunk = None
    reduced_chunk = None
    reduction_plan = None
    radial_window = None
    detector_window = None
    projection_demand = None
    q_max = morphology.backend_options.get("q_max")
    active_chunk_buffer_index = 0
    active_chunk_start = 0
    active_chunk_fill = 0
    window = None
    energy_basis = None
    tiled_energies = None
    basis_mode = "compact_r2c"
    virtual_shape = runtime._virtual_padding_shape(morphology)
    padding_attrs = runtime._virtual_padding_metadata(morphology, virtual_shape)
    powder_plan = None
    ray_plan = None
    ray_counts = []
    ray_support_counts = {}
    aligned_ray = False
    logical_shape = runtime._shape_tuple(morphology, virtual_shape)
    if morphology._backend_options.get("powder", "none") != "none":
        from ._cupy_powder import build_powder_plan

        powder_plan = build_powder_plan(runtime, morphology, cp, logical_shape, energies, result_layout, padding_attrs)
        reduction_plan = powder_plan.output.reduction_plan
        radial_window = powder_plan.output.radial_window
    elif use_ray_geometry(morphology._backend_options):
        from ._cupy_rays import FourierRayPlan

        ray_plan = FourierRayPlan.build(morphology, runtime, virtual_shape or tuple(morphology.NumZYX))
        if reduced_result:
            # The radial window selects outputs. Donor pixels can lie outside it.
            ray_plan.q_max = None
        detector = ray_plan.detector
        aligned_ray = detector.beam_aligned
        ray_plan.omit_forward = (
            aligned_ray
            and detector.beam.k_in == (0., 0., 1.)
            and ray_plan.fourier_order == "physical"
            and ray_plan.interpolation == "linear_intensity"
        )
        if ray_plan.omit_forward:
            padding_attrs = suppressed_origin_attrs(padding_attrs)
        padding_attrs = {**(padding_attrs or {}),
                         "sector_polarization_offset_deg": detector.sector_offset(calibrated=not aligned_ray)}
        if aligned_ray:
            padding_attrs["detector_grid_convention"] = "reciprocal_rays_v1"
    endpoints = powder_plan.endpoint_plan if powder_plan is not None else ray_plan
    omit_forward = (
        endpoints is None
        and morphology._backend_options["fourier_order"] == "physical"
        and morphology._backend_options["rotation_convention"] != "legacy_pixel"
    )
    if omit_forward:
        padding_attrs = suppressed_origin_attrs(padding_attrs)
    dc_phase_aligned = (
        endpoints is not None
        and morphology._backend_options["fourier_order"] == "physical"
        and morphology._backend_options.get("interpolation") == "linear_amplitude"
    )
    material_options = {} if endpoints is None else {"required_components": endpoints.components}
    runtime_materials = recorder.measure(
        "A2", lambda: runtime._runtime_material_views(morphology, cp, **material_options),
    )
    if q_max is not None and endpoints is None:
        if result_layout == "detector":
            from ._cupy_q_window import CartesianQWindow

            qy, qx = runtime._detector_q_axes(morphology, logical_shape[1:])
            detector_window = CartesianQWindow.plan(qy, qx, energies, logical_shape, q_max, cp)
        else:
            from ._cupy_q_window import RadialQWindow

            with recorder.range("reduction"):
                reduction_plan = runtime._reduced_result_plan(
                    morphology=morphology,
                    projection_shape=logical_shape[1:],
                    energies=energies,
                    cp=cp,
                    result_layout=result_layout,
                    shape_override=virtual_shape,
                    padding_attrs=padding_attrs,
                    omit_forward=omit_forward,
                )
                radial_window = RadialQWindow.plan(reduction_plan, q_max, cp)
                reduction_plan = replace(reduction_plan, source_q_count=radial_window.source_q_count)
        from ._cupy_q_window import ProjectionDemand

        projection_demand = ProjectionDemand.plan(
            runtime, morphology, cp, logical_shape[1:], detector_window, reduction_plan,
        )
    # Calibrated rays use bounded sampling. Ordinary reductions use one
    # fused projection per energy.
    direct = ray_plan is not None and reduced_result
    if direct:
        from . import _cupy_direct_reduction

        direct_angles = None
        direct_setup = None
        with recorder.range("reduction"):
            if reduction_plan is None:
                if not aligned_ray:
                    reduction_plan, direct_angles = _cupy_direct_reduction.calibrated_reduction(
                        runtime, morphology, detector, energies, cp, result_layout, padding_attrs,
                        logical_shape, omit_forward=ray_plan.omit_forward,
                    )
                else:
                    reduction_plan = runtime._reduced_result_plan(
                        morphology=morphology, projection_shape=logical_shape[1:], energies=energies,
                        cp=cp, result_layout=result_layout, shape_override=virtual_shape,
                        padding_attrs=padding_attrs, omit_forward=ray_plan.omit_forward,
                    )
            if q_max is not None:
                from ._cupy_q_window import RadialQWindow

                radial_window = RadialQWindow.plan(reduction_plan, q_max, cp)
                reduction_plan = replace(reduction_plan, source_q_count=radial_window.source_q_count)
                if aligned_ray:
                    # An outer donor can lie one full pixel step past the last
                    # native ring needed for remapping. Bound the norm after
                    # accounting for both axes and the least incident k.
                    step_x, step_y = detector.step_xy
                    count = radial_window.source_q_count
                    radius = max(0, count - 1) * reduction_plan.radial_step_pixels[1] * step_x
                    radius += math.hypot(step_x, step_y)
                    k_min = 2 * math.pi / (HC_EV_NM / min(energies))
                    if radius < k_min:
                        qz = -radius**2 / (k_min + math.sqrt(k_min*k_min - radius*radius))
                        ray_plan.q_max = math.hypot(radius, qz) * (1 + 1e-9)

    virtual_options = {"shape_override": virtual_shape, "recorder": recorder} if virtual_shape else {}
    if projection_demand is not None and projection_demand.source.shape != projection_demand.logical_shape:
        virtual_options["pixel_region"] = projection_demand.source
    xyz_plan = None
    if endpoints is not None:
        virtual_options["ray_plan"] = endpoints
        if dc_phase_aligned:
            virtual_options["dc_phase_aligned"] = True
        if direct:
            virtual_options["ray_support_counts"] = ray_support_counts
    if endpoints is None and virtual_shape is not None and "virtual_3d_pad_to" in morphology.backend_options:
        from ._cupy_xyz_policy import xyz_performance_plan

        xyz_plan = xyz_performance_plan(
            morphology._backend_runtime_state, morphology.NumZYX, virtual_shape,
            energies, result_layout, result_residency, chunk_size,
        )
        virtual_options["xyz_plan"] = xyz_plan
    if powder_plan is not None:
        def project_energy(basis, index, energy, result_index):
            return powder_plan.project(runtime, morphology, cp, basis, index, energy, result_index, recorder)
    elif direct:
        def project_energy(basis, index, energy, result_index):
            nonlocal direct_setup
            if recorder.execution is not None:
                recorder.execution.record_tile("compact_r2c_rays", (energy,))
            stencils = direct_setup
            if stencils is None:
                with recorder.range("reduction"):
                    stencils = _cupy_direct_reduction.ray_stencils(
                        reduction_plan, detector, cp, direct_angles, energy,
                    )
                if aligned_ray or detector.kind == "physical":
                    direct_setup = stencils
            if recorder.execution is not None:
                trace = stencils.allocation_trace(detector.shape)
                recorder.execution.direct_reduction.append(
                    {"energy_ev": energy, "projection": detector.kind, **trace}
                )
            with recorder.range("D"):
                legacy_boundary = aligned_ray and ray_plan.fourier_order == "legacy_igor"
                polar = stencils.sample(cp, lambda rectangle: ray_plan.project_rectangle(
                    basis, index, energy, cp, rectangle,
                ), skip_zero=not legacy_boundary or ray_plan.omit_forward, legacy_boundary=legacy_boundary)
            ray_counts.append(ray_support_counts[energy])
            with recorder.range("reduction"):
                return _cupy_direct_reduction.finalize(
                    runtime, cp, polar, reduction_plan, radial_window, result_index,
                )
    elif ray_plan is None:
        def project_energy(basis, index, energy, result_index):
            return runtime._run_energy_from_basis(
                morphology, basis, basis_mode, index, energy, cp, ndimage, recorder, projection_demand,
                omit_forward=omit_forward, reduced=reduced_result,
            )
    else:
        def project_energy(basis, index, energy, result_index):
            if recorder.execution is not None:
                recorder.execution.record_tile("compact_r2c_rays", (energy,))
            projection, counts = recorder.measure("D", lambda: ray_plan.project(basis, index, energy, cp))
            ray_counts.append(counts)
            return projection

    result_data = None
    try:
        window = recorder.measure(
            "C",
            lambda: runtime._window_tensor(
                morphology,
                cp,
                shape_override=virtual_shape or runtime._segment_c_shape_override(morphology),
                separable=True,
                lateral_only=virtual_shape is not None,
            ),
        )
        from ._cupy_energy_basis import build_energy_basis

        def build_basis(tile):
            basis = recorder.measure(
                "basis_build",
                lambda: build_energy_basis(
                    runtime, morphology, cp, runtime_materials, tile, window, basis_mode, recorder.execution,
                    **virtual_options,
                ),
            )
            if recorder.execution is not None:
                recorder.execution.record_basis(basis)
            return basis

        energy_basis = _try_basis(build_basis, energies, cp)
        if energy_basis is None:
            _reclaim_workspace(cp)
            energy_basis = _try_basis(build_basis, energies, cp)
        if energy_basis is None:
            _reclaim_workspace(cp)
            tiled_energies = _project_smaller_basis_tiles(
                cp, energies, build_basis, project_energy, runtime._shape_tuple(morphology, virtual_shape),
            )
        else:
            runtime_materials = None
            window = None
        default_tile = xyz_plan.energy_tile if xyz_plan is not None else None
        tile_request = morphology._backend_runtime_state.get(XYZ_ENERGY_TILE_KEY, default_tile)
        reduce_panels = reduced_result and not direct and powder_plan is None
        if reduce_panels and projection_demand is not None:
            reduction_plan = replace(reduction_plan, projection_demand=projection_demand)
        if endpoints is None and energy_basis is not None and tile_request is not None:
            from ._cupy_energy_tiles import make_xyz_energy_projector

            projector = make_xyz_energy_projector(
                runtime, morphology, cp, energy_basis, energies, tile_request, recorder,
                pixel_region=None if projection_demand is None else projection_demand.source,
            )
            if projector is not None:
                tiled_energies = runtime._iter_xyz_tile_projections(
                    morphology, energy_basis, projector, energies, cp, ndimage, recorder, projection_demand,
                    omit_forward=omit_forward, reduced=reduced_result,
                )
                reduce_panels = reduced_result
        batch_reduction = reduce_panels and host_result and chunk_size > 1

        def reduce_chunk(panels, energy_start, *, integrated_out=None, reduced_out=None):
            with recorder.range("reduction"):
                integrated = runtime._integrate_projection_chunk(
                    panels, energy_start=energy_start, reduction_plan=reduction_plan, cp=cp, out=integrated_out,
                )
                reduced = runtime._reduce_integrated_chunk_for_layout(
                    integrated, reduction_plan=reduction_plan, cp=cp, out=reduced_out,
                )
                if recorder.execution is not None and omit_forward and reduction_plan.source_q_count != 0:
                    recorder.execution.forward_origin["polar_launches"] += 1
                return radial_window.select(reduced, energy_start, cp) if radial_window else reduced

        runtime._emit_result_streaming_summary(
            stdout=stdout,
            result_residency=result_residency,
            chunk_size=chunk_size,
            result_layout=result_layout,
        )

        with runtime._iter_completed_energies(
            morphology,
            energies,
            stdout=stdout,
            stderr=stderr,
        ) as energy_iter:
            for energy_index, energy in energy_iter:
                with recorder.range("energy"):
                    if tiled_energies is not None:
                        projection = next(tiled_energies)
                    else:
                        projection = project_energy(energy_basis, energy_index, energy, energy_index)
                if detector_window is not None:
                    projection = detector_window.select(projection, energy, cp, cropped=projection_demand is not None)
                if reduce_panels and reduction_plan is None:
                    with recorder.range("reduction"):
                        reduction_plan = runtime._reduced_result_plan(
                            morphology=morphology, projection_shape=logical_shape[1:], energies=energies,
                            cp=cp, result_layout=result_layout, shape_override=virtual_shape,
                            padding_attrs=padding_attrs, omit_forward=omit_forward,
                        )
                if reduce_panels and not batch_reduction:
                    projection = reduce_chunk(projection[None], energy_index)[0]
                if result_data is None:
                    result_data, chunk_buffers, integrated_chunk, reduced_chunk = _allocate_result_storage(
                        runtime, cp, projection, len(energies), chunk_size, host_result, batch_reduction,
                        reduction_plan, radial_window,
                    )
                if not host_result:
                    result_data[energy_index] = projection
                elif chunk_size == 1:
                    if pending_copy_done is not None:
                        recorder.measure("synchronization", pending_copy_done.synchronize)
                    pending_copy_done = runtime._enqueue_host_copy(
                        projection, result_data[energy_index], copy_stream, cp, recorder,
                    )
                    pending_host_projection = projection
                else:
                    buffer = chunk_buffers[active_chunk_buffer_index]
                    buffer[active_chunk_fill] = projection
                    del projection
                    active_chunk_fill += 1
                    if active_chunk_fill == chunk_size or energy_index == len(energies) - 1:
                        if pending_copy_done is not None:
                            recorder.measure("synchronization", pending_copy_done.synchronize)
                        copy_source = buffer[:active_chunk_fill]
                        if batch_reduction:
                            copy_source = reduce_chunk(
                                copy_source, active_chunk_start,
                                integrated_out=integrated_chunk[:active_chunk_fill],
                                reduced_out=None if reduced_chunk is None else reduced_chunk[:active_chunk_fill],
                            )
                            pending_host_projection = copy_source
                        pending_copy_done = runtime._enqueue_host_copy(
                            copy_source, result_data[active_chunk_start:energy_index + 1],
                            copy_stream, cp, recorder,
                        )
                        active_chunk_start = energy_index + 1
                        active_chunk_fill = 0
                        if not batch_reduction:
                            active_chunk_buffer_index = 1 - active_chunk_buffer_index
                    continue
                del projection
    finally:
        if pending_copy_done is not None:
            recorder.measure("synchronization", pending_copy_done.synchronize)
            pending_copy_done = None
        if tiled_energies is not None:
            tiled_energies.close()
        if pending_host_projection is not None:
            del pending_host_projection
        if copy_stream is not None:
            recorder.measure("synchronization", copy_stream.synchronize)
        if window is not None:
            del window
        del runtime_materials, energy_basis
    if q_max is not None and endpoints is None and recorder.execution is not None:
        report = {
            "q_max": q_max,
            "returned_cells": result_data.size,
            "returned_bytes": result_data.nbytes,
        }
        if radial_window is not None:
            report.update(polar_source_bins=radial_window.source_q_count, full_polar_bins=reduction_plan.q.size)
        full_cells = math.prod(logical_shape[1:])
        report.update(
            full_detector_cells_per_energy=full_cells,
            projection_cells_per_energy=full_cells if projection_demand is None else projection_demand.source.size,
            rotation_cells_per_energy=full_cells if projection_demand is None else projection_demand.output.size,
        )
        if projection_demand is not None:
            report["projection_rectangle"] = {
                "origin_yx": projection_demand.source.origin, "shape_yx": projection_demand.source.shape,
            }
        recorder.execution.q_window = report
    if radial_window is not None:
        reduction_plan = radial_window.public_plan(reduction_plan, result_data.shape)
    ray_options = {}
    if powder_plan is not None:
        ray_options = {"ray_metadata": powder_plan.metadata(), "ray_detector": powder_plan.output.detector}
    elif ray_plan is not None:
        ray_plan_attributes = {**ray_plan.metadata(), "q_max_nm_inv": q_max}
        ray_plan_attributes["support_counts"] = {
            "columns": list(ray_plan.support_columns),
            "by_energy": cp.asnumpy(cp.stack(ray_counts)).tolist(),
        }
        ray_options = {"ray_metadata": ray_plan_attributes, "ray_detector": ray_plan.detector}
    if dc_phase_aligned:
        ray_options["ray_metadata"]["forward_fourier_sample"] = "phase_aligned_axial_mean"
    result = recorder.measure(
        "F",
        lambda: runtime._assemble_result(
            morphology=morphology,
            result_data=result_data,
            energies=energies,
            reduction_plan=reduction_plan,
            shape_override=virtual_shape,
            padding_attrs=padding_attrs,
            detector_window=detector_window,
            **ray_options,
        ),
    )
    output = result.to_xarray() if return_xarray else result
    segment_seconds, segment_measurements, measurement = recorder.finalize()
    if recorder.selected_segments:
        morphology._backend_timings = {
            "measurement": measurement,
            "selected_segments": list(recorder.selected_segments),
            "segment_seconds": segment_seconds,
            "segment_measurements": segment_measurements,
        }
        if recorder.execution is not None:
            morphology._backend_timings.update(
                execution=recorder.execution.as_dict(),
                sample_seconds=recorder.sample_seconds,
            )
    runtime._update_kernel_reports(morphology)
    morphology._backend_result = result
    morphology.scatteringPattern = result
    morphology._simulated = True
    morphology._lock_results()

    return output
