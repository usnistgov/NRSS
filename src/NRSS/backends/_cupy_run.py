"""Schedule one CuPy projection run and retain its result."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .._beam import use_ray_geometry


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
            yield project_energy(basis, index, energy)
        del basis
        start += len(tile)


def run_projection(runtime, morphology, cp, ndimage, *, stdout, stderr, return_xarray):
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
    integrated_chunk_buffers = None
    reduced_chunk_buffers = None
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
    ray_plan = None
    ray_counts = []
    if use_ray_geometry(morphology._backend_options):
        from ._cupy_rays import FourierRayPlan

        ray_plan = FourierRayPlan.build(morphology, runtime, virtual_shape or tuple(morphology.NumZYX))
        if reduced_result and (
            ray_plan.detector.kind != "reciprocal"
            or not np.allclose(ray_plan.detector.normal, ray_plan.detector.beam.k_in, rtol=0, atol=1e-10)
        ):
            raise ValueError("This detector frame requires result_layout='detector'.")
        if reduced_result:
            detector = ray_plan.detector
            e = detector.beam.electric_field
            offset = math.degrees(math.atan2(np.dot(e, detector.v), np.dot(e, detector.u)))
            padding_attrs = {**(padding_attrs or {}), "detector_grid_convention": "reciprocal_rays_v1",
                             "sector_polarization_offset_deg": offset}
    material_options = {} if ray_plan is None else {"required_components": ray_plan.components}
    runtime_materials = recorder.measure(
        "A2", lambda: runtime._runtime_material_views(morphology, cp, **material_options),
    )
    if q_max is not None and ray_plan is None:
        logical_shape = runtime._shape_tuple(morphology, virtual_shape)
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
                )
                radial_window = RadialQWindow.plan(reduction_plan, q_max, cp)
                reduction_plan = replace(reduction_plan, source_q_count=radial_window.source_q_count)
        from ._cupy_q_window import ProjectionDemand

        projection_demand = ProjectionDemand.plan(
            runtime, morphology, cp, logical_shape[1:], detector_window, reduction_plan,
        )
    virtual_options = {"shape_override": virtual_shape, "recorder": recorder} if virtual_shape else {}
    if projection_demand is not None and projection_demand.source.shape != projection_demand.logical_shape:
        virtual_options["pixel_region"] = projection_demand.source
    xyz_plan = None
    if ray_plan is not None:
        virtual_options["ray_plan"] = ray_plan
    if ray_plan is None and virtual_shape is not None and "virtual_3d_pad_to" in morphology.backend_options:
        from ._cupy_xyz_policy import xyz_performance_plan

        xyz_plan = xyz_performance_plan(
            morphology._backend_runtime_state, morphology.NumZYX, virtual_shape,
            energies, result_layout, result_residency, chunk_size,
        )
        virtual_options["xyz_plan"] = xyz_plan
    if ray_plan is None:
        def project_energy(basis, index, energy):
            return runtime._run_energy_from_basis(
                morphology, basis, basis_mode, index, energy, cp, ndimage, recorder, projection_demand,
            )
    else:
        def project_energy(basis, index, energy):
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
        if projection_demand is not None and reduction_plan is not None:
            reduction_plan = replace(reduction_plan, projection_demand=projection_demand)
        tile_request = morphology._backend_runtime_state.get(
            XYZ_ENERGY_TILE_KEY, xyz_plan.energy_tile if xyz_plan is not None else None,
        )
        if ray_plan is None and energy_basis is not None and tile_request is not None:
            from ._cupy_energy_tiles import make_xyz_energy_projector

            projector = make_xyz_energy_projector(
                runtime, morphology, cp, energy_basis, energies, tile_request, recorder,
                pixel_region=None if projection_demand is None else projection_demand.source,
            )
            if projector is not None:
                tiled_energies = runtime._iter_xyz_tile_projections(
                    morphology, energy_basis, projector, energies, cp, ndimage, recorder, projection_demand,
                )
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
                        projection = project_energy(energy_basis, energy_index, energy)
                if detector_window is not None:
                    projection = detector_window.select(projection, energy, cp, cropped=projection_demand is not None)
                if reduction_plan is None and reduced_result:
                    with recorder.range("reduction"):
                        reduction_plan = runtime._reduced_result_plan(
                            morphology=morphology,
                            projection_shape=projection.shape,
                            energies=energies,
                            cp=cp,
                            result_layout=result_layout,
                            shape_override=virtual_shape,
                            padding_attrs=padding_attrs,
                        )
                if result_data is None:
                    if reduced_result:
                        result_shape = reduction_plan.result_shape
                        if radial_window is not None:
                            result_shape = (*result_shape[:-1], radial_window.indices.size)
                        result_dtype = np.float64
                    else:
                        result_shape = (len(energies), *projection.shape)
                        result_dtype = projection.dtype
                    if host_result:
                        result_data = runtime._allocate_host_result_buffer(result_shape, result_dtype)
                        if chunk_size > 1:
                            if reduced_result:
                                chunk_buffers = (
                                    cp.empty((chunk_size, *projection.shape), dtype=projection.dtype),
                                    cp.empty((chunk_size, *projection.shape), dtype=projection.dtype),
                                )
                                integrated_chunk_buffers = (
                                    cp.empty(
                                        (chunk_size, reduction_plan.chi.size, reduction_plan.q.size),
                                        dtype=cp.float64,
                                    ),
                                    cp.empty(
                                        (chunk_size, reduction_plan.chi.size, reduction_plan.q.size),
                                        dtype=cp.float64,
                                    ),
                                )
                                if result_layout != "integrated":
                                    reduced_chunk_buffers = (
                                        cp.empty((chunk_size, *reduction_plan.result_shape[1:]), dtype=cp.float64),
                                        cp.empty((chunk_size, *reduction_plan.result_shape[1:]), dtype=cp.float64),
                                    )
                            else:
                                chunk_buffers = (
                                    cp.empty((chunk_size, *projection.shape), dtype=projection.dtype),
                                    cp.empty((chunk_size, *projection.shape), dtype=projection.dtype),
                                )
                    else:
                        if reduced_result:
                            result_data = cp.empty(result_shape, dtype=cp.float64)
                        else:
                            result_data = cp.empty(result_shape, dtype=projection.dtype)
                if reduced_result:
                    if host_result:
                        if int(chunk_size) == 1:
                            if pending_copy_done is not None:
                                recorder.measure("synchronization", pending_copy_done.synchronize)
                                pending_copy_done = None
                                if pending_host_projection is not None:
                                    del pending_host_projection
                                    pending_host_projection = None
                            with recorder.range("reduction"):
                                integrated_projection = runtime._integrate_projection_chunk(
                                    projection[None, ...],
                                    energy_start=energy_index,
                                    reduction_plan=reduction_plan,
                                    cp=cp,
                                )[0]
                                del projection
                                if result_layout != "integrated":
                                    reduced_projection = runtime._reduce_integrated_chunk_for_layout(
                                        integrated_projection[None, ...],
                                        reduction_plan=reduction_plan,
                                        cp=cp,
                                    )[0]
                                    del integrated_projection
                                else:
                                    reduced_projection = integrated_projection
                                if radial_window is not None:
                                    reduced_projection = radial_window.select(
                                        reduced_projection[None, ...], energy_index, cp,
                                    )[0]
                            pending_copy_done = runtime._enqueue_host_copy(
                                reduced_projection, result_data[energy_index], copy_stream, cp, recorder
                            )
                            pending_host_projection = reduced_projection
                        else:
                            chunk_buffer = chunk_buffers[active_chunk_buffer_index]
                            integrated_chunk_buffer = integrated_chunk_buffers[active_chunk_buffer_index]
                            chunk_buffer[active_chunk_fill] = projection
                            active_chunk_fill += 1
                            del projection
                            if active_chunk_fill == chunk_buffer.shape[0] or energy_index == len(energies) - 1:
                                chunk_stop = active_chunk_start + active_chunk_fill
                                if pending_copy_done is not None:
                                    recorder.measure("synchronization", pending_copy_done.synchronize)
                                    pending_copy_done = None
                                with recorder.range("reduction"):
                                    runtime._integrate_projection_chunk(
                                        chunk_buffer[:active_chunk_fill],
                                        energy_start=active_chunk_start,
                                        reduction_plan=reduction_plan,
                                        cp=cp,
                                        out=integrated_chunk_buffer[:active_chunk_fill],
                                    )
                                    chunk_to_copy = integrated_chunk_buffer[:active_chunk_fill]
                                    if result_layout != "integrated":
                                        reduced_chunk_buffer = reduced_chunk_buffers[active_chunk_buffer_index]
                                        runtime._reduce_integrated_chunk_for_layout(
                                            integrated_chunk_buffer[:active_chunk_fill],
                                            reduction_plan=reduction_plan,
                                            cp=cp,
                                            out=reduced_chunk_buffer[:active_chunk_fill],
                                        )
                                        chunk_to_copy = reduced_chunk_buffer[:active_chunk_fill]
                                    if radial_window is not None:
                                        chunk_to_copy = radial_window.select(chunk_to_copy, active_chunk_start, cp)
                                pending_copy_done = runtime._enqueue_host_copy(
                                    chunk_to_copy, result_data[active_chunk_start:chunk_stop], copy_stream, cp, recorder
                                )
                                active_chunk_start = chunk_stop
                                active_chunk_fill = 0
                                active_chunk_buffer_index = 1 - active_chunk_buffer_index
                    else:
                        with recorder.range("reduction"):
                            integrated_projection = runtime._integrate_projection_chunk(
                                projection[None, ...],
                                energy_start=energy_index,
                                reduction_plan=reduction_plan,
                                cp=cp,
                            )[0]
                            if result_layout == "integrated":
                                reduced_projection = integrated_projection
                            else:
                                reduced_projection = runtime._reduce_integrated_chunk_for_layout(
                                    integrated_projection[None, ...],
                                    reduction_plan=reduction_plan,
                                    cp=cp,
                                )[0]
                            if radial_window is not None:
                                reduced_projection = radial_window.select(
                                    reduced_projection[None, ...], energy_index, cp,
                                )[0]
                            result_data[energy_index] = reduced_projection
                        del projection
                        del integrated_projection, reduced_projection
                elif host_result:
                    if int(chunk_size) == 1:
                        if pending_copy_done is not None:
                            recorder.measure("synchronization", pending_copy_done.synchronize)
                            pending_copy_done = None
                            if pending_host_projection is not None:
                                del pending_host_projection
                                pending_host_projection = None
                        pending_copy_done = runtime._enqueue_host_copy(
                            projection, result_data[energy_index], copy_stream, cp, recorder
                        )
                        pending_host_projection = projection
                    else:
                        chunk_buffer = chunk_buffers[active_chunk_buffer_index]
                        chunk_buffer[active_chunk_fill] = projection
                        active_chunk_fill += 1
                        del projection
                        if active_chunk_fill == chunk_buffer.shape[0] or energy_index == len(energies) - 1:
                            chunk_stop = active_chunk_start + active_chunk_fill
                            if pending_copy_done is not None:
                                recorder.measure("synchronization", pending_copy_done.synchronize)
                                pending_copy_done = None
                            pending_copy_done = runtime._enqueue_host_copy(
                                chunk_buffer[:active_chunk_fill], result_data[active_chunk_start:chunk_stop], copy_stream, cp, recorder
                            )
                            active_chunk_start = chunk_stop
                            active_chunk_fill = 0
                            active_chunk_buffer_index = 1 - active_chunk_buffer_index
                else:
                    result_data[energy_index] = projection
                    del projection
    finally:
        if pending_copy_done is not None:
            recorder.measure("synchronization", pending_copy_done.synchronize)
            pending_copy_done = None
        if tiled_energies is not None:
            tiled_energies.close()
        if pending_host_projection is not None:
            del pending_host_projection
        if chunk_buffers is not None:
            for chunk_buffer in chunk_buffers:
                del chunk_buffer
        if integrated_chunk_buffers is not None:
            for integrated_chunk_buffer in integrated_chunk_buffers:
                del integrated_chunk_buffer
        if reduced_chunk_buffers is not None:
            for reduced_chunk_buffer in reduced_chunk_buffers:
                del reduced_chunk_buffer
        if copy_stream is not None:
            recorder.measure("synchronization", copy_stream.synchronize)
        if window is not None:
            del window
        del runtime_materials, energy_basis
    if q_max is not None and ray_plan is None and recorder.execution is not None:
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
    if ray_plan is not None:
        ray_plan_attributes = ray_plan.metadata()
        ray_plan_attributes["support_counts"] = {
            "columns": ["valid", "outside_ray", "outside_fft", "outside_q_max"],
            "by_energy": cp.asnumpy(cp.stack(ray_counts)).tolist(),
        }
        ray_options = {"ray_metadata": ray_plan_attributes, "ray_detector": ray_plan.detector}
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
