"""Plan and evaluate CuPy chi and q reductions for detector panels."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ._cupy_detector import _DETECTOR_GRID_CONVENTION
from .._detector_geometry import HC_EV_NM


@dataclass(frozen=True)
class _ReducedResultPlan:
    result_layout: str
    result_shape: tuple[int, ...]
    center: tuple[float, float]
    radius: float
    radial_step_pixels: tuple[float, float]
    chi_samples_deg: np.ndarray | None
    chi: np.ndarray
    q: np.ndarray
    q_perp: np.ndarray | None
    q_abs: np.ndarray | None
    attrs: dict[str, Any]
    device_q_axes: Any | None = None
    device_q_common: Any | None = None
    device_q_bounds: Any | None = None
    channel_names: tuple[str, ...] = ()
    total_chi_wedge_deg: float | None = None
    device_all_chi_weights: Any | None = None
    device_sector_weights: Any | None = None
    source_q_count: int | None = None
    projection_demand: Any | None = None
    omit_forward: bool = False


def reduced_result_plan(
    runtime,
    *,
    morphology,
    projection_shape: tuple[int, int],
    energies: tuple[float, ...],
    cp,
    result_layout: str,
    shape_override=None,
    padding_attrs=None,
    omit_forward=False,
) -> _ReducedResultPlan:
    qy, qx = runtime._detector_q_axes(morphology, projection_shape)
    return plan_detector_reduction(
        runtime, qy, qx, energies, cp, result_layout,
        shape_zyx=runtime._shape_tuple(morphology, shape_override),
        phys_size_nm=float(morphology.PhysSize),
        q_grid_mode=runtime._result_q_grid_mode(morphology),
        total_chi_wedge_deg=runtime._total_chi_wedge_deg(morphology),
        attrs={"fourier_order": morphology.backend_options.get("fourier_order", "physical"), **(padding_attrs or {})},
        chi_convention=morphology.backend_options["chi_convention"],
        omit_forward=omit_forward,
    )


def plan_detector_reduction(
    runtime, qy, qx, energies, cp, result_layout, *,
    shape_zyx, phys_size_nm, q_grid_mode, total_chi_wedge_deg, attrs=None,
    detector_corrected=None, chi_convention="centered", native_angles=None, omit_forward=False,
) -> _ReducedResultPlan:
    projection_shape = (len(qy), len(qx))
    center = (
        runtime._axis_center_from_q_axis(qy),
        runtime._axis_center_from_q_axis(qx),
    )
    extent_y = projection_shape[0] - center[0]
    extent_x = projection_shape[1] - center[1]
    radius = math.hypot(extent_y, extent_x)
    q_count = int(np.ceil(radius))
    if q_count <= 0:
        raise ValueError(f"Integrated result computed a non-positive polar radius {radius!r}.")

    chi = np.linspace(-179.5, 179.5, 360, dtype=np.float64)
    if native_angles is not None:
        radial_step_q = 1.0
        dq_y = dq_x = 1.0
        q_count = native_angles.size
    elif phys_size_nm is not None:
        dq_y = 2.0 * math.pi / (qy.size * phys_size_nm)
        dq_x = 2.0 * math.pi / (qx.size * phys_size_nm)
    else:
        dq_y = float((qy[-1] - qy[0]) / (qy.size - 1))
        dq_x = float((qx[-1] - qx[0]) / (qx.size - 1))
    if native_angles is None:
        radial_step_q = math.hypot(extent_y * dq_y, extent_x * dq_x) / q_count
    q_perp = np.arange(q_count, dtype=np.float64) * radial_step_q
    # A circle in q has different pixel radii when the detector is rectangular.
    radial_step_pixels = (radial_step_q / dq_y, radial_step_q / dq_x)
    z_dim = shape_zyx[0]
    if detector_corrected is None:
        detector_corrected = z_dim != 1
    nrss_semantic_mode = "3d_detector_aware" if detector_corrected else "2d_reciprocal_plane"
    attrs: dict[str, Any] = {
        "radial_semantics": "q_abs_detector_corrected" if detector_corrected else "q_perp",
        "source_integrator": "cupy-rsoxs",
        "detector_grid_convention": _DETECTOR_GRID_CONVENTION,
        "radial_grid_convention": "sampled_q_v1",
        "chi_convention": chi_convention,
        "chi_reference": "detector_qx_toward_qy",
        "sector_polarization_offset_deg": 0.,
        "nrss_semantic_mode": nrss_semantic_mode,
        **({"phys_size_nm": phys_size_nm} if phys_size_nm is not None else {}),
        "z_dim": z_dim,
        "shape_zyx": shape_zyx,
        "result_layout": result_layout,
        **(attrs or {}),
    }
    if energies:
        attrs["energy_ev"] = float(energies[0])

    q = q_perp
    q_perp_coord = None
    q_abs = None
    device_q_axes = None
    device_q_common = None
    device_q_bounds = None

    if detector_corrected:
        if native_angles is None:
            q_axes = runtime._detector_corrected_q_batch(q_perp, np.asarray(energies, dtype=np.float64))
        else:
            k = 2 * np.pi * np.asarray(energies) / HC_EV_NM
            q_axes = 2 * k[:, None] * np.sin(native_angles / 2)
        if len(energies) == 1:
            q = np.asarray(q_axes[0], dtype=np.float64)
            if native_angles is None and not np.allclose(q, q_perp, atol=0.0, rtol=0.0):
                q_perp_coord = q_perp if native_angles is None else None
        else:
            q_common = runtime._shared_q_grid(q_axes, mode=q_grid_mode)
            q_abs = np.asarray(q_axes, dtype=np.float64)
            attrs.pop("energy_ev", None)
            if q_common is not None:
                q = q_common
                if q_grid_mode == "union":
                    attrs["radial_coordinate_mode"] = (
                        "shared_q_grid_union_interpolated"
                    )
                    attrs["result_q_grid_mode"] = "union"
                    attrs["q_axis_note"] = (
                        "The q dimension is a shared detector-corrected q grid spanning the union "
                        "of all slices. Values outside each slice's physical q support are NaN; "
                        "exact per-slice q values before interpolation remain in q_abs."
                    )
                else:
                    attrs["radial_coordinate_mode"] = "shared_q_grid_interpolated"
                    attrs["q_axis_note"] = (
                        "The q dimension is a shared detector-corrected q grid spanning the overlap "
                        "of all slices. Exact per-slice q values before interpolation remain in q_abs."
                    )
                device_q_axes = cp.asarray(q_abs)
                device_q_common = cp.asarray(q_common)
                if omit_forward:
                    q_bounds = common_q_bounds(q_abs, q_common, omit_forward=True)
                else:
                    q_bounds = runtime._common_q_bounds(q_abs, q_common)
                device_q_bounds = cp.asarray(q_bounds)
            else:
                q = np.arange(q_perp.size, dtype=np.int64)
                q_perp_coord = q_perp
                attrs["radial_coordinate_mode"] = "per_slice_q_abs"
                attrs["q_axis_note"] = (
                    "The q dimension indexes radial bins. Exact detector-corrected q values are "
                    "stored in the q_abs coordinate."
                )

    offset = attrs["sector_polarization_offset_deg"]
    device_all_chi_weights = None
    device_sector_weights = None
    channel_names: tuple[str, ...] = ()
    if result_layout == "integrated":
        result_shape = (len(energies), chi.size, q.size)
    elif result_layout == "i_only":
        result_shape = (len(energies), q.size)
        attrs["chi_reduction"] = "full_circle_weighted_mean"
        device_all_chi_weights = cp.asarray(np.ones(chi.size, dtype=np.float64))
    elif result_layout == "i_para_i_perp":
        channel_names = ("I_para", "I_perp")
        attrs["chi_reduction"] = "sector_edge_overlap_weighted_mean"
        attrs["total_chi_wedge_deg"] = total_chi_wedge_deg
        result_shape = (len(energies), len(channel_names), q.size)
        device_sector_weights = cp.asarray(
            sector_mean_weights(chi, total_chi_wedge_deg, offset_deg=offset),
            dtype=cp.float64,
        )
    elif result_layout == "i_a":
        channel_names = ("I", "A")
        attrs["chi_reduction"] = "mixed_full_circle_and_sector_edge_overlap"
        attrs["total_chi_wedge_deg"] = total_chi_wedge_deg
        result_shape = (len(energies), len(channel_names), q.size)
        device_all_chi_weights = cp.asarray(np.ones(chi.size, dtype=np.float64))
        device_sector_weights = cp.asarray(
            sector_mean_weights(chi, total_chi_wedge_deg, offset_deg=offset),
            dtype=cp.float64,
        )
    else:
        raise ValueError(f"Unsupported reduced result layout {result_layout!r}.")

    return _ReducedResultPlan(
        result_layout=result_layout,
        result_shape=result_shape,
        center=center,
        radius=radius,
        radial_step_pixels=radial_step_pixels,
        chi_samples_deg=chi if chi_convention == "centered" else None,
        chi=chi,
        q=np.asarray(q),
        q_perp=None if q_perp_coord is None else np.asarray(q_perp_coord),
        q_abs=None if q_abs is None else np.asarray(q_abs),
        attrs=attrs,
        device_q_axes=device_q_axes,
        device_q_common=device_q_common,
        device_q_bounds=device_q_bounds,
        channel_names=channel_names,
        total_chi_wedge_deg=total_chi_wedge_deg if device_sector_weights is not None else None,
        device_all_chi_weights=device_all_chi_weights,
        device_sector_weights=device_sector_weights,
        omit_forward=omit_forward,
    )


def axis_center_from_q_axis(axis: np.ndarray) -> float:
    return float(np.interp(0.0, np.asarray(axis, dtype=np.float64), np.arange(len(axis), dtype=np.float64)))


def detector_corrected_q_batch(q_perp_axis: np.ndarray, energies: np.ndarray) -> np.ndarray:
    q_perp_axis = np.asarray(q_perp_axis, dtype=np.float64)[None, :]
    energy_ev = np.asarray(energies, dtype=np.float64).reshape(-1, 1)
    wavelength_nm = HC_EV_NM / energy_ev
    k = 2.0 * np.pi / wavelength_nm
    val = k * k - q_perp_axis * q_perp_axis
    valid = val >= 0.0
    qz = -k + np.sqrt(val, where=valid, out=np.full_like(val, np.nan, dtype=np.float64))
    q = np.full_like(val, np.nan, dtype=np.float64)
    q_perp_broadcast = np.broadcast_to(q_perp_axis, val.shape)
    q[valid] = np.sqrt(q_perp_broadcast[valid] * q_perp_broadcast[valid] + qz[valid] * qz[valid])
    return q


def shared_q_grid(
    q_axes: np.ndarray,
    *,
    mode: str = "intersection",
) -> np.ndarray | None:
    lower_bounds = []
    upper_bounds = []
    n_points = None
    for axis in np.asarray(q_axes, dtype=np.float64):
        finite = axis[np.isfinite(axis)]
        if finite.size < 2:
            return None
        lower_bounds.append(float(np.min(finite)))
        upper_bounds.append(float(np.max(finite)))
        n_points = axis.size if n_points is None else min(n_points, axis.size)

    if mode == "intersection":
        q_min = max(lower_bounds)
        q_max = min(upper_bounds)
    elif mode == "union":
        q_min = min(lower_bounds)
        q_max = max(upper_bounds)
    else:
        raise ValueError(f"Unsupported shared q-grid mode {mode!r}.")
    if (
        not np.isfinite(q_min)
        or not np.isfinite(q_max)
        or q_max <= q_min
        or n_points is None
        or n_points < 2
    ):
        return None
    return np.linspace(q_min, q_max, int(n_points), dtype=np.float64)


def integrate_projection_chunk(
    runtime,
    projections,
    *,
    energy_start: int,
    reduction_plan: _ReducedResultPlan,
    cp,
    out=None,
):
    source_count = reduction_plan.source_q_count
    if source_count != 0:
        reduced = runtime._warp_polar_batched_xp(
            projections,
            center=reduction_plan.center,
            radius=reduction_plan.radius if source_count is None else source_count,
            radial_step_pixels=reduction_plan.radial_step_pixels,
            xp=cp,
            chi_samples_deg=reduction_plan.chi_samples_deg,
            projection_demand=reduction_plan.projection_demand,
            legacy_boundary=reduction_plan.attrs.get("fourier_order") == "legacy_igor",
            **({"omit_saved_origin": True} if cp is np and reduction_plan.omit_forward else {}),
        )
        if reduction_plan.omit_forward:
            from ._cupy_forward import repair_polar, repair_saved_polar

            geometry = (reduction_plan.center, reduction_plan.radial_step_pixels, reduction_plan.chi_samples_deg)
            if cp is np:
                repair_saved_polar(projections, reduced, *geometry)
            else:
                repair_polar(cp, reduced, *geometry)
    else:
        reduced = cp.empty((projections.shape[0], reduction_plan.chi.size, 0), dtype=cp.float64)
    return remap_polar_chunk(runtime, reduced, energy_start, reduction_plan, cp, out=out)


def remap_polar_chunk(runtime, reduced, energy_start, reduction_plan, cp, *, out=None):
    source_count = reduction_plan.source_q_count
    if source_count is not None and source_count < reduction_plan.q.size:
        # Restore the original stride for common-q interpolation and chi means.
        full = cp.empty((reduced.shape[0], reduction_plan.chi.size, reduction_plan.q.size), dtype=cp.float64)
        if source_count:
            full[..., :source_count] = reduced
        full[..., source_count:] = np.nan
        reduced = full
    if reduction_plan.device_q_bounds is not None:
        energies = slice(energy_start, energy_start + reduced.shape[0])
        if cp is np:
            result = out if out is not None else np.empty_like(reduced)
            q_common = reduction_plan.device_q_common
            for image, axis, bounds, target in zip(
                reduced, reduction_plan.device_q_axes[energies], reduction_plan.device_q_bounds[energies], result,
            ):
                finite = np.isfinite(axis)
                for row, output in zip(image, target):
                    output[:] = np.interp(q_common, axis[finite], row[finite], left=np.nan, right=np.nan)
                if reduction_plan.omit_forward:
                    # The plan selects the same single donor on CPU and GPU.
                    single = (bounds[:, 0] >= 0) & (bounds[:, 0] == bounds[:, 1])
                    target[:, single] = image[:, bounds[single, 0]]
            return result
        return runtime._interp_chunk_to_common_q_cupy(
            reduced,
            q_axes=reduction_plan.device_q_axes[energies],
            q_common=reduction_plan.device_q_common,
            bounds=reduction_plan.device_q_bounds[energies],
            cp=cp,
            out=out,
        )
    if out is not None:
        out[...] = reduced
        return out
    return reduced


def reduce_integrated_chunk_for_layout(
    runtime,
    reduced,
    *,
    reduction_plan: _ReducedResultPlan,
    cp,
    out=None,
):
    result_layout = reduction_plan.result_layout
    if result_layout == "integrated":
        if out is not None:
            out[...] = reduced
            return out
        return reduced

    if result_layout == "i_only":
        final = runtime._weighted_nanmean_over_chi(
            reduced,
            weights=reduction_plan.device_all_chi_weights,
            cp=cp,
        )
    elif result_layout == "i_para_i_perp":
        final = runtime._weighted_nanmean_over_chi(
            reduced,
            weights=reduction_plan.device_sector_weights,
            cp=cp,
        )
    elif result_layout == "i_a":
        i_mean = runtime._weighted_nanmean_over_chi(
            reduced,
            weights=reduction_plan.device_all_chi_weights,
            cp=cp,
        )
        sectors = runtime._weighted_nanmean_over_chi(
            reduced,
            weights=reduction_plan.device_sector_weights,
            cp=cp,
        )
        i_para = sectors[:, 0, :]
        i_perp = sectors[:, 1, :]
        denom = i_para + i_perp
        anisotropy = cp.full_like(i_para, cp.nan)
        valid = cp.isfinite(i_para) & cp.isfinite(i_perp) & cp.isfinite(denom) & (denom != 0)
        anisotropy[valid] = (i_para[valid] - i_perp[valid]) / denom[valid]
        final = cp.stack((i_mean, anisotropy), axis=1)
    else:
        raise ValueError(f"Unsupported reduced result layout {result_layout!r}.")

    if out is not None:
        out[...] = final
        return out
    return final


def weighted_nanmean_over_chi(values, *, weights, cp):
    values = cp.asarray(values)
    weights = cp.asarray(weights, dtype=values.dtype)
    finite = cp.isfinite(values)
    safe_values = cp.where(finite, values, 0)
    finite_weights = finite.astype(values.dtype)

    if weights.ndim == 1:
        numerator = cp.tensordot(safe_values, weights, axes=([1], [0]))
        denominator = cp.tensordot(finite_weights, weights, axes=([1], [0]))
    elif weights.ndim == 2:
        numerator = cp.moveaxis(cp.tensordot(safe_values, weights, axes=([1], [1])), -1, 1)
        denominator = cp.moveaxis(cp.tensordot(finite_weights, weights, axes=([1], [1])), -1, 1)
    else:
        raise ValueError(f"Weighted chi mean expects 1D or 2D weights, received {weights.ndim}D.")

    averaged = cp.full_like(numerator, cp.nan)
    valid = denominator > 0
    averaged[valid] = numerator[valid] / denominator[valid]
    return averaged


def sector_mean_weights(chi: np.ndarray, total_chi_wedge_deg: float, *, offset_deg=0.) -> np.ndarray:
    offset = math.remainder(float(offset_deg), 360.)
    if offset:
        chi = chi - offset
    half_width = float(total_chi_wedge_deg) / 2.0
    parallel_intervals = (
        (-half_width, half_width),
        (180.0 - half_width, 180.0 + half_width),
    )
    perpendicular_intervals = (
        (90.0 - half_width, 90.0 + half_width),
        (270.0 - half_width, 270.0 + half_width),
    )
    return np.stack(
        (
            circular_interval_weights(chi, parallel_intervals),
            circular_interval_weights(chi, perpendicular_intervals),
        ),
        axis=0,
    )


def circular_interval_weights(
    chi: np.ndarray,
    intervals: tuple[tuple[float, float], ...],
) -> np.ndarray:
    centers = np.asarray(chi, dtype=np.float64)
    if centers.ndim != 1 or centers.size < 1:
        raise ValueError("Chi coordinates must be a non-empty 1D array.")
    if centers.size == 1:
        step = 360.0
    else:
        step = float(np.diff(centers).mean())
    base_start = float(centers[0] - step / 2.0)
    base_end = float(centers[-1] + step / 2.0)
    edges = np.linspace(base_start, base_end, centers.size + 1, dtype=np.float64)
    weights = np.zeros(centers.size, dtype=np.float64)

    for start, stop in intervals:
        start = float(start)
        stop = float(stop)
        if stop < start:
            start, stop = stop, start
        for shift in (-360.0, 0.0, 360.0):
            shifted_start = start + shift
            shifted_stop = stop + shift
            overlap_start = np.maximum(edges[:-1], shifted_start)
            overlap_stop = np.minimum(edges[1:], shifted_stop)
            weights += np.clip(overlap_stop - overlap_start, 0.0, None)

    return weights / step


def common_q_bounds(q_axes, q_common, *, omit_forward=False):
    """Plan radial sample pairs once per energy for all azimuthal rows."""
    bounds = np.full((len(q_axes), q_common.size, 2), -1, dtype=np.int32)
    for index, axis in enumerate(q_axes):
        bins = np.flatnonzero(np.isfinite(axis))
        bins = bins[np.r_[True, np.diff(axis[bins]) > 0]] if bins.size else bins
        if bins.size < 2:
            continue
        samples = axis[bins]
        supported = (q_common >= samples[0]) & (q_common <= samples[-1])
        targets = q_common[supported]
        lower = np.searchsorted(samples, targets, side="right") - 1
        # Exact hits use the sample itself, even when the next bin is masked.
        upper = np.minimum(lower + (targets != samples[lower]), bins.size - 1)
        if omit_forward:
            # Exact zero stays unsupported. A positive target in the first
            # interval has only the upper donor when the lower donor is DC.
            forward_bracket = (samples[lower] == 0) & (targets > 0)
            adjacent = bins[upper] == bins[lower] + 1
            lower = np.where(forward_bracket & adjacent, upper, lower)
            unsupported = forward_bracket & ~adjacent
            if np.any(unsupported):
                positions = np.flatnonzero(supported)[unsupported]
                supported[positions] = False
                lower, upper = lower[~unsupported], upper[~unsupported]
        bounds[index, supported, 0] = bins[lower]
        bounds[index, supported, 1] = bins[upper]
    return bounds



def sample_radial_profile(targets, axis, values, xp, *, omit_forward=False):
    """Render native shell or ring values on a detector's radial coordinates."""
    result = xp.interp(targets, axis, values, right=xp.nan)
    if omit_forward and axis.size > 1:
        first_interval = (axis[0] == 0.) & (targets > 0.) & (targets < axis[1])
        result = xp.where(first_interval, values[1], result)
    return result
