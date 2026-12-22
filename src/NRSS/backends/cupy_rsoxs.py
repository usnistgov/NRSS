from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import gc
import importlib
import math
import os
import shutil
import sys
import time
import warnings
from typing import Any

import numpy as np
import xarray as xr

from .._detector_geometry import snap_pixel_coordinates
from .._beam import use_ray_geometry
from .._morphology_hdf5 import json_record
from . import _cupy_detector, _cupy_materials, _cupy_reduction
from ._cupy_detector import _DETECTOR_GRID_CONVENTION
from ._cupy_reduction import _ReducedResultPlan
from ._cupy_materials import _RuntimeMaterialView as _RuntimeMaterialView
from ._optical_coefficients import euler_coefficients
from .arrays import inspect_array
from .contracts import normalize_virtual_3d_pad_shape, normalize_virtual_pad_material
from .registry import BackendUnavailableError
from ._cupy_run import XYZ_ENERGY_TILE_KEY, run_projection
from .runtime import BackendRuntime


@lru_cache(maxsize=1)
def _measured_polar_term(cp):
    return cp.ElementwiseKernel(
        "T intensity, bool measured, float64 wy, float64 wx",
        "float64 weighted",
        """
        if (wy == 0.0 || wx == 0.0) {
            weighted = 0.0;
        } else {
            weighted = measured ? (static_cast<double>(intensity) * wy) * wx : __longlong_as_double(0x7ff8000000000000LL);
        }
        """,
        "nrss_measured_polar_term",
        options=("--fmad=false",),
    )

_CUPY_KERNEL_CACHE: dict[str, Any] = {}
_CUPY_KERNEL_BACKEND_REPORT: dict[str, str] = {}
_CUPY_PRIVATE_TIMING_SEGMENTS_KEY = "_private_backend_timing_segments"
_CUPY_SEGMENT_MEASUREMENTS = {
    "A2": "wall_clock",
    "B": "cuda_event",
    "C": "cuda_event",
    "D": "cuda_event",
    "E": "cuda_event",
    "F": "cuda_event",
    "C+D": "cuda_event",
    "B+C+D": "cuda_event",
    "energy": "cuda_event",
    "tile": "cuda_event",
    "basis_build": "cuda_event",
    "zpad_plan": "cuda_event",
    "zpad_plan_geometry": "cuda_event",
    "zpad_endpoint_merge": "cuda_event",
    "zpad_optical_prune": "cuda_event",
    "zpad_projection_geometry": "cuda_event",
    "zpad_projection_kernel": "cuda_event",
    "zpad_xy": "cuda_event",
    "zpad_xy_x": "cuda_event",
    "zpad_xy_pack": "cuda_event",
    "zpad_xy_y": "cuda_event",
    "zpad_layout": "cuda_event",
    "zpad_phase": "cuda_event",
    "zpad_axial": "cuda_event",
    "zpad_gather": "cuda_event",
    "zpad_fill": "cuda_event",
    "reduction": "cuda_event",
    "d2h": "cuda_event",
    "synchronization": "wall_clock",
}
_CUPY_TIMED_SEGMENTS = tuple(_CUPY_SEGMENT_MEASUREMENTS)
_HALF_BITS_TO_FLOAT_DEVICE_FUNCTION = r"""
__device__ inline float nrss_half_bits_to_float(const unsigned short h) {
    const unsigned int sign = ((unsigned int)h & 0x8000u) << 16;
    unsigned int exp = ((unsigned int)h >> 10) & 0x1Fu;
    unsigned int mant = (unsigned int)h & 0x03FFu;
    unsigned int bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp -= 1u;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    return __uint_as_float(bits);
}
"""
_DIRECT_PROJECTION_INTENSITY_SOURCE = r"""
            __device__ inline float nrss_direct_projection_intensity(
                const float a,
                const float b,
                const float c,
                const float d,
                const float2 p1,
                const float2 p2,
                const float2 p3
            ) {
                const float term1r = (-a * a + d) * p1.x - a * (b * p2.x + c * p3.x);
                const float term1i = (-a * a + d) * p1.y - a * (b * p2.y + c * p3.y);
                const float term2r = -(a * b) * p1.x + (-b * b + d) * p2.x - b * c * p3.x;
                const float term2i = -(a * b) * p1.y + (-b * b + d) * p2.y - b * c * p3.y;
                const float term3r = -(a * c) * p1.x - b * c * p2.x + (-c * c + d) * p3.x;
                const float term3i = -(a * c) * p1.y - b * c * p2.y + (-c * c + d) * p3.y;
                return
                    term1r * term1r + term1i * term1i
                    + term2r * term2r + term2i * term2i
                    + term3r * term3r + term3i * term3i;
            }

"""
@dataclass(frozen=True)
class _RecordedEventRange:
    segment: str
    start: Any
    stop: Any


@dataclass(frozen=True)
class _AnglePlan:
    angle_radians: float
    mx: np.float32
    my: np.float32
    family: str
    is_identity_rotation: bool


@dataclass(frozen=True)
class _AngleFamilyPlan:
    angles: tuple[_AnglePlan, ...]
    all_axis_aligned: bool
    required_nt_components: tuple[int, ...]
    needs_proj_x: bool
    needs_proj_y: bool
    needs_proj_xy: bool


class _ExecutionReport:
    def __init__(self):
        self.fft_calls = Counter()
        self.tiles = []
        self.basis_builds = 0
        self.basis_cache = None
        self.energy_projector = None
        self.q_window = None
        self.direct_reduction = []
        self.forward_origin = dict(cooperative_launches=0, identity_fills=0, polar_launches=0)

    def record_fft(self, method, array):
        self.fft_calls[method, tuple(array.shape), array.dtype.name] += 1

    def record_tile(self, route, energies, fallback_reason=None):
        self.tiles.append({"route": route, "energies": list(energies), "fallback_reason": fallback_reason})

    def record_basis(self, basis):
        self.basis_builds += 1
        self.basis_cache = {
            "fields": basis.values.shape[0],
            "union_endpoints": basis.indices.size,
            "bytes": basis.nbytes,
        }
        if basis.shape_override is not None:
            self.basis_cache.update(
                transform_shape=basis.shape_override,
                axial_evaluator=basis.virtual_method,
                residues=basis.virtual_residues,
                mask_builds=basis.virtual_energy_masks,
                endpoint_index_dtype=basis.indices.dtype.name,
            )
        if basis.xyz_xy_tile_planes is not None:
            self.basis_cache["xy_tile_planes"] = basis.xyz_xy_tile_planes
        if basis.endpoint_plan is not None:
            self.basis_cache["endpoint_plan"] = basis.endpoint_plan
        if basis.zero_fields_skipped is not None:
            self.basis_cache["zero_fields_skipped"] = basis.zero_fields_skipped
        if basis.xyz_factored_kx is not None:
            self.basis_cache["xy_factored_kx"] = basis.xyz_factored_kx
        if basis.xyz_factored_fallback is not None:
            self.basis_cache["xy_factored_fallback"] = basis.xyz_factored_fallback

    def as_dict(self):
        lengths = [len(tile["energies"]) for tile in self.tiles]
        report = {
            "routes": list(dict.fromkeys(tile["route"] for tile in self.tiles)),
            "fallback_reasons": list(dict.fromkeys(
                tile["fallback_reason"] for tile in self.tiles if tile["fallback_reason"] is not None
            )),
            "fft_count": sum(self.fft_calls.values()),
            "ffts": [
                {"method": method, "shape": list(shape), "dtype": dtype, "count": count}
                for (method, shape, dtype), count in self.fft_calls.items()
            ],
            "basis_builds": self.basis_builds,
            "basis_cache": self.basis_cache,
            "distinct_energies": len({energy for tile in self.tiles for energy in tile["energies"]}),
            "compute_tile_count": len(lengths),
            "compute_tile_size": max(lengths, default=0),
            "final_tile_length": lengths[-1] if lengths else 0,
            "tiles": self.tiles,
            **({"energy_projector": self.energy_projector} if self.energy_projector is not None else {}),
        }
        if self.q_window is not None:
            report["q_window"] = self.q_window
        if self.direct_reduction:
            report["direct_reduction"] = self.direct_reduction
        report["forward_origin"] = self.forward_origin
        return report


class _NullSegmentRecorder:
    selected_segments: tuple[str, ...] = ()
    segment_measurements: dict[str, str] = {}
    execution = None

    @staticmethod
    def range(segment):
        return nullcontext()

    def measure(self, segment: str, func):
        del segment
        return func()

    def finalize(self) -> tuple[dict[str, float], dict[str, str], str | None]:
        return {}, {}, None


class _SegmentRecorder:
    def __init__(self, cp, selected_segments: tuple[str, ...]):
        self._cp = cp
        self.selected_segments = tuple(
            segment for segment in _CUPY_TIMED_SEGMENTS if segment in selected_segments
        )
        self.segment_measurements = {
            segment: _CUPY_SEGMENT_MEASUREMENTS[segment]
            for segment in self.selected_segments
        }
        self._records: list[_RecordedEventRange] = []
        self._wall_totals: dict[str, float] = {}
        self.sample_seconds: dict[str, list[float]] = {}
        self.execution = _ExecutionReport() if "energy" in self.selected_segments else None

    def measure(self, segment: str, func):
        if segment not in self.selected_segments:
            return func()
        measurement = self.segment_measurements[segment]
        if measurement == "wall_clock":
            start = time.perf_counter()
            result = func()
            if segment == "A2":
                self._cp.cuda.get_current_stream().synchronize()
            self._wall_totals[segment] = self._wall_totals.get(segment, 0.0) + (
                time.perf_counter() - start
            )
            return result
        with self.range(segment):
            return func()

    @contextmanager
    def range(self, segment):
        if segment not in self.selected_segments:
            yield
            return
        start = self._cp.cuda.Event()
        stop = self._cp.cuda.Event()
        start.record()
        yield
        stop.record()
        self._records.append(_RecordedEventRange(segment=segment, start=start, stop=stop))

    def finalize(self) -> tuple[dict[str, float], dict[str, str], str | None]:
        if not self._records and not self._wall_totals:
            return {}, {}, None
        totals = dict(self._wall_totals)
        if self._records:
            self._cp.cuda.get_current_stream().synchronize()
            for record in self._records:
                elapsed_s = float(self._cp.cuda.get_elapsed_time(record.start, record.stop)) / 1000.0
                totals[record.segment] = totals.get(record.segment, 0.0) + elapsed_s
                if record.segment in ("energy", "tile", "basis_build"):
                    self.sample_seconds.setdefault(record.segment, []).append(elapsed_s)
        measurement_modes = set(self.segment_measurements.values())
        if len(measurement_modes) == 1:
            measurement = next(iter(measurement_modes))
        else:
            measurement = "mixed"
        return totals, dict(self.segment_measurements), measurement


def require_cupy_modules():
    errors = []
    try:
        import cupy as cp
    except Exception as exc:  # pragma: no cover - exercised only when unavailable
        errors.append(f"cupy: {exc.__class__.__name__}({exc})")
        cp = None

    try:
        from cupyx.scipy import ndimage
    except Exception as exc:  # pragma: no cover - exercised only when unavailable
        errors.append(f"cupyx.scipy.ndimage: {exc.__class__.__name__}({exc})")
        ndimage = None

    if cp is None or ndimage is None:
        raise BackendUnavailableError(
            "cupy-rsoxs backend is unavailable. "
            f"Import attempts failed: {'; '.join(errors)}"
        )

    return cp, ndimage


def _materialize_backend_array(data):
    namespace = inspect_array(data)["namespace"]
    if namespace == "numpy":
        return np.asarray(data)
    if namespace == "cupy":
        import cupy as cp

        return cp.asnumpy(data)
    raise TypeError(
        "cupy-rsoxs results require numpy or cupy storage, "
        f"received namespace {namespace!r}."
    )


@dataclass
class CupyScatteringResult:
    data: Any
    energies: tuple[float, ...]
    phys_size: float | None
    num_zyx: tuple[int, int, int]
    padding_attrs: dict[str, Any] | None = None
    detector_slices: tuple[slice, slice] | None = None
    calibrated_detector: Any | None = None

    def to_backend_array(self):
        return self.data

    def to_xarray(self) -> xr.DataArray:
        scattering_data = _materialize_backend_array(self.data)
        ny, nx = self.num_zyx[1:]
        d = self.phys_size
        if self.calibrated_detector is not None:
            detector = self.calibrated_detector
            ay, ax = detector.axes()
            if detector.kind == "physical":
                ny, nx = detector.shape
                dims = ("energy", "detector_y", "detector_x")
                coords = {"detector_y": np.arange(ny), "detector_x": np.arange(nx),
                          "v_mm": ("detector_y", ay), "u_mm": ("detector_x", ax)}
            else:
                dims = ("energy", "qy", "qx")
                coords = {"qy": ay, "qx": ax}
            spatial = {} if d is None else {"phys_size_nm": float(d), "z_dim": int(self.num_zyx[0])}
            return xr.DataArray(
                scattering_data, dims=dims, coords={**coords, "energy": list(self.energies)},
                attrs={**spatial, "detector_grid_convention": f"{detector.kind}_rays_v1", **(self.padding_attrs or {})},
            )
        qy = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ny, d=d))
        qx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nx, d=d))
        if self.detector_slices is not None:
            rows, cols = self.detector_slices
            qy, qx = qy[rows], qx[cols]
        return xr.DataArray(
            scattering_data,
            dims=["energy", "qy", "qx"],
            coords={"qy": qy, "qx": qx, "energy": list(self.energies)},
            attrs={
                "phys_size_nm": float(self.phys_size),
                "z_dim": int(self.num_zyx[0]),
                "detector_grid_convention": _DETECTOR_GRID_CONVENTION,
                **(self.padding_attrs or {}),
            },
        )

    def release(self):
        self.data = None


@dataclass
class CupyIntegratedResult:
    data: Any
    energies: tuple[float, ...]
    q: np.ndarray
    chi: np.ndarray
    attrs: dict[str, Any]
    q_perp: np.ndarray | None = None
    q_abs: np.ndarray | None = None

    def to_backend_array(self):
        return self.data

    def to_xarray(self) -> xr.DataArray:
        reduced_data = _materialize_backend_array(self.data)
        coords: dict[str, Any] = {
            "energy": list(self.energies),
            "chi": self.chi,
            "q": self.q,
        }
        if self.q_perp is not None:
            coords["q_perp"] = ("q", self.q_perp)
        if self.q_abs is not None:
            coords["q_abs"] = (("energy", "q"), self.q_abs)
        return xr.DataArray(
            reduced_data,
            dims=["energy", "chi", "q"],
            coords=coords,
            attrs=dict(self.attrs),
        )

    def release(self):
        self.data = None


@dataclass
class CupyIntegratedIntensityResult:
    data: Any
    energies: tuple[float, ...]
    q: np.ndarray
    attrs: dict[str, Any]
    q_perp: np.ndarray | None = None
    q_abs: np.ndarray | None = None

    def to_backend_array(self):
        return self.data

    def to_xarray(self) -> xr.DataArray:
        reduced_data = _materialize_backend_array(self.data)
        coords: dict[str, Any] = {
            "energy": list(self.energies),
            "q": self.q,
        }
        if self.q_perp is not None:
            coords["q_perp"] = ("q", self.q_perp)
        if self.q_abs is not None:
            coords["q_abs"] = (("energy", "q"), self.q_abs)
        return xr.DataArray(
            reduced_data,
            dims=["energy", "q"],
            coords=coords,
            attrs=dict(self.attrs),
        )

    def release(self):
        self.data = None


@dataclass
class CupyObservableDatasetResult:
    data: Any
    energies: tuple[float, ...]
    channel_names: tuple[str, ...]
    q: np.ndarray
    attrs: dict[str, Any]
    q_perp: np.ndarray | None = None
    q_abs: np.ndarray | None = None

    def to_backend_array(self):
        return self.data

    def to_xarray(self) -> xr.Dataset:
        reduced_data = _materialize_backend_array(self.data)
        coords: dict[str, Any] = {
            "energy": list(self.energies),
            "q": self.q,
        }
        if self.q_perp is not None:
            coords["q_perp"] = ("q", self.q_perp)
        if self.q_abs is not None:
            coords["q_abs"] = (("energy", "q"), self.q_abs)
        data_vars = {
            channel_name: (("energy", "q"), reduced_data[:, channel_index, :])
            for channel_index, channel_name in enumerate(self.channel_names)
        }
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs=dict(self.attrs),
        )

    def release(self):
        self.data = None


class CupyRsoxsBackendRuntime(BackendRuntime):
    name = "cupy-rsoxs"

    _one_by_four_pi = np.float32(1.0 / (4.0 * math.pi))

    def validate_bound_materials(self, morphology) -> None:
        options = morphology.backend_options
        if options.get("virtual_pad_material") is not None or "virtual_3d_pad_to" in options:
            self._virtual_padding_shape(morphology)

    def prepare(self, morphology) -> None:
        self._validate_supported_config(morphology)
        morphology._backend_runtime_state.setdefault("prepared", True)

    def run(
        self,
        morphology,
        *,
        stdout: bool = True,
        stderr: bool = True,
        return_xarray: bool = True,
        print_vec_info: bool = False,
        validate: bool = False,
    ):
        del print_vec_info

        if validate:
            self.validate_all(morphology, quiet=True)
        else:
            self._validate_supported_config(morphology)

        shape = self._shape_tuple(morphology)
        _cupy_materials.validate_material_metadata(morphology, shape)
        options = morphology.backend_options
        phase_aligned = (
            (use_ray_geometry(options) or options.get("powder", "none") != "none")
            and options["fourier_order"] == "physical" and options.get("interpolation") == "linear_amplitude"
        )
        if min(shape[1:]) < 2 and not phase_aligned:
            raise ValueError(
                "This CuPy projection requires both lateral axes to have at least two samples for the "
                "diffuse forward stencil. Broadcast an invariant grating along the unresolved lateral axis."
            )
        cp, ndimage = require_cupy_modules()
        state = morphology._backend_runtime_state
        signature = (
            cp.cuda.runtime.getDevice(), self._shape_tuple(morphology),
            float(morphology.PhysSize), self._angles_radians(morphology),
            self._virtual_padding_shape(morphology), morphology._backend_options["fourier_order"],
            morphology._backend_options["rotation_convention"],
        )
        if state.get("geometry_signature") != signature:
            self._discard_derived_geometry(morphology)
            state["geometry_signature"] = signature

        state.setdefault("prepared", True)
        try:
            return run_projection(
                self, morphology, cp, ndimage, stdout=stdout, stderr=stderr, return_xarray=return_xarray,
            )
        except Exception:
            self._discard_derived_geometry(morphology)
            raise

    @staticmethod
    def _discard_derived_geometry(morphology):
        for key in tuple(morphology._backend_runtime_state):
            if isinstance(key, tuple):
                del morphology._backend_runtime_state[key]

    @staticmethod
    def _enqueue_host_copy(source, destination, copy_stream, cp, recorder):
        compute_done = cp.cuda.Event()
        compute_done.record()
        copy_stream.wait_event(compute_done)
        with copy_stream:
            with recorder.range("d2h"):
                source.get(out=destination, blocking=False)
            copy_done = cp.cuda.Event()
            copy_done.record()
        return copy_done

    def _result_residency(self, morphology) -> str:
        return str(morphology.backend_options.get("result_residency", "host"))

    def _result_layout(self, morphology) -> str:
        return str(morphology.backend_options.get("result_layout", "detector"))

    def _result_q_grid_mode(self, morphology) -> str:
        return str(
            morphology.backend_options.get("result_q_grid_mode", "intersection")
        )

    @staticmethod
    def _uses_reduced_result_layout(result_layout: str) -> bool:
        return result_layout != "detector"

    def _total_chi_wedge_deg(self, morphology) -> float:
        return float(morphology.backend_options.get("total_chi_wedge_deg", 90.0))

    def _result_chunk_size(
        self,
        morphology,
        *,
        energy_count: int,
    ) -> int:
        configured = morphology.backend_options.get("result_chunk_size")
        if configured is None:
            configured = 1
        return max(1, min(int(configured), int(energy_count)))

    def _allocate_host_result_buffer(self, shape, dtype):
        from cupyx import empty_pinned

        return empty_pinned(shape, dtype=dtype)

    def _emit_result_streaming_summary(
        self,
        *,
        stdout: bool,
        result_residency: str,
        chunk_size: int,
        result_layout: str,
    ) -> None:
        if not stdout:
            return
        print(
            f"Result streaming: mode={result_residency}, chunk={int(chunk_size)}, layout={result_layout}.",
            file=sys.stdout,
            flush=True,
        )

    _reduced_result_plan = _cupy_reduction.reduced_result_plan

    _axis_center_from_q_axis = staticmethod(_cupy_reduction.axis_center_from_q_axis)

    _detector_q_axes = staticmethod(_cupy_detector.detector_q_axes)

    _detector_corrected_q_batch = staticmethod(_cupy_reduction.detector_corrected_q_batch)

    _shared_q_grid = staticmethod(_cupy_reduction.shared_q_grid)

    _integrate_projection_chunk = _cupy_reduction.integrate_projection_chunk

    _reduce_integrated_chunk_for_layout = _cupy_reduction.reduce_integrated_chunk_for_layout

    _weighted_nanmean_over_chi = staticmethod(_cupy_reduction.weighted_nanmean_over_chi)

    _sector_mean_weights = staticmethod(_cupy_reduction.sector_mean_weights)

    _circular_interval_weights = staticmethod(_cupy_reduction.circular_interval_weights)

    _common_q_bounds = staticmethod(_cupy_reduction.common_q_bounds)

    @staticmethod
    def _interp_chunk_to_common_q_cupy(values, *, q_axes, q_common, bounds, cp, out=None):
        kernel = _CUPY_KERNEL_CACHE.get("interp_common_q")
        if kernel is None:
            kernel = cp.ElementwiseKernel(
                "raw T values, raw float64 axes, raw float64 common, raw int32 bounds, "
                "int64 source_count, int64 target_count, int64 chi_count, float64 invalid",
                "T result",
                """
                const auto radial = i % target_count;
                const auto ray = i / target_count;
                const auto energy = ray / chi_count;
                const auto pair = 2 * (energy * target_count + radial);
                const int lower = bounds[pair], upper = bounds[pair + 1];
                if (lower < 0) {
                    result = invalid;
                } else {
                    const auto row = ray * source_count;
                    const T y0 = values[row + lower];
                    if (lower == upper) {
                        result = y0;
                    } else {
                        const auto axis = energy * source_count;
                        const double x = common[radial];
                        const double x0 = axes[axis + lower], x1 = axes[axis + upper];
                        const T y1 = values[row + upper];
                        const double slope = (double)(y1 - y0) / (x1 - x0);
                        double value = slope * (x - x0) + (double)y0;
                        // Match linear interpolation for NaN and infinite samples.
                        if (isnan(value)) {
                            value = slope * (x - x1) + (double)y1;
                            if (isnan(value) && y0 == y1) {
                                value = y0;
                            }
                        }
                        result = value;
                    }
                }
                """,
                "nrss_interp_common_q",
            )
            _CUPY_KERNEL_CACHE["interp_common_q"] = kernel
        if out is None:
            out = cp.empty((*values.shape[:2], q_common.size), dtype=values.dtype)
        kernel(
            values, q_axes, q_common, bounds,
            np.int64(values.shape[2]), np.int64(q_common.size), np.int64(values.shape[1]), np.float64(np.nan),
            out.reshape(-1),
        )
        return out

    @staticmethod
    def _warp_polar_batched_xp(
        values, *, center, radius, radial_step_pixels, xp, chi_samples_deg=None, projection_demand=None,
        omit_saved_origin=False, legacy_boundary=False,
    ):
        values = xp.asarray(values)
        n_rows, n_cols = values.shape[1:] if projection_demand is None else projection_demand.logical_shape
        n_theta = 360
        n_radius = int(np.ceil(radius))
        if n_radius <= 0:
            raise ValueError(f"Integrated result computed a non-positive polar radius {radius!r}.")

        center_row, center_col = center
        step_row, step_col = radial_step_pixels
        samples = xp.arange(n_theta, dtype=xp.float64) if chi_samples_deg is None else xp.asarray(chi_samples_deg)
        theta = xp.deg2rad(samples)
        radial = xp.arange(n_radius, dtype=xp.float64)

        row_coords = (radial * step_row)[None, :] * xp.sin(theta)[:, None] + center_row
        col_coords = (radial * step_col)[None, :] * xp.cos(theta)[:, None] + center_col

        if not legacy_boundary:
            row_coords = snap_pixel_coordinates(row_coords, xp)
            col_coords = snap_pixel_coordinates(col_coords, xp)

        row0 = xp.floor(row_coords).astype(xp.int64)
        col0 = xp.floor(col_coords).astype(xp.int64)
        row1 = row0 + 1
        col1 = col0 + 1

        row_weight = row_coords - row0
        col_weight = col_coords - col0
        measured_term = None
        if xp is not np and not legacy_boundary and not omit_saved_origin:
            measured_term = _measured_polar_term(xp)

        def sample(row_idx, col_idx, wy, wx):
            valid = (row_idx >= 0) & (row_idx < n_rows) & (col_idx >= 0) & (col_idx < n_cols)
            row_clip = xp.clip(row_idx, 0, n_rows - 1)
            col_clip = xp.clip(col_idx, 0, n_cols - 1)
            if projection_demand is not None:
                row_clip -= projection_demand.output.origin[0]
                col_clip -= projection_demand.output.origin[1]
            sampled = values[:, row_clip, col_clip]
            if measured_term is not None:
                return measured_term(sampled, valid, wy, wx)
            if legacy_boundary:
                if omit_saved_origin:
                    valid &= (row_idx != center_row) | (col_idx != center_col)
                    sampled = xp.where(valid, sampled, 0.)
                else:
                    sampled = sampled * valid[None, :, :]
            else:
                sampled = xp.where(valid, sampled, xp.nan)
                zero_weight = (wy == 0.) | (wx == 0.)
                if omit_saved_origin:
                    zero_weight |= (row_idx == center_row) & (col_idx == center_col)
                sampled = xp.where(zero_weight, 0., sampled)
            return sampled * wy[None, :, :] * wx[None, :, :]

        return (
            sample(row0, col0, 1. - row_weight, 1. - col_weight)
            + sample(row0, col1, 1. - row_weight, col_weight)
            + sample(row1, col0, row_weight, 1. - col_weight)
            + sample(row1, col1, row_weight, col_weight)
        )

    def _energy_progress_bar_enabled(
        self,
        morphology,
        energies: tuple[float, ...],
        *,
        stdout: bool,
        stderr: bool,
        stream: Any | None = None,
    ) -> bool:
        if not bool(morphology.backend_options.get("energy_progress_bar", False)):
            return False
        if len(energies) <= 1:
            return False
        if not stdout:
            return False
        if not stderr:
            return False
        stream = sys.stderr if stream is None else stream
        isatty = getattr(stream, "isatty", None)
        if isatty is None:
            return False
        try:
            return bool(isatty())
        except Exception:
            return False

    def _notebook_progress_bar_enabled(
        self,
        morphology,
        energies: tuple[float, ...],
        *,
        stdout: bool,
        stderr: bool,
        stream: Any | None = None,
    ) -> bool:
        if not bool(morphology.backend_options.get("energy_progress_bar", False)):
            return False
        if len(energies) <= 1:
            return False
        if not stdout:
            return False
        if not stderr:
            return False
        if self._energy_progress_bar_enabled(
            morphology,
            energies,
            stdout=stdout,
            stderr=stderr,
            stream=stream,
        ):
            return False
        if "ipykernel" not in sys.modules:
            return False
        try:
            ipython = importlib.import_module("IPython")
        except Exception:
            return False
        get_ipython = getattr(ipython, "get_ipython", None)
        if get_ipython is None:
            return False
        try:
            shell = get_ipython()
        except Exception:
            return False
        return shell is not None

    def _set_energy_progress_value(self, progress, energy: float) -> None:
        set_postfix_str = getattr(progress, "set_postfix_str", None)
        if set_postfix_str is None:
            return
        try:
            set_postfix_str(f"{float(energy):.1f} eV", refresh=False)
        except TypeError:
            set_postfix_str(f"{float(energy):.1f} eV")

    @contextmanager
    def _iter_completed_energies(
        self,
        morphology,
        energies: tuple[float, ...],
        *,
        stdout: bool,
        stderr: bool,
        stream: Any | None = None,
    ):
        progress = None
        stream = sys.stderr if stream is None else stream
        if self._energy_progress_bar_enabled(
            morphology,
            energies,
            stdout=stdout,
            stderr=stderr,
            stream=stream,
        ):
            tqdm = importlib.import_module("tqdm").tqdm
            progress = tqdm(
                total=len(energies),
                ascii=True,
                colour="#7DF9FF",
                desc="Energy",
                file=stream,
                unit="energy",
            )
        elif self._notebook_progress_bar_enabled(
            morphology,
            energies,
            stdout=stdout,
            stderr=stderr,
            stream=stream,
        ):
            tqdm = importlib.import_module("tqdm.auto").tqdm
            progress = tqdm(
                total=len(energies),
                desc="Energy",
                file=stream,
                unit="energy",
            )

        if progress is not None:
            def wrapped():
                for energy_index, energy in enumerate(energies):
                    self._set_energy_progress_value(progress, energy)
                    yield energy_index, energy
                    progress.update(1)

            iterator = wrapped()
        else:
            iterator = enumerate(energies)
        try:
            yield iterator
        finally:
            if progress is not None:
                progress.close()

    def _assemble_result(
        self, morphology, result_data, energies, reduction_plan=None, shape_override=None, padding_attrs=None,
        detector_window=None, ray_metadata=None, ray_detector=None,
    ):
        geometry = reduction_plan.attrs if reduction_plan is not None else (padding_attrs or {})
        shape = self._shape_tuple(morphology, shape_override)
        forward = geometry.get("forward_origin", (ray_metadata or {}).get("forward_origin"))
        calibrated = ray_detector is not None and not ray_detector.beam_aligned
        reference = "beam_u_toward_v" if calibrated else "detector_qx_toward_qy"
        offset = 0. if ray_detector is None else ray_detector.sector_offset(calibrated=calibrated)
        result_geometry = {
            "radial_semantics": geometry.get(
                "radial_semantics", "q_perp" if shape[0] == 1 and ray_detector is None else "q_abs",
            ),
            "chi_reference": geometry.get("chi_reference", reference),
            "sector_polarization_offset_deg": geometry.get("sector_polarization_offset_deg", offset),
            "q_max_nm_inv": morphology.backend_options.get("q_max"),
            "origin_policy": forward or (ray_metadata or {}).get("forward_fourier_sample", "retained"),
        }
        provenance = morphology._backend_provenance(ray_metadata=ray_metadata, result_geometry=result_geometry)
        if ray_metadata is not None:
            provenance["ray_geometry"] = json_record(ray_metadata)
        if reduction_plan is None:
            result = CupyScatteringResult(
                data=result_data,
                energies=energies,
                phys_size=None if morphology.PhysSize is None else float(morphology.PhysSize),
                num_zyx=shape,
                padding_attrs={
                    **provenance, **(padding_attrs or {}),
                    **({} if detector_window is None else detector_window.attrs),
                },
                detector_slices=None if detector_window is None else detector_window.slices,
                calibrated_detector=ray_detector,
            )
        elif reduction_plan.result_layout == "integrated":
            result = CupyIntegratedResult(
                data=result_data,
                energies=energies,
                q=reduction_plan.q,
                chi=reduction_plan.chi,
                attrs={**reduction_plan.attrs, **provenance},
                q_perp=reduction_plan.q_perp,
                q_abs=reduction_plan.q_abs,
            )
        elif reduction_plan.result_layout == "i_only":
            result = CupyIntegratedIntensityResult(
                data=result_data,
                energies=energies,
                q=reduction_plan.q,
                attrs={**reduction_plan.attrs, **provenance},
                q_perp=reduction_plan.q_perp,
                q_abs=reduction_plan.q_abs,
            )
        else:
            result = CupyObservableDatasetResult(
                data=result_data,
                energies=energies,
                channel_names=reduction_plan.channel_names,
                q=reduction_plan.q,
                attrs={**reduction_plan.attrs, **provenance},
                q_perp=reduction_plan.q_perp,
                q_abs=reduction_plan.q_abs,
            )
        return result

    def validate_all(self, morphology, *, quiet: bool = True) -> None:
        morphology.check_materials(quiet=quiet)
        self._validate_supported_config(morphology)
        if not quiet:
            print("CuPy backend validation completed successfully.")

    def release(self, morphology, *, preserve_cache: bool = False) -> None:
        self._release_morphology_owned_cupy_state(morphology)
        if not preserve_cache:
            self._clear_process_global_cupy_state()
            self._drain_cupy_memory_pools()

    def _release_morphology_owned_cupy_state(self, morphology) -> None:
        morphology._backend_result = None
        morphology.scatteringPattern = None
        if hasattr(morphology, "scattering_data"):
            morphology.scattering_data = None

        # Clear any direct CuPy arrays hanging off the morphology instance.
        for attr_name, value in tuple(morphology.__dict__.items()):
            try:
                if inspect_array(value)["namespace"] == "cupy":
                    morphology.__dict__[attr_name] = None
            except Exception:
                continue

        morphology._backend_runtime_state.clear()
        morphology.last_runtime_staging_report = []
        morphology.last_kernel_backend_report = {}
        morphology.last_kernel_preload_report = {}

    def _clear_process_global_cupy_state(self) -> None:
        _CUPY_KERNEL_CACHE.clear()
        _CUPY_KERNEL_BACKEND_REPORT.clear()

        fourier_order_cache = getattr(self, "_fourier_order_cache", None)
        if fourier_order_cache is not None:
            fourier_order_cache.clear()

    def _drain_cupy_memory_pools(self) -> None:
        try:
            import cupy as cp
        except Exception:
            return

        def _best_effort(action):
            try:
                action()
            except Exception:
                pass

        _best_effort(gc.collect)
        _best_effort(cp.clear_memo)
        if hasattr(cp, "fft") and hasattr(cp.fft, "config"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                _best_effort(cp.fft.config.clear_plan_cache)

        for _ in range(2):
            _best_effort(cp.cuda.Stream.null.synchronize)
            _best_effort(cp.cuda.runtime.deviceSynchronize)
            _best_effort(cp.get_default_memory_pool().free_all_blocks)
            _best_effort(cp.get_default_pinned_memory_pool().free_all_blocks)
            _best_effort(gc.collect)

    def _segment_recorder(self, morphology, cp):
        requested_segments = self._requested_timing_segments(morphology)
        if not requested_segments:
            return _NullSegmentRecorder()
        return _SegmentRecorder(cp=cp, selected_segments=requested_segments)

    def _requested_timing_segments(self, morphology) -> tuple[str, ...]:
        requested = morphology._backend_runtime_state.get(_CUPY_PRIVATE_TIMING_SEGMENTS_KEY, ())
        if not requested:
            return ()
        unique_segments = tuple(dict.fromkeys(str(segment) for segment in requested))
        return tuple(segment for segment in unique_segments if segment in _CUPY_TIMED_SEGMENTS)

    def _kernel_preload_stage(self, morphology) -> str:
        return str(morphology.backend_options.get("kernel_preload_stage", "off"))

    def _active_rawkernel_manifest(self, morphology) -> tuple[str, ...]:
        return ()

    def _update_kernel_reports(self, morphology, *, preload_stage: str | None = None) -> None:
        families = self._active_rawkernel_manifest(morphology)
        last_stage = (
            preload_stage
            if preload_stage is not None
            else morphology._backend_runtime_state.get("_kernel_last_preload_stage")
        )
        morphology.last_kernel_backend_report = {
            family: _CUPY_KERNEL_BACKEND_REPORT.get(
                "direct_detector_projection" if family.startswith("direct_detector_projection") else family,
                "not_loaded",
            )
            for family in families
        }
        morphology.last_kernel_preload_report = {
            "configured_stage": self._kernel_preload_stage(morphology),
            "last_preload_stage": last_stage,
            "families": list(families),
            "kernel_backends": dict(morphology.last_kernel_backend_report),
        }

    def _validate_supported_config(self, morphology) -> None:
        if morphology.MorphologyType != 0:
            raise NotImplementedError("cupy-rsoxs requires MorphologyType=0 for Euler and Q materials.")
        if morphology.CaseType != 0:
            raise NotImplementedError("cupy-rsoxs currently supports CaseType=0 only.")
        if morphology.ReferenceFrame != 1:
            raise NotImplementedError("cupy-rsoxs currently supports Lab reference frame only.")
        if morphology.RotMask not in (0, 1):
            raise NotImplementedError("cupy-rsoxs currently supports RotMask values 0 and 1 only.")
        if morphology.EwaldsInterpolation != 1:
            raise NotImplementedError("cupy-rsoxs currently supports trilinear Ewald interpolation only.")
        if morphology.PhysSize is None or not math.isfinite(morphology.PhysSize) or morphology.PhysSize <= 0:
            raise ValueError("Morphology.PhysSize must be finite and positive for cupy-rsoxs.")
        if (morphology.Energies is None or len(morphology.Energies) == 0
                or any(not math.isfinite(e) or e <= 0 for e in morphology.Energies)):
            raise ValueError("CuPy compact R2C requires at least one energy and all energies must be finite and positive.")
        if morphology.NumZYX is None:
            raise ValueError("Morphology.NumZYX must be set before running cupy-rsoxs.")
        try:
            start_angle, increment_angle, end_angle = map(float, morphology.EAngleRotation)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("EAngleRotation requires three finite values [StartAngle, IncrementAngle, EndAngle].") from None
        if not all(map(math.isfinite, (start_angle, increment_angle, end_angle))):
            raise ValueError("EAngleRotation requires three finite values [StartAngle, IncrementAngle, EndAngle].")
        if increment_angle == 0.0 and start_angle != end_angle:
            raise ValueError(
                "EAngleRotation with zero increment must use identical start/end angles."
            )
        if increment_angle and (not math.isfinite(span := (end_angle - start_angle) / increment_angle) or span < 0):
            raise ValueError("EAngleRotation increment must advance from the start angle toward the end angle.")
        options = morphology._backend_options
        if "structure_factor" in options:
            from ._cupy_structure_options import check_morphology

            check_morphology(morphology, options["structure_host"])
        if "depth_sampling" in options and (morphology.WindowingType != 0 or start_angle != 0 or end_angle != 0):
            raise ValueError("Continuous depth requires WindowingType=0 and neutral EAngleRotation=[0, 1, 0].")
        if "sample_rotation_angles" in options and self._num_angles(morphology) != 1:
            raise ValueError("A pose scan uses one lab field. Set EAngleRotation to [0, 1, 0] for the default field.")
        section = options.get("detector", {})
        if section.get("kind") == "fourier_section":
            if self._num_angles(morphology) != 1 or start_angle != 0:
                raise ValueError("A Fourier section requires neutral EAngleRotation=[0, 1, 0].")
            if section["quantity"] == "scalar_power":
                for material in morphology.materials.values():
                    if morphology._material_is_explicit_isotropic(material):
                        continue
                    optical = material.opt_constants or {}
                    if any(tuple(optical[e][:2]) != tuple(optical[e][2:])
                           for e in morphology.Energies if e in optical):
                        raise ValueError("scalar_power requires a scalar response. Use tensor_power for anisotropy.")
        self._virtual_padding_shape(morphology)

    def _shape_tuple(self, morphology, shape_override=None):
        if shape_override is not None:
            return tuple(int(v) for v in shape_override)
        return tuple(int(v) for v in morphology.NumZYX)

    def _virtual_padding_shape(self, morphology):
        options = morphology.backend_options
        target_z = options.get("virtual_z_pad_to")
        target_xyz = options.get("virtual_3d_pad_to")
        if target_xyz is not None:
            if target_z is not None or "virtual_z_method" in options:
                raise ValueError("virtual_3d_pad_to cannot be combined with virtual_z_pad_to or virtual_z_method.")
            target_xyz = normalize_virtual_3d_pad_shape(target_xyz)
        material_id = normalize_virtual_pad_material(options.get("virtual_pad_material"))
        if material_id is not None:
            if target_z is None and target_xyz is None:
                raise ValueError("virtual_pad_material requires virtual_z_pad_to or virtual_3d_pad_to.")
            if material_id not in morphology.materials:
                raise ValueError(f"virtual_pad_material {material_id} is not a registered material ID.")
            if morphology.NumZYX is not None:
                optics = morphology.materials[material_id].opt_constants or {}
                energies = morphology.Energies
                for energy in energies if energies is not None else ():
                    _cupy_materials.validate_optical_row(optics, energy, f"virtual_pad_material {material_id}")
        if (target_z is None and target_xyz is None) or morphology.NumZYX is None:
            return None
        occupied = self._shape_tuple(morphology)
        target = target_xyz if target_xyz is not None else (target_z, *occupied[1:])
        if any(m < n for n, m in zip(occupied, target)):
            if target_xyz is None:
                raise ValueError("virtual_z_pad_to must be at least the occupied morphology depth.")
            raise ValueError("virtual_3d_pad_to must contain the occupied morphology on every ZYX axis.")
        if target == occupied:
            return None
        section = (options.get("detector") or {}).get("kind") == "fourier_section"
        observation = section or "sample_rotation_angles" in options
        invariant_amplitude = observation and options.get("interpolation") == "linear_amplitude"
        if min(target[1:]) < 2 and not invariant_amplitude:
            raise ValueError("Virtual padding requires full-depth float32 compact tensor and two non-singleton XY axes.")
        if options.get("virtual_z_method") == "residues" and target[0] % occupied[0]:
            raise ValueError("The residues method requires virtual_z_pad_to to be a multiple of the occupied depth.")
        return target

    @staticmethod
    def _virtual_padding_metadata(morphology, shape_override):
        if shape_override is None:
            return None
        options = morphology.backend_options
        occupied = tuple(map(int, morphology.NumZYX))
        offsets = tuple((m - n) // 2 for n, m in zip(occupied, shape_override))
        metadata = {
            "window_xy": "hann" if morphology.WindowingType == 1 else "none",
            "window_z": "none",
        }
        xyz = "virtual_3d_pad_to" in options
        if not xyz:
            metadata.update(
                occupied_z=occupied[0], transform_z=shape_override[0], z_offset=offsets[0],
                virtual_z_method=options.get("virtual_z_method", "sum"),
            )
        material_id = options.get("virtual_pad_material")
        if xyz or material_id is not None:
            metadata.update(
                pad_mode="xyz" if xyz else "z", occupied_shape_zyx=occupied,
                transform_shape_zyx=shape_override, pad_offsets_zyx=offsets,
                pad_fill="vacuum" if material_id is None else "material",
            )
        if material_id is not None:
            metadata.update(pad_material_id=int(material_id), pad_fill_order="S=0")
        return metadata

    def _z_collapse_mode(self, morphology) -> str | None:
        return morphology.z_collapse_mode

    def _segment_c_shape_override(self, morphology):
        if self._z_collapse_mode(morphology) != "mean":
            return None
        _, y, x = self._shape_tuple(morphology)
        return (1, y, x)

    def _window_tensor(self, morphology, cp, shape_override=None, *, separable=False, lateral_only=False):
        if morphology.WindowingType == 0:
            return None
        z, y, x = self._shape_tuple(morphology, shape_override=shape_override)
        wy = cp.asarray(np.hanning(y), dtype=cp.float32)[None, :, None]
        wx = cp.asarray(np.hanning(x), dtype=cp.float32)[None, None, :]
        if lateral_only:
            zy = wy
        else:
            wz = cp.asarray(np.hanning(z), dtype=cp.float32)[:, None, None]
            zy = wz * wy
        return (zy, wx) if separable else zy * wx

    _is_runtime_zero_field_array = _cupy_materials.is_runtime_zero_field_array

    _supports_runtime_zero_field_shortcut = _cupy_materials.supports_runtime_zero_field_shortcut

    _uses_host_reusable_precompute = _cupy_materials.uses_host_reusable_precompute

    _material_is_runtime_zero_field = _cupy_materials.material_is_runtime_zero_field

    _stage_runtime_field = _cupy_materials.stage_runtime_field

    _build_precomputed_runtime_fields_gpu = _cupy_materials.build_precomputed_runtime_fields_gpu

    _runtime_material_views = _cupy_materials.runtime_material_views

    def _execution_path(self, morphology) -> str:
        return "tensor_coeff"

    def _run_energy_from_basis(
        self, morphology, basis, mode, energy_index, energy, cp, ndimage, recorder, demand=None,
        *, omit_forward=False, reduced=False,
    ):
        from ._cupy_energy_basis import project_energy_fused

        if recorder.execution is not None:
            route = mode if basis.virtual_method is None else f"virtual_{basis.virtual_mode}_{basis.virtual_method}"
            recorder.execution.record_tile(route, (energy,))
        angles = self._angle_family_plan(morphology)
        options = {} if demand is None else {"pixel_region": demand.source}
        x, y, xy = recorder.measure(
            "D", lambda: project_energy_fused(self, morphology, cp, basis, energy_index, energy, angles, recorder, **options),
        )
        return self._finish_basis_projection(
            morphology, mode, cp, ndimage, x, y, xy, angles, recorder, demand,
            omit_forward=omit_forward, reduced=reduced,
        )

    def _finish_basis_projection(
        self, morphology, mode, cp, ndimage, x, y, xy, angles, recorder, demand=None,
        *, omit_forward=False, reduced=False,
    ):
        with recorder.range("E"):
            if len(angles.angles) > 1:
                from ._cupy_compact_rotation import rotate_and_accumulate

                panel = rotate_and_accumulate(self, morphology, cp, x, y, xy, angles, demand)
            else:
                panel = self._rotate_and_accumulate_projection_coefficients(morphology, cp, ndimage, x, y, xy, angles)
            if omit_forward:
                from ._cupy_forward import repair_projection

                action = repair_projection(self, morphology, cp, x, y, xy, angles, panel, demand, reduced=reduced)
                if action is not None and recorder.execution is not None:
                    recorder.execution.forward_origin[action] += 1
        return panel

    def _iter_xyz_tile_projections(
        self, morphology, basis, projector, energies, cp, ndimage, recorder, demand=None,
        *, omit_forward=False, reduced=False,
    ):
        from ._cupy_energy_basis import projection_channels

        for start in range(0, len(energies), projector.width):
            stop = min(start + projector.width, len(energies))
            try:
                with recorder.range("tile"):
                    panels = recorder.measure("D", lambda: projector.project(start, stop, recorder))
            except cp.cuda.memory.OutOfMemoryError:
                if recorder.execution is not None:
                    recorder.execution.energy_projector["fallback"] = "tile workspace allocation failed"
                break
            if recorder.execution is not None:
                recorder.execution.record_tile("virtual_3d_sum", energies[start:stop])
            for panel in panels:
                x, y, xy = projection_channels(panel, projector.angles)
                yield self._finish_basis_projection(
                    morphology, "compact_r2c", cp, ndimage, x, y, xy, projector.angles, recorder, demand,
                    omit_forward=omit_forward, reduced=reduced,
                )
            del panels, panel, x, y, xy
        else:
            return

        for index in range(start, len(energies)):
            yield self._run_energy_from_basis(
                morphology, basis, "compact_r2c", index, energies[index], cp, ndimage, recorder, demand,
                omit_forward=omit_forward, reduced=reduced,
            )

    def _num_angles(self, morphology) -> int:
        start_angle, increment_angle, end_angle = map(float, morphology.EAngleRotation)
        return int(round((end_angle - start_angle) / increment_angle + 1.0)) if increment_angle else 1

    def _angles_radians(self, morphology):
        start_angle, increment_angle, end_angle = map(float, morphology.EAngleRotation)
        num_angles = self._num_angles(morphology)
        if num_angles == 1:
            return (math.radians(start_angle),)
        return tuple(math.radians(start_angle + increment_angle * idx) for idx in range(num_angles))

    def _angle_family_plan(self, morphology):
        angles = self._angles_radians(morphology)
        cache_key = ("angle_family_plan", tuple(round(angle, 12) for angle in angles))
        plan = morphology._backend_runtime_state.get(cache_key)
        if plan is not None:
            return plan

        all_axis_aligned = True
        required_nt_components: set[int] = set()
        needs_proj_x = False
        needs_proj_y = False
        angle_plans = []
        tol = 1e-6
        full_turn = 2.0 * math.pi

        for angle in angles:
            mx = np.float32(math.cos(angle))
            my = np.float32(math.sin(angle))
            mx_f = float(mx)
            my_f = float(my)

            if abs(my_f) <= tol and abs(abs(mx_f) - 1.0) <= tol:
                family = "x"
                needs_proj_x = True
                required_nt_components.update((0, 1, 2))
            elif abs(mx_f) <= tol and abs(abs(my_f) - 1.0) <= tol:
                family = "y"
                needs_proj_y = True
                required_nt_components.update((1, 3, 4))
            else:
                family = "general"
                all_axis_aligned = False
                needs_proj_x = True
                needs_proj_y = True
                required_nt_components = {0, 1, 2, 3, 4}

            reduced = math.remainder(angle, full_turn)
            angle_plans.append(
                _AnglePlan(
                    angle_radians=angle,
                    mx=mx,
                    my=my,
                    family=family,
                    is_identity_rotation=abs(reduced) <= tol,
                )
            )

        plan = _AngleFamilyPlan(
            angles=tuple(angle_plans),
            all_axis_aligned=all_axis_aligned,
            required_nt_components=tuple(sorted(required_nt_components or {0, 1, 2, 3, 4})),
            needs_proj_x=needs_proj_x,
            needs_proj_y=needs_proj_y,
            needs_proj_xy=not all_axis_aligned,
        )
        morphology._backend_runtime_state[cache_key] = plan
        return plan

    def _rotation_key(self, morphology, cp, shape):
        device = None if cp is np else cp.cuda.runtime.getDevice()
        return (tuple(shape), float(morphology.PhysSize), self._angles_radians(morphology),
                morphology.backend_options["rotation_convention"], device)

    def _rotation_affines(self, morphology, cp, shape):
        height, width = shape
        key = self._rotation_key(morphology, cp, shape)
        cache_key = ("rotation_affines_yx", key)
        transforms = morphology._backend_runtime_state.get(cache_key)
        if transforms is None:
            _, pitch, angles, convention, _ = key
            transforms = tuple(
                self._affine_inverse_yx_from_forward_xy(self._rotation_forward_matrix_xy(
                    width=width, height=height, angle_radians=angle, pitch=pitch, convention=convention,
                ))
                for angle in angles
            )
            morphology._backend_runtime_state[cache_key] = transforms
        return transforms

    def _rotation_transforms(self, morphology, cp, projection_shape=None):
        shape = projection_shape or tuple(morphology.NumZYX[1:])
        cache_key = ("angle_rotation_transforms", self._rotation_key(morphology, cp, shape))
        transforms = morphology._backend_runtime_state.get(cache_key)
        if transforms is not None:
            return transforms

        affines = self._rotation_affines(morphology, cp, shape)
        transforms = tuple((cp.asarray(matrix), cp.asarray(offset)) for matrix, offset in affines)
        morphology._backend_runtime_state[cache_key] = transforms
        return transforms

    def _rotation_forward_matrix_xy(self, *, width, height, angle_radians, pitch, convention):
        co, si = math.cos(angle_radians), math.sin(angle_radians)
        if convention == "legacy_pixel":
            return np.array(
                [[co, si, (1.0 - co) * width / 2.0 - si * height / 2.0],
                 [-si, co, si * width / 2.0 + (1.0 - co) * height / 2.0]],
                dtype=np.float64,
            )
        cx, cy = width // 2, height // 2
        dqx, dqy = 2.0 * math.pi / (width * pitch), 2.0 * math.pi / (height * pitch)
        u, v = si * (dqy / dqx), si * (dqx / dqy)
        return np.array([[co, u, (1.0 - co) * cx - u * cy],
                         [-v, co, v * cx + (1.0 - co) * cy]], dtype=np.float64)

    def _affine_inverse_yx_from_forward_xy(self, forward_xy):
        linear_xy = forward_xy[:, :2]
        offset_xy = forward_xy[:, 2]
        inverse_xy = np.linalg.inv(linear_xy)
        swap_xy_yx = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        matrix_yx = swap_xy_yx @ inverse_xy @ swap_xy_yx
        offset_yx = -(swap_xy_yx @ inverse_xy @ offset_xy)
        return matrix_yx, offset_yx

    def _apply_affine_transform(self, projection, ndimage, matrix_yx, offset_yx, *, cval):
        return ndimage.affine_transform(
            projection,
            matrix_yx,
            offset=offset_yx,
            output_shape=projection.shape,
            order=1,
            mode="constant",
            cval=cval,
            prefilter=False,
        )

    def _finalize_rotation_average(self, cp, projection_average, valid_counts, num_angles):
        if valid_counts is None:
            cp.divide(projection_average, np.float32(num_angles), out=projection_average)
            return projection_average
        nonzero = valid_counts != 0
        denom = cp.maximum(valid_counts, 1)
        cp.divide(projection_average, denom, out=projection_average, casting="unsafe")
        cp.copyto(projection_average, np.float32(0.0), where=~nonzero)
        del nonzero, denom
        return projection_average

    def _material_optics(self, material, energy):
        d_para, b_para, d_perp, b_perp = material.opt_constants[energy]
        npar = np.complex64(complex(1.0 - float(d_para), float(b_para)))
        nper = np.complex64(complex(1.0 - float(d_perp), float(b_perp)))
        return npar, nper

    def _material_optical_scalars(self, material, energy):
        diagonal, aligned, delta = euler_coefficients(material.opt_constants[energy])
        return np.complex64(diagonal), np.complex64(aligned), np.complex64(delta)

    def _orientation_components(self, material, cp):
        sin_theta = cp.sin(material.theta, dtype=cp.float32)
        sx = cp.cos(material.psi, dtype=cp.float32) * sin_theta
        sy = cp.sin(material.psi, dtype=cp.float32) * sin_theta
        sz = cp.cos(material.theta, dtype=cp.float32)
        del sin_theta
        return sx, sy, sz

    def _has_precomputed_runtime_reusables(self, material) -> bool:
        return all(getattr(material, name, None) is not None for name in ("phi_a", "sx", "sy", "sz"))

    def _host_reusable_precompute_float32_kernel(self, cp):
        kernel = _CUPY_KERNEL_CACHE.get("host_reusable_precompute_float32")
        if kernel is not None:
            return kernel

        kernel = cp.RawKernel(
            r"""
            extern "C" __global__
            void host_reusable_precompute_float32(
                const float* vfrac,
                const float* s,
                const float* theta,
                const float* psi,
                float* phi_a,
                float* sx,
                float* sy,
                float* sz,
                const unsigned long long total
            ) {
                const unsigned long long idx =
                    (unsigned long long)blockDim.x * (unsigned long long)blockIdx.x
                    + (unsigned long long)threadIdx.x;
                if (idx >= total) {
                    return;
                }

                const float theta_i = theta[idx];
                const float psi_i = psi[idx];
                const float sin_theta = sinf(theta_i);
                phi_a[idx] = vfrac[idx] * s[idx];
                sx[idx] = cosf(psi_i) * sin_theta;
                sy[idx] = sinf(psi_i) * sin_theta;
                sz[idx] = cosf(theta_i);
            }
            """,
            "host_reusable_precompute_float32",
        )
        _CUPY_KERNEL_CACHE["host_reusable_precompute_float32"] = kernel
        return kernel

    def _rotate_and_accumulate_projection_coefficients(
        self,
        morphology,
        cp,
        ndimage,
        proj_x,
        proj_y,
        proj_xy,
        angle_family_plan,
    ):
        projection_average = None
        valid_counts = None
        use_rot_mask = bool(morphology.RotMask)
        num_angles = len(angle_family_plan.angles)
        projection_shape = (proj_x if proj_x is not None else proj_y).shape
        for angle_plan, (matrix_yx, offset_yx) in zip(
            angle_family_plan.angles,
            self._rotation_transforms(morphology, cp, projection_shape),
        ):
            if angle_plan.family == "x":
                projection = proj_x
            elif angle_plan.family == "y":
                projection = proj_y
            else:
                projection = (
                    proj_x * (angle_plan.mx * angle_plan.mx)
                    + proj_y * (angle_plan.my * angle_plan.my)
                    + proj_xy * (angle_plan.mx * angle_plan.my)
                )
            rotated = self._apply_affine_transform(
                projection,
                ndimage,
                matrix_yx,
                offset_yx,
                cval=np.nan,
            ) if not angle_plan.is_identity_rotation else projection
            if use_rot_mask:
                valid = cp.isfinite(rotated)
                valid_counts = (
                    valid.astype(cp.int32)
                    if valid_counts is None
                    else valid_counts + valid.astype(cp.int32)
                )
                rotated = cp.where(valid, rotated, np.float32(0.0))
                del valid
            projection_average = rotated if projection_average is None else projection_average + rotated
            del projection, rotated
        return self._finalize_rotation_average(cp, projection_average, valid_counts, num_angles)


    def _fourier_axis_orders(self, shape, cp, order):
        cache = getattr(self, "_fourier_order_cache", None)
        if cache is None:
            cache = {}
            self._fourier_order_cache = cache

        device = None if cp is np else cp.cuda.runtime.getDevice()
        key = (device, order, *map(int, shape))
        orders = cache.get(key)
        if orders is None:
            orders = tuple(self._fourier_axis_order(int(length), cp, order) for length in shape)
            cache.clear()
            cache[key] = orders
        return orders

    @staticmethod
    def _fourier_axis_order(n, cp, order):
        signed = cp.arange(n, dtype=cp.int32) - n // 2
        return (signed if order == "physical" else -signed) % n

    _q_axes = _cupy_detector.q_axes

    _discard_detector_projection_geometry = _cupy_detector.discard_detector_projection_geometry

    _detector_geometry = _cupy_detector.detector_geometry

    _detector_projection_parameters = staticmethod(_cupy_detector.detector_projection_parameters)

    _detector_projection_geometry = _cupy_detector.detector_projection_geometry
