"""Build and cache the CuPy backend's Ewald detector geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any

import numpy as np

from .._detector_geometry import HC_EV_NM


_DETECTOR_GRID_CONVENTION = "fft_bins_v1"


@dataclass(frozen=True)
class _DetectorGeometry:
    qx: Any
    qy: Any
    qz: Any
    x_idx: Any
    y_idx: Any
    qx_exact: Any
    qy_exact: Any
    z_count: int
    y_count: int
    x_count: int
    dz: float

    @cached_property
    def border_valid(self):
        return (self.x_idx != self.x_count - 1) & (self.y_idx != self.y_count - 1)

    @cached_property
    def radius_sq(self):
        return (self.qx_exact[None, :] ** 2 + self.qy_exact[:, None] ** 2).astype("float32")


@dataclass(frozen=True)
class _DetectorProjectionGeometry:
    valid: Any
    safe_z0: Any | None
    safe_z1: Any | None
    frac: Any | None


def detector_q_axes(morphology, projection_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = projection_shape
    d = float(morphology.PhysSize)
    qy = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ny, d=d))
    qx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nx, d=d))
    return qy, qx


def q_axes(runtime, morphology, cp, shape_override=None):
    detector_geometry = runtime._detector_geometry(morphology, cp, shape_override=shape_override)
    return detector_geometry.qx, detector_geometry.qy, detector_geometry.qz


def discard_detector_projection_geometry(runtime, morphology, energy, shape_override=None):
    z, y, x = runtime._shape_tuple(morphology, shape_override=shape_override)
    cache_key = (
        "detector_projection_geometry_current",
        _DETECTOR_GRID_CONVENTION,
        z,
        y,
        x,
        float(morphology.PhysSize),
        float(energy),
    )
    morphology._backend_runtime_state.pop(cache_key, None)


def detector_geometry(runtime, morphology, cp, shape_override=None):
    z, y, x = runtime._shape_tuple(morphology, shape_override=shape_override)
    phys = float(morphology.PhysSize)
    cache_key = ("detector_geometry", _DETECTOR_GRID_CONVENTION, z, y, x, phys)
    cached = morphology._backend_runtime_state.get(cache_key)
    if cached is not None:
        return cached

    def axis(count):
        step = 2.0 * math.pi / (count * phys)
        bins = cp.arange(count, dtype=cp.float64) - count // 2
        return bins * step, step

    qx, _ = axis(x)
    qy, _ = axis(y)
    qz, dz = axis(z)

    x_idx = cp.arange(x, dtype=cp.int32)[None, :]
    y_idx = cp.arange(y, dtype=cp.int32)[:, None]
    detector_geometry = _DetectorGeometry(
        qx=qx.astype(cp.float32),
        qy=qy.astype(cp.float32),
        qz=qz.astype(cp.float32),
        x_idx=x_idx,
        y_idx=y_idx,
        qx_exact=qx,
        qy_exact=qy,
        z_count=z,
        y_count=y,
        x_count=x,
        dz=dz,
    )
    morphology._backend_runtime_state[cache_key] = detector_geometry
    return detector_geometry


def detector_projection_parameters(energy, detector_geometry):
    k = 2.0 * math.pi / (HC_EV_NM / float(energy))
    mid = detector_geometry.z_count // 2
    depth = min(k, mid * detector_geometry.dz) if mid else k
    # The forward Ewald branch is limited by the first axial bin.
    return k, np.float32(depth * (2.0 * k - depth))


def detector_projection_geometry(
    runtime,
    morphology,
    energy,
    cp,
    detector_geometry,
    shape_override=None,
    pixel_region=None,
):
    z, y, x = runtime._shape_tuple(morphology, shape_override=shape_override)
    cache_key = (
        "detector_projection_geometry_current",
        _DETECTOR_GRID_CONVENTION,
        z,
        y,
        x,
        float(morphology.PhysSize),
        float(energy),
    )
    cached = morphology._backend_runtime_state.get(cache_key) if pixel_region is None else None
    if cached is not None:
        return cached

    k, radius_limit_sq = runtime._detector_projection_parameters(energy, detector_geometry)
    mid = detector_geometry.z_count // 2
    legacy = getattr(morphology, "backend_options", {}).get("fourier_order") == "legacy_igor"
    if pixel_region is None:
        radius_sq = detector_geometry.radius_sq
    else:
        sy, sx = pixel_region.slices
        # Round the physical radius once, exactly as on the full grid.
        qx, qy = detector_geometry.qx_exact[sx], detector_geometry.qy_exact[sy]
        radius_sq = (qx[None, :] ** 2 + qy[:, None] ** 2).astype(cp.float32)
    valid = radius_sq <= radius_limit_sq
    if legacy:
        border = detector_geometry.border_valid
        valid &= border if pixel_region is None else border[pixel_region.slices]

    if detector_geometry.z_count == 1:
        projection_geometry = _DetectorProjectionGeometry(
            valid=valid,
            safe_z0=None,
            safe_z1=None,
            frac=None,
        )
        if pixel_region is None:
            morphology._backend_runtime_state[cache_key] = projection_geometry
        return projection_geometry

    # The rationalized forward root retains small axial offsets near DC.
    val = np.float32(k * k) - radius_sq
    root = cp.sqrt(cp.maximum(val, np.float32(0.0)), dtype=cp.float32)
    pos_z = -radius_sq / (np.float32(k) + root)
    z_offset = pos_z / np.float32(detector_geometry.dz)
    last = detector_geometry.z_count - 1

    z_offset = cp.where(valid, cp.maximum(z_offset, np.float32(-mid)), np.float32(0.0))
    lower = cp.floor(z_offset)
    safe_z0 = lower.astype(cp.int32) + mid
    safe_z1 = cp.minimum(safe_z0 + 1, last)
    frac = z_offset - lower

    projection_geometry = _DetectorProjectionGeometry(
        valid=valid,
        safe_z0=safe_z0,
        safe_z1=safe_z1,
        frac=frac,
    )
    if pixel_region is None:
        morphology._backend_runtime_state[cache_key] = projection_geometry
    return projection_geometry
