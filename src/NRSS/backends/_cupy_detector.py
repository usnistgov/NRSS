"""Build and cache the CuPy backend's Ewald detector geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


_DETECTOR_GRID_CONVENTION = "fft_bins_v1"


@dataclass(frozen=True)
class _DetectorGeometry:
    qx: Any
    qy: Any
    qz: Any
    x_idx: Any
    y_idx: Any
    border_valid: Any
    radius_sq: Any
    z_count: int
    y_count: int
    x_count: int
    dz: float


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
    border_valid = (x_idx != (x - 1)) & (y_idx != (y - 1))
    # Round the physical radius once so exact support boundaries agree
    # with the radius limits computed from the axial grid.
    radius_sq = (qx[None, :] ** 2 + qy[:, None] ** 2).astype(cp.float32)

    detector_geometry = _DetectorGeometry(
        qx=qx.astype(cp.float32),
        qy=qy.astype(cp.float32),
        qz=qz.astype(cp.float32),
        x_idx=x_idx,
        y_idx=y_idx,
        border_valid=border_valid,
        radius_sq=radius_sq,
        z_count=z,
        y_count=y,
        x_count=x,
        dz=dz,
    )
    morphology._backend_runtime_state[cache_key] = detector_geometry
    return detector_geometry


def detector_projection_parameters(energy, detector_geometry):
    k = 2.0 * math.pi / (1239.84197 / float(energy))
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
    radius_sq = detector_geometry.radius_sq
    border = detector_geometry.border_valid
    if pixel_region is not None:
        radius_sq = radius_sq[pixel_region.slices]
        border = border[pixel_region.slices]
    valid = (radius_sq <= radius_limit_sq) & border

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
