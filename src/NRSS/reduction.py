"""Native polar remeshing and angular reduction of detector panels."""

from __future__ import annotations

import json
import math

import numpy as np
import xarray as xr

from ._beam import BeamFrame
from ._detector_geometry import DetectorGeometry, _numbers, snap_pixel_coordinates
from .backends._cupy_direct_reduction import calibrated_coordinates, calibrated_grid, regular_coordinates
from .backends._cupy_forward import FORWARD_ORIGIN_ATTR, FORWARD_ORIGIN_SUPPRESSED, pixel_origin
from .backends._cupy_reduction import (
    circular_interval_weights,
    integrate_projection_chunk,
    plan_detector_reduction,
    remap_polar_chunk,
    sector_mean_weights,
)
from .backends.cupy_rsoxs import CupyIntegratedResult, CupyRsoxsBackendRuntime


def integrate_detector(
    scattering: xr.DataArray, *, radial="auto", q_grid="intersection", chi_convention=None, mask=None,
):
    """Remesh a detector DataArray onto energy, chi (degrees), and q (nm⁻¹).

    Supply ascending, uniformly spaced qy and qx coordinates, or a physical
    detector panel with saved NRSS ray calibration. For a single panel,
    supply a scalar energy coordinate in eV. By default, z_dim=1 uses
    detector-plane q_perp and z_dim>1 uses detector-corrected |q|. The radial
    argument can explicitly select "q_perp" or "q_abs" for reference data.
    Chi increases from detector +qx toward +qy. Use chi_convention="legacy_igor"
    for historical angular sampling. A true value in mask excludes that pixel.
    """
    if radial not in {"auto", "q_perp", "q_abs"}:
        raise ValueError("radial must be 'auto', 'q_perp', or 'q_abs'.")
    if q_grid not in {"intersection", "union"}:
        raise ValueError("q_grid must be 'intersection' or 'union'.")
    if "energy" not in scattering.coords:
        raise ValueError("Detector coordinates must include energy in eV.")
    detector = _saved_detector(scattering)
    physical = detector is not None and detector.kind == "physical"
    axes = ("detector_y", "detector_x") if physical else ("qy", "qx")
    if "energy" not in scattering.dims:
        scattering = scattering.expand_dims("energy")
    scattering = scattering.transpose("energy", *axes)
    if detector is not None and scattering.shape[1:] != detector.shape:
        raise ValueError("The saved ray calibration shape does not match the detector panel.")
    if mask is not None:
        if not isinstance(mask, xr.DataArray):
            mask = np.asarray(mask, dtype=bool)
        scattering = scattering.where(~mask)
    qy, qx = (detector.axes() if physical else
              tuple(np.asarray(scattering.coords[name], dtype=np.float64) for name in axes))
    if not physical:
        for axis in (qy, qx):
            steps = np.diff(axis)
            if not steps.size or not np.all(np.isfinite(axis)) or steps[0] <= 0 or not np.allclose(steps, steps[0]):
                raise ValueError("Detector q axes must be ascending, uniformly spaced, and contain at least two pixels.")
    energies = tuple(float(e) for e in scattering.coords["energy"].values)
    if not energies or not np.all(np.isfinite(energies)) or min(energies) <= 0:
        raise ValueError("Detector energies must be finite and positive.")
    z_dim = int(scattering.attrs.get("z_dim", 1))
    corrected = z_dim > 1 if radial == "auto" else radial == "q_abs"
    if chi_convention is None:
        chi_convention = scattering.attrs.get("chi_convention", "centered")
    if chi_convention not in {"centered", "legacy_igor"}:
        raise ValueError("chi_convention must be 'centered' or 'legacy_igor'.")
    calibrated = detector is not None and not detector.beam_aligned
    if calibrated and radial == "q_perp":
        raise ValueError("A calibrated tilted panel requires radial='q_abs' or 'auto'.")
    if calibrated:
        corrected = True
        angles, attrs = calibrated_grid(detector)
    else:
        angles = None
        attrs = {}
    attrs["fourier_order"] = scattering.attrs.get("fourier_order", "physical")
    attrs["sector_polarization_offset_deg"] = _sector_offset(scattering, detector, calibrated)
    omit_forward = scattering.attrs.get(FORWARD_ORIGIN_ATTR) == FORWARD_ORIGIN_SUPPRESSED
    origin = detector.forward_pixel() if calibrated else pixel_origin(qy, qx)
    # Use actual detector coordinates, including rectangular experimental grids.
    d = scattering.attrs.get("phys_size_nm")
    if not calibrated and d is not None and not all(
        np.isclose(np.diff(axis)[0] * axis.size * d, 2 * np.pi) for axis in (qy, qx)
    ):
        d = None
    runtime = CupyRsoxsBackendRuntime()
    plan = plan_detector_reduction(
        runtime, qy, qx, energies, np, "integrated",
        shape_zyx=(z_dim, qy.size, qx.size), phys_size_nm=d,
        q_grid_mode=q_grid, total_chi_wedge_deg=90., detector_corrected=corrected,
        chi_convention=chi_convention,
        attrs=attrs, native_angles=angles, omit_forward=omit_forward and (calibrated or origin is not None),
    )
    if calibrated:
        polar = np.stack([
            _sample_calibrated(image, *calibrated_coordinates(plan, detector, np, angles, energy),
                               origin=origin if omit_forward else None)
            for image, energy in zip(scattering.values, energies)
        ])
        values = remap_polar_chunk(runtime, polar, 0, plan, np)
    elif detector is not None:
        coords = regular_coordinates(plan, np)
        legacy_boundary = attrs["fourier_order"] == "legacy_igor"
        if not legacy_boundary:
            coords = tuple(snap_pixel_coordinates(axis, np) for axis in coords)
        supported = np.ones_like(coords[0], dtype=bool)
        if plan.omit_forward:
            supported[:, 0] = False
        polar = np.stack([
            _sample_calibrated(image, coords, supported, origin=origin if plan.omit_forward else None,
                               legacy_boundary=legacy_boundary, skip_zero=not legacy_boundary or plan.omit_forward)
            for image in scattering.values
        ])
        values = remap_polar_chunk(runtime, polar, 0, plan, np)
    else:
        values = integrate_projection_chunk(
            runtime, scattering.values, energy_start=0, reduction_plan=plan, cp=np,
        )
    return CupyIntegratedResult(
        values, energies, plan.q, plan.chi, {**scattering.attrs, **plan.attrs}, plan.q_perp, plan.q_abs,
    ).to_xarray()


def _saved_detector(scattering):
    saved = scattering.attrs.get("ray_geometry")
    if saved is None:
        if {"detector_y", "detector_x"} & set(scattering.dims):
            raise ValueError("Saved physical detector requires NRSS ray_geometry calibration in its attributes.")
        return None

    try:
        record = json.loads(saved)
        beam, panel = record["beam"], record["detector"]
        frame = BeamFrame(
            *(_numbers(beam[key], 3, key) for key in ("k_in", "u_lab", "v_lab", "electric_field_lab")),
            float(beam["field_angle_deg"]), beam["field_source"],
        )
        kind = panel["kind"]
        if kind not in {"physical", "reciprocal"}:
            raise ValueError
        detector = DetectorGeometry(
            kind, tuple(panel["shape_yx"]), _numbers(panel["pitch_xy"], 2, "pitch_xy"),
            _numbers(panel["center_px_xy"], 2, "center_px_xy"),
            _numbers(panel["center_mm_lab"], 3, "center_mm_lab") if kind == "physical" else None,
            *(_numbers(panel[key], 3, key) for key in ("u_lab", "v_lab", "normal_lab")),
            frame, panel["intensity_measure"] == "per_pixel_solid_angle", panel["pointing"],
        )
        if min(detector.step_xy) <= 0:
            raise ValueError
        return detector
    except (KeyError, TypeError, ValueError):
        raise ValueError("Saved ray_geometry is invalid. Export the detector panel with its NRSS calibration.") from None


def _sector_offset(data, detector=None, calibrated=False):
    recorded = data.attrs.get("sector_polarization_offset_deg")
    derived = None if detector is None else detector.sector_offset(calibrated=calibrated)
    if recorded is None:
        return 0. if derived is None else derived
    offset = float(recorded)
    if not math.isfinite(offset):
        raise ValueError("sector_polarization_offset_deg must be finite.")
    if derived is not None and abs(math.remainder(offset - derived, 360.)) > 1e-8:
        raise ValueError("The recorded sector_polarization_offset_deg conflicts with the saved ray_geometry.")
    return offset


def _sample_calibrated(image, coords, supported, *, origin, legacy_boundary=False, skip_zero=True):
    y, x = coords
    row, col = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    fy, fx = y - row, x - col
    value, retained = np.zeros_like(y), np.zeros_like(y)
    omitted = np.zeros_like(supported)
    for dy, wy in enumerate((1. - fy, fy)):
        for dx, wx in enumerate((1. - fx, fx)):
            iy, ix = row + dy, col + dx
            weight = wy * wx
            use = weight != 0 if skip_zero else np.ones_like(supported)
            if origin is not None:
                center = (iy == origin[0]) & (ix == origin[1])
                omitted |= use & center
                use &= ~center
            ny, nx = image.shape
            inside = (iy >= 0) & (ix >= 0) & (iy < ny) & (ix < nx)
            samples = image[iy[use].clip(0, ny - 1), ix[use].clip(0, nx - 1)].astype(np.float64)
            samples *= inside[use] if legacy_boundary else np.where(inside[use], 1., np.nan)
            value[use] += samples * wy[use] * wx[use]
            retained += np.where(use, weight, 0.)
    denominator = np.where(omitted, retained, 1.)
    return np.divide(value, denominator, out=np.full_like(value, np.nan),
                     where=supported & (denominator > 0.))


def sector_mean(integrated: xr.DataArray, *intervals: tuple[float, float]) -> xr.DataArray:
    """Average the specified angular intervals, weighted by chi bin overlap."""
    if not intervals:
        raise ValueError("Provide at least one chi interval.")
    weights = circular_interval_weights(integrated.chi.values, intervals)
    return _weighted_mean(integrated, weights)


def _weighted_mean(integrated, weights):
    return integrated.where(np.isfinite(integrated)).weighted(
        xr.DataArray(weights, dims="chi", coords={"chi": integrated.chi}),
    ).mean("chi")


def anisotropy(integrated: xr.DataArray, *, half_width_deg: float = 45., frame="polarization") -> xr.DataArray:
    """Return (I_parallel - I_perpendicular) / (I_parallel + I_perpendicular).

    The default frame uses the recorded effective electric field. Use
    frame="detector" for sectors centered on the original chi axes.
    """
    width = float(half_width_deg)
    if not 0 < width <= 90:
        raise ValueError("half_width_deg must be in (0, 90].")
    if frame not in {"polarization", "detector"}:
        raise ValueError("frame must be 'polarization' or 'detector'.")
    offset = _sector_offset(integrated) if frame == "polarization" else 0.
    weights = sector_mean_weights(integrated.chi.values, 2 * width, offset_deg=offset)
    para, perp = (_weighted_mean(integrated, w) for w in weights)
    return ((para - perp) / (para + perp)).where((para + perp) != 0)
