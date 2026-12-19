"""Native polar remeshing and angular reduction of detector panels."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .backends._cupy_forward import FORWARD_ORIGIN_ATTR, FORWARD_ORIGIN_SUPPRESSED, pixel_origin
from .backends._cupy_reduction import (
    circular_interval_weights,
    integrate_projection_chunk,
    plan_detector_reduction,
)
from .backends.cupy_rsoxs import CupyIntegratedResult, CupyRsoxsBackendRuntime


def integrate_detector(
    scattering: xr.DataArray, *, radial="auto", q_grid="intersection", chi_convention=None, mask=None,
):
    """Remesh a detector DataArray onto energy, chi (degrees), and q (nm⁻¹).

    Supply ascending, uniformly spaced qy and qx coordinates. For a single
    panel, supply a scalar energy coordinate in eV. By default, z_dim=1 uses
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
    if "energy" not in scattering.dims:
        scattering = scattering.expand_dims("energy")
    scattering = scattering.transpose("energy", "qy", "qx")
    if mask is not None:
        if not isinstance(mask, xr.DataArray):
            mask = np.asarray(mask, dtype=bool)
        scattering = scattering.where(~mask)
    qy, qx = (np.asarray(scattering.coords[name], dtype=np.float64) for name in ("qy", "qx"))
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
    # Use actual detector coordinates, including rectangular experimental grids.
    d = scattering.attrs.get("phys_size_nm")
    if d is not None and not all(
        np.isclose(np.diff(axis)[0] * axis.size * d, 2 * np.pi) for axis in (qy, qx)
    ):
        d = None
    runtime = CupyRsoxsBackendRuntime()
    plan = plan_detector_reduction(
        runtime, qy, qx, energies, np, "integrated",
        shape_zyx=(z_dim, qy.size, qx.size), phys_size_nm=d,
        q_grid_mode=q_grid, total_chi_wedge_deg=90., detector_corrected=corrected,
        chi_convention=chi_convention,
        omit_forward=(scattering.attrs.get(FORWARD_ORIGIN_ATTR) == FORWARD_ORIGIN_SUPPRESSED
                      and pixel_origin(qy, qx) is not None),
    )
    values = integrate_projection_chunk(
        runtime, scattering.values, energy_start=0, reduction_plan=plan, cp=np,
    )
    return CupyIntegratedResult(
        values, energies, plan.q, plan.chi, {**scattering.attrs, **plan.attrs}, plan.q_perp, plan.q_abs,
    ).to_xarray()


def sector_mean(integrated: xr.DataArray, *intervals: tuple[float, float]) -> xr.DataArray:
    """Average the specified angular intervals, weighted by chi bin overlap."""
    if not intervals:
        raise ValueError("Provide at least one chi interval.")
    weights = circular_interval_weights(integrated.chi.values, intervals)
    return integrated.where(np.isfinite(integrated)).weighted(
        xr.DataArray(weights, dims="chi", coords={"chi": integrated.chi}),
    ).mean("chi")


def anisotropy(integrated: xr.DataArray, *, half_width_deg: float = 45.) -> xr.DataArray:
    """Return (I_parallel - I_perpendicular) / (I_parallel + I_perpendicular)."""
    width = float(half_width_deg)
    if not 0 < width <= 90:
        raise ValueError("half_width_deg must be in (0, 90].")
    para = sector_mean(integrated, (-width, width), (180 - width, 180 + width))
    perp = sector_mean(integrated, (90 - width, 90 + width), (270 - width, 270 + width))
    return ((para - perp) / (para + perp)).where((para + perp) != 0)
