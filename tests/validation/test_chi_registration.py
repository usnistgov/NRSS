"""Independent angular registration, seam, mask, and sector controls."""

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import map_coordinates

from NRSS.reduction import integrate_detector, sector_mean


def detector(values):
    axis = (np.arange(65) - 32) / 40.
    return xr.DataArray(values[None], dims=("energy", "qy", "qx"),
                        coords={"energy": [285.], "qy": axis, "qx": axis})


def test_chi_centers_and_origin_with_independent_signed_harmonics():
    axis = (np.arange(65) - 32) / 40.
    row, col = np.meshgrid(axis, axis, indexing="ij")
    panel = detector(8. + 2.1 * col + 1.6 * row)
    centered = integrate_detector(panel)
    legacy = integrate_detector(panel, chi_convention="legacy_igor")
    angle = np.deg2rad(centered.chi.values)
    r = centered.q.values[19]
    actual = centered.values[0, :, 19]
    res = lambda a: 8. + r * (2.1 * np.cos(a) + 1.6 * np.sin(a))
    np.testing.assert_allclose(actual, res(angle), atol=3e-15, rtol=1e-15)
    np.testing.assert_allclose(legacy.values[0, :, 19], res(np.deg2rad(np.arange(360))), atol=3e-15, rtol=1e-15)
    assert np.max(np.abs(actual - res(angle + np.deg2rad(0.5)))) > 0.01
    assert np.max(np.abs(actual - res(angle + np.pi))) > 2.
    assert abs(actual[0] - actual[-1]) < 0.02
    print("chi registration error for half-degree/half-turn controls",
          np.max(np.abs(actual-res(angle+np.deg2rad(0.5)))), np.max(np.abs(actual-res(angle+np.pi))))

    # Integral of a + b cos(chi) + c sin(chi) from -26.25 to 13.5 degrees.
    lo, hi = np.deg2rad([-26.25, 13.5])
    expected_mean = 8. + r * (2.1 * (np.sin(hi) - np.sin(lo)) + 1.6 * (np.cos(lo) - np.cos(hi))) / (hi-lo)
    assert float(sector_mean(centered, (-26.25, 13.5)).isel(energy=0, q=19)) == pytest.approx(expected_mean, abs=2e-5)
    across_seam = sector_mean(centered, (175., 186.))
    pieces_rejoined = sector_mean(centered, (175., 180.), (-180., -174.))
    xr.testing.assert_identical(across_seam, pieces_rejoined)


def test_off_axis_spike_and_roi_mask_keep_signed_positions():
    values = np.ones((65, 65))
    values[40, 17] = 120.
    panel = detector(values)
    output = integrate_detector(panel)
    interior = output.isel(q=slice(3, 24))
    _, chi_index, q_index = np.unravel_index(np.argmax(interior.values), interior.shape)
    spike_angle = np.rad2deg(np.arctan2(8, -15))
    assert abs(float(interior.chi[chi_index]) - spike_angle) <= 1.
    sample_chi = np.deg2rad(float(interior.chi[chi_index]))
    sample_radius = float(interior.q[q_index]) * 40.
    expected = map_coordinates(values, [[32 + sample_radius * np.sin(sample_chi)],
                                        [32 + sample_radius * np.cos(sample_chi)]], order=1)[0]
    np.testing.assert_allclose(interior.values[0, chi_index, q_index], expected, rtol=1e-14)
    mask = np.zeros_like(values, dtype=bool)
    mask[39:42, 16:19] = True
    masked = integrate_detector(panel, mask=mask)
    assert np.isnan(masked.sel(chi=interior.chi[chi_index], q=interior.q[q_index]).item())
    assert masked.sel(chi=-25.5).isel(q=12).item() == pytest.approx(1.)


@pytest.mark.gpu
def test_nonzero_incident_rotation_and_radial_crop_match_host_reduction():
    from tests.smoke.test_runtime_updates import specimen

    morph = specimen()
    morph.EAngleRotation = [31., 1., 31.]
    detector_panel = morph.run(stdout=False, stderr=False)
    full = integrate_detector(detector_panel)
    morph.release_runtime()
    morph._backend_options.update(result_layout="integrated", q_max=0.36)
    try:
        cropped = morph.run(stdout=False, stderr=False)
        expected = full.sel(q=cropped.q)
        assert cropped.attrs["chi_reference"] == "detector_qx_toward_qy"
        assert cropped.attrs["sector_polarization_offset_deg"] == 0.
        np.testing.assert_allclose(cropped, expected, rtol=1e-6, atol=1e-9, equal_nan=True)
    finally:
        morph.release_runtime()
