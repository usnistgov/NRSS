"""Check physical detector edges independently of GPU projection."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime
from NRSS.reduction import integrate_detector


@pytest.mark.parametrize(("shape", "energy", "count"), (
    ((97, 97, 97), 530., 9137), ((97, 97, 97), 285., 3521),
    ((97, 96, 98), 530., None), ((97, 96, 97), 530., None),
))
def test_compact_physical_support_includes_exact_grid_edges(shape, energy, count):
    runtime = CupyRsoxsBackendRuntime()
    morphology = SimpleNamespace(NumZYX=shape, PhysSize=1.5, _backend_runtime_state={})
    grid = runtime._detector_geometry(morphology, np)
    valid = runtime._detector_projection_geometry(morphology, energy, np, grid).valid
    z, y, x = (2*np.pi*np.fft.fftshift(np.fft.fftfreq(n, d=1.5)) for n in shape)
    k = 2*np.pi*energy / 1239.84197
    square = k*k - y[:, None]**2 - x[None, :]**2
    expected = (square >= 0) & (np.sqrt(np.maximum(square, 0.)) - k >= z[0])
    np.testing.assert_array_equal(valid, expected)
    if count is not None:
        assert valid.sum() == count


@pytest.mark.parametrize("value", (0., 1.))
def test_remeshing_distinguishes_missing_samples_from_measured_zero(value):
    axis = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(97, d=1.5))
    panel = xr.DataArray(np.full((97, 97), value), dims=("qy", "qx"),
                         coords={"qy": axis, "qx": axis, "energy": 530.})
    polar = integrate_detector(panel)
    np.testing.assert_allclose(polar.where(np.isfinite(polar)).mean("chi").values[:-1], value, atol=2e-15)
    assert np.isnan(polar.values[..., -1]).all()


@pytest.mark.parametrize(("end", "expected"), (
    (np.nextafter(3., 0.), 11.), (3., 11.), (np.nextafter(3., 4.), 11.),
    (3. - 5e-10, 11.), (3. + 5e-10, np.nan),
))
def test_exact_last_node_ignores_empty_zero_weight_donor(end, expected):
    panel = np.full((1, 3, 4), 11.)
    polar = CupyRsoxsBackendRuntime._warp_polar_batched_xp(
        panel, center=(1., 0.), radius=2, radial_step_pixels=(1., end), xp=np,
    )
    np.testing.assert_allclose(polar[0, 0, 1], expected, atol=2e-15, equal_nan=True)
