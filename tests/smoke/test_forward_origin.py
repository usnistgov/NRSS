"""Ordinary projection omits the origin before interpolating diffuse data."""

import numpy as np
import pytest
import xarray as xr

from NRSS.backends._cupy_reduction import common_q_bounds
from tests.smoke.test_cupy_q_window import _morphology


def test_common_q_omits_forward_donor():
    axis = np.array([[0., 0.2, 0.4, 0.6], [0., 0.3, 0.4, np.nan]])
    q = np.array([0., 0.1, 0.2, 0.4, 0.55, 0.7])
    np.testing.assert_array_equal(
        common_q_bounds(axis, q, omit_forward=True),
        [[[0, 0], [1, 1], [1, 1], [2, 2], [2, 3], [-1, -1]],
         [[0, 0], [1, 1], [1, 1], [2, 2], [-1, -1], [-1, -1]]],
    )
    np.testing.assert_array_equal(
        common_q_bounds(axis[:, 1:], q, omit_forward=True),
        common_q_bounds(axis[:, 1:], q),
    )


@pytest.mark.gpu
@pytest.mark.parametrize("angles", [(0., 0., 0.), (45., 0., 45.), (0., 1., 128.)])
@pytest.mark.parametrize("layout", ["detector", "i_para_i_perp"])
def test_forward_donor_does_not_change_diffuse_result(angles, layout, monkeypatch):
    morph = _morphology((5, 19, 32), angles, result_layout=layout, q_max=0.8)
    morph._set_private_backend_timing_segments(("E", "energy"))
    runtime = morph._backend_runtime
    finish = runtime._finish_basis_projection

    try:
        clean = morph.run(stdout=False, stderr=False)
        launches = morph.backend_timings["execution"]["forward_origin"]
        count = clean.sizes["energy"]
        assert launches["identity_fills"] == (count if angles[0] == angles[2] == 0 else 0)
        assert launches["cooperative_launches"] == count - launches["identity_fills"]
        assert clean.attrs["forward_origin"] == "suppressed"
        if layout == "detector":
            assert np.isnan(clean.sel(qy=0., qx=0.)).all()
        else:
            assert np.isnan(clean.sel(q=0.)).all()
            assert np.isfinite(clean.isel(q=1)).all()

        def poison_finish(model, mode, cp, ndi, x, y, xy, angle_plan, recorder, demand=None, **kwargs):
            shape = demand.logical_shape if demand is not None else (x if x is not None else y).shape
            sy, sx = demand.source.origin if demand is not None else (0, 0)
            for plane in (x, y, xy):
                if plane is not None:
                    plane[shape[0] // 2 - sy, shape[1] // 2 - sx] = poison
            return finish(model, mode, cp, ndi, x, y, xy, angle_plan, recorder, demand, **kwargs)

        monkeypatch.setattr(runtime, "_finish_basis_projection", poison_finish)
        for poison in (0., np.nan, np.inf, 1e18):
            observed = morph.run(stdout=False, stderr=False)
            xr.testing.assert_identical(observed, clean)
    finally:
        morph.release_runtime()


def test_saved_reciprocal_panel_uses_only_declared_origin(tmp_path):
    from NRSS.reduction import integrate_detector

    axis = np.fft.fftshift(np.fft.fftfreq(20, 0.5))
    values = np.full((2, axis.size, axis.size), 4.)
    values[:, axis.size // 2, axis.size // 2] = 1e18
    panel = xr.DataArray(values, dims=("energy", "qy", "qx"),
                         coords={"energy": [280., 285.], "qy": axis, "qx": axis},
                         attrs={"z_dim": 3})
    old = integrate_detector(panel)
    assert np.isfinite(old.sel(q=0.)).all()
    panel.attrs["forward_origin"] = "suppressed"
    path = tmp_path / "panel.nc"
    panel.to_netcdf(path, engine="scipy")
    with xr.open_dataarray(path, engine="scipy") as reloaded:
        result = integrate_detector(reloaded)
    assert np.isnan(result.sel(q=0.)).all()
    np.testing.assert_allclose(result.isel(q=slice(1, 4)), 4., atol=2e-15, rtol=0)
    no_origin = panel.isel(qx=slice(axis.size // 2 + 1, None))
    baseline = no_origin.assign_attrs(forward_origin="historical")
    np.testing.assert_equal(integrate_detector(no_origin).values, integrate_detector(baseline).values)


@pytest.mark.gpu
@pytest.mark.parametrize("poison", [0., np.nan, np.inf, 1e18])
def test_ring_omits_declared_origin_in_all_response_channels(poison):
    import cupy as cp

    from NRSS.backends._cupy_powder_ring import fused_ring_harmonics, quadrature_directions

    radii = cp.array([0., 1e-7, 0.3, 0.9, 1.4])
    planes = cp.broadcast_to(cp.array([4., 8., -3.], dtype="f")[:, None, None], (3, 7, 8)).copy()
    planes[:, 3, 4] = poison
    harmonics = cp.asnumpy(fused_ring_harmonics(
        cp, planes, radii, (1., 1.), (4., 3.), quadrature_directions(720, cp), False, origin=(3, 4),
    ))
    assert np.isnan(harmonics[:3, 0]).all()
    np.testing.assert_allclose(harmonics[0, 1:], 6., rtol=1e-14)
    np.testing.assert_allclose(harmonics[1:3, 1:], 0., rtol=0., atol=1e-14)
    np.testing.assert_array_equal(harmonics[3], [0., 1., 1., 1., 1.])


def test_ray_stencil_uses_physical_origin_and_retained_weights():
    from types import SimpleNamespace

    from NRSS._beam import BeamFrame
    from NRSS._detector_geometry import DetectorGeometry, normalize_detector
    from NRSS.backends._cupy_rays import FourierRayPlan

    shape = (5, 5, 5)
    beam = BeamFrame.build((0, 0, 1))
    panel = DetectorGeometry.build(beam, shape, 2., normalize_detector(
        dict(kind="physical", pitch_mm=(0.5, 1.), center_mm=(0.5, -1., 100.), center_px=(2., 2.)),
    ))
    assert panel.forward_pixel() == (3, 1)
    offset_gap = DetectorGeometry.build(beam, shape, 2., normalize_detector(
        dict(kind="physical", pitch_mm=(0.5, 1.), center_mm=(0.25, 0., 100.), center_px=(2., 2.)),
    ))
    assert offset_gap.forward_pixel() is None
    owner = SimpleNamespace(_backend_options={"fourier_order": "physical"}, EAngleRotation=(0., 0., 0.))
    runtime = SimpleNamespace(_num_angles=lambda _: 1)
    owner.PhysSize = 2.
    plan = FourierRayPlan.build(owner, runtime, shape)
    plan.omit_forward = True
    q = np.array([[0., 0., 0.], [0.3, 0.2, -0.1], [0., 0., -0.6]]) * (2 * np.pi / 10)
    tile = plan.tile_for_rays(q, np.tile(beam.k_in, (3, 1)), np.ones(3, dtype=bool), None, np)
    np.testing.assert_array_equal(tile.reason, [4, 0, 0])
    np.testing.assert_allclose(tile.retained, [1., 0.496, 0.6], rtol=0., atol=2e-15)
    donors = list(tile.corners(shape, np, plan.interpolation))
    np.testing.assert_allclose(np.sum([weight for _, weight in donors], axis=0), [0., 1., 1.], rtol=2e-7)
    for coords, weight in donors:
        assert np.all(weight[np.all(coords == 2, axis=1)] == 0.)
    plan.interpolation = "nearest"
    np.testing.assert_array_equal(
        plan.tile_for_rays(q, np.tile(beam.k_in, (3, 1)), np.ones(3, dtype=bool), None, np).reason,
        [4, 4, 0],
    )
