"""Check the public 3D powder q window against an independent unbounded call."""
import json

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology


def _run(
    cutoff, layout, mode, method, *, energies=(280., 284.7, 285.2), detector=None, dark=False,
):
    n = 33
    z, y, x = np.indices((n, n, n), dtype=np.float32)
    phase = (.42 + .22 * np.cos(.55 * x + .27 * y - .41 * z)).astype(np.float32)
    energies = list(energies)
    optical = {e: [0.] * 4 if dark else [.005, .006, .002, .001] for e in energies}
    matrix = {e: [0.] * 4 if dark else [.001, .0002, .001, .0002] for e in energies}
    materials = {
        1: Material(
            1, phase, S=np.full_like(phase, .68), theta=.42 + .014 * z, psi=.1 + .07 * x,
            energies=energies, opt_constants=optical,
        ),
        2: Material(
            2, 1 - phase, S=SFieldMode.ISOTROPIC, energies=energies,
            opt_constants=matrix,
        ),
    }
    opts = dict(powder="3d", powder_sphere_order=12, result_layout=layout,
                interpolation=method, result_q_grid_mode=mode, energy_progress_bar=False)
    if detector is not None:
        opts["detector"] = detector
    if cutoff is not None:
        opts["q_max"] = cutoff
    m = Morphology(2, materials, PhysSize=1.5, config=dict(
        Energies=energies, WindowingType=0, RotMask=0, EAngleRotation=[0., 1., 0.]),
        backend_options=opts)
    try:
        return m.run(stdout=False, stderr=False).copy(deep=True)
    finally:
        m.release_runtime()


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["intersection", "union"])
@pytest.mark.parametrize("layout,method", [
    ("i_para_i_perp", "linear_intensity"), ("i_a", "linear_amplitude"),
    ("integrated", "linear_intensity"), ("i_only", "linear_amplitude"),
])
def test_direct_shell_q_max_matches_unbounded_crop(layout, method, mode):
    pytest.importorskip("cupy")
    cutoff = .72
    full = _run(None, layout, mode, method)
    expected = full.isel(q=np.flatnonzero(np.isfinite(full.q.values) & (full.q.values <= cutoff)))
    actual = _run(cutoff, layout, mode, method)
    assert actual.attrs["powder_q_sampling"] == "direct_physical_shells"
    assert json.loads(actual.attrs["ray_geometry"])["powder_axis"] == "full_sphere"
    assert expected.q.values[-1] > .60
    last = expected.isel(q=-1)
    if hasattr(last, "data_vars"):
        last = last.to_dataarray()
    assert np.isfinite(last.values).all()
    _assert_same_crop(actual, expected)


def _assert_same_crop(actual, expected):
    for coord in ("energy", "q", "q_abs", "chi", "q_perp"):
        assert (coord in actual.coords) == (coord in expected.coords)
        if coord in actual.coords:
            np.testing.assert_array_equal(actual[coord].values, expected[coord].values)
    names = tuple(expected.data_vars) if hasattr(expected, "data_vars") else (None,)
    for name in names:
        ref = expected if name is None else expected[name]
        got = actual if name is None else actual[name]
        assert ref.dims == got.dims
        assert not np.isinf(got.values).any()
        np.testing.assert_array_equal(np.isfinite(got.values), np.isfinite(ref.values))
        np.testing.assert_allclose(got.values, ref.values, rtol=2e-6, atol=2e-12, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["linear_intensity", "linear_amplitude"])
def test_calibrated_shell_cutoff_includes_its_exact_bin(method):
    pytest.importorskip("cupy")
    angle = np.deg2rad(9.)
    u = np.array([np.cos(angle), 0., -np.sin(angle)])
    v = np.array([0., 1., 0.])
    detector = dict(
        kind="physical", u_lab=u, v_lab=v, center_mm=110 * np.cross(u, v) + .73 * u - .38 * v,
        shape_yx=(39, 47), pitch_mm=(1.7, 1.4), center_px=(22.4, 18.8),
    )
    energies = (180., 284.7, 430.)
    options = dict(layout="i_a", mode="union", method=method, detector=detector)
    full = _run(None, energies=energies, **options)
    q = full.q.values
    assert full.attrs["powder_q_sampling"] == "direct_physical_shells"
    assert json.loads(full.attrs["ray_geometry"])["detector"]["kind"] == "physical"
    available = np.isfinite(full.I.values)
    assert np.any(available[0] != available[-1])
    assert available.any(axis=1).all()
    bin_index = np.flatnonzero(available.any(axis=0) & ~available.all(axis=0))[0]
    boundary = q[bin_index]
    for cutoff, count in (
        (np.nextafter(boundary, -np.inf), bin_index),
        (boundary, bin_index + 1),
        (np.nextafter(boundary, np.inf), bin_index + 1),
    ):
        assert count > 0
        actual = _run(cutoff, energies=energies[::-1], **options)
        np.testing.assert_array_equal(actual.energy.values, energies[::-1])
        expected = full.isel(q=slice(count), energy=slice(None, None, -1))
        _assert_same_crop(actual, expected)


@pytest.mark.gpu
def test_dark_direct_shell_keeps_supported_dark_samples_distinct_from_origin():
    pytest.importorskip("cupy")
    options = dict(layout="i_a", mode="intersection", method="linear_intensity", dark=True)
    full = _run(None, **options)
    actual = _run(0., **options)
    np.testing.assert_array_equal(actual.q.values, [0.])
    assert np.isnan(actual.I.values).all()
    supported = np.isfinite(full.I.values)
    assert supported.any() and not supported[:, 0].any()
    np.testing.assert_array_equal(full.I.values[supported], 0.)
    assert np.isnan(full.A.values).all()
    assert np.isnan(actual.A.values).all()
    _assert_same_crop(actual, full.isel(q=slice(1)))
