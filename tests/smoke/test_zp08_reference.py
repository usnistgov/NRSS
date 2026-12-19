"""CPU regression checks for ZP08 absolute intensity and detector support."""
import json

import numpy as np

from tests.validation.dev.cupy_rsoxs_virtual_3dpad import sphere_reference as ref
from tests.validation.dev.cupy_rsoxs_virtual_3dpad.residue_pilot import full_detector


def test_zp08_unscaled_voxels_and_origin():
    n = ref.CROP
    f = ref.sphere_fraction()
    assert ref.fingerprint(f) == ref.SPHERE_SHA256
    for fill in (2, None):
        legacy = full_detector(f, n, fill, fourier_order="legacy_igor")
        physical = full_detector(f, n, fill, fourier_order="physical")
        assert np.isnan(physical[n//2, n//2])
        assert np.isfinite(legacy[n//2, n//2])
        live = np.isfinite(physical)
        np.testing.assert_allclose(physical[live], legacy[live], atol=2e-5 * ref.forward_scale(fill), rtol=0)
        for order, panel, count, support in (
            ("physical", physical, 9, 2724), ("legacy_igor", legacy, 10, 2725)
        ):
            saved = panel.copy()
            metrics, failures = ref.score_sphere(panel, f, n, fill, order, voxel=panel.copy())
            assert not failures
            np.testing.assert_array_equal(panel, saved)
            assert metrics["valid_pixels"] == support
            assert metrics["optical_reference"] == "tabulated"
            assert metrics["fp32_optical_power_scale"] == 1.
            assert metrics["anchor_count"] == len(metrics["anchors"]) == count
            assert (metrics["dc_simulated"] is None) == (order == "physical")
            assert metrics["full_voxel"]["relative_l2"] == 0.
            assert metrics["anchor_max_abs_over_I0"] <= 2e-5
            json.dumps(metrics, allow_nan=False)


def test_zp08_rejects_obsolete_medium_scale():
    f = ref.sphere_fraction()
    for order in ("physical", "legacy_igor"):
        ref_panel = full_detector(f, ref.CROP, 2, fourier_order=order)
        # Deliberately inject the archived pre-TD39 bias into the candidate only.
        wrong = ref_panel * 1.000292255604
        metrics, failures = ref.score_sphere(wrong, f, ref.CROP, 2, order, voxel=ref_panel)
        assert metrics["anchor_max_abs_over_I0"] > 1e-4
        assert metrics["full_voxel"]["relative_l2"] > 2e-4
        assert any(s.startswith("voxel anchor error") for s in failures)
        assert any(s.startswith("voxel panel relative_l2") for s in failures)


def test_zp08_requires_exact_mask():
    f = ref.sphere_fraction()
    n = ref.CROP
    mid = n // 2
    for order in ("physical", "legacy_igor"):
        panel = full_detector(f, n, 2, fourier_order=order)
        for y, x, value in [(mid, mid, 0. if order == "physical" else np.nan),
                            (mid, mid, np.inf), (mid+1, mid, np.nan), (0, 0, 0.)]:
            broken = panel.copy()
            broken[y, x] = value
            with np.testing.assert_raises(AssertionError):
                ref.compare_panel(broken, n, 2, block_rows=19, fourier_order=order)
