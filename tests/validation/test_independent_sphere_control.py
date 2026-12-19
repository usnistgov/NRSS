"""A fixed sphere checked against literal voxel sums and independent continuum geometry."""

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology
from NRSS.reduction import integrate_detector
from tests.validation.dev.cupy_rsoxs_virtual_3dpad import sphere_reference as control


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("fill_id", (2, 3), ids=("medium", "vacuum"))
@pytest.mark.parametrize("order", ("physical", "legacy_igor"))
def test_fixed_sphere_direct_voxel_and_polar_geometry(fill_id, order):
    """Reuse the fixed 70 nm sphere, optical contrast, and 2e-5 direct-anchor limit."""
    fraction = control.sphere_fraction()
    assert control.fingerprint(fraction) == control.SPHERE_SHA256
    energies = [control.ENERGY]
    optics = control.MEDIUM if fill_id == 2 else control.VACUUM
    materials = {
        1: Material(1, Vfrac=fraction, S=SFieldMode.ISOTROPIC,
                    energies=energies, opt_constants={energies[0]: control.PARTICLE}),
        2: Material(2, Vfrac=1 - fraction, S=SFieldMode.ISOTROPIC,
                    energies=energies, opt_constants={energies[0]: optics}),
    }
    morph = Morphology(2, materials=materials, PhysSize=control.D, backend_options={"fourier_order": order})
    try:
        detector = morph.run(stdout=False, stderr=False, validate=True)
        measured = detector.values[0]
        q = control.axis(control.CROP)
        np.testing.assert_array_equal(detector.qx, q)
        np.testing.assert_array_equal(detector.qy, q)
        pixels, direct = control.discrete_anchors(fraction, control.CROP, fill_id)
        # This exactly closed scalar pair uses stable optical contrast in physical order.
        # Legacy Igor order still packs each ordinary float32 coefficient separately.
        scale = 1.0 if order == "physical" else control.branch_intensity_scale(fill_id)
        mid = control.CROP // 2
        physical = order == "physical"
        supported = np.any(pixels != (mid, mid), axis=1) if physical else np.ones(len(pixels), dtype=bool)
        if physical:
            assert np.isnan(measured[mid, mid])
        error = np.max(np.abs(measured[tuple(pixels[supported].T)] - direct[supported] * scale))
        error /= control.forward_scale(fill_id)
        print(f"sphere literal anchors={supported.sum()} max_abs_over_I0={error:.9g}")
        assert error <= 2e-5

        reduced = integrate_detector(detector)
        q_perp = reduced.q_perp.values
        valid = q_perp <= control.K
        np.testing.assert_allclose(reduced.q.values[valid], control.q_magnitude(0, q_perp[valid]), rtol=1e-12)
        assert np.all(np.isnan(reduced.q.values[~valid]))
        # Derive the first radial sample near +X from the four real pixels.
        index, angle = (180, 0.5) if order == "physical" else (0, 0.)
        step = np.hypot(mid, mid) / np.ceil(np.hypot(mid, mid))
        dx, dy = step * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        pixels_near_dc = measured[mid:mid + 2, mid:mid + 2].astype(np.float64)
        weights = np.outer([1 - dy, dy], [1 - dx, dx])
        if physical:
            assert np.isnan(reduced.values[0, index, 0])
            use = np.array([[False, True], [True, True]])
            expected = np.sum(weights[use] * pixels_near_dc[use]) / weights[use].sum()
        else:
            expected = np.sum(weights * pixels_near_dc)
        np.testing.assert_allclose(reduced.values[0, index, 1], expected, rtol=1e-12)
    finally:
        morph.release_runtime()
