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
def test_fixed_sphere_direct_voxel_and_polar_geometry(fill_id):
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
    morph = Morphology(2, materials=materials, PhysSize=control.D)
    try:
        detector = morph.run(stdout=False, stderr=False, validate=True)
        measured = detector.values[0]
        q = control.axis(control.CROP)
        np.testing.assert_array_equal(detector.qx, q)
        np.testing.assert_array_equal(detector.qy, q)
        pixels, direct = control.discrete_anchors(fraction, control.CROP, fill_id)
        error = np.max(np.abs(measured[tuple(pixels.T)] - direct * control.branch_intensity_scale(fill_id)))
        error /= control.forward_scale(fill_id)
        print(f"sphere literal anchors={len(direct)} max_abs_over_I0={error:.9g}")
        assert error <= 2e-5

        reduced = integrate_detector(detector)
        q_perp = reduced.q_perp.values
        valid = q_perp <= control.K
        np.testing.assert_allclose(reduced.q.values[valid], control.q_magnitude(0, q_perp[valid]), rtol=1e-12)
        assert np.all(np.isnan(reduced.q.values[~valid]))
        # The historical first ray points along +X. Its first radial sample
        # lies between DC and the first lateral pixel.
        if reduced.attrs.get("chi_convention", "legacy_igor") == "legacy_igor":
            mid = control.CROP // 2
            step = np.hypot(mid, mid) / np.ceil(np.hypot(mid, mid))
            expected = (1 - step) * float(measured[mid, mid]) + step * float(measured[mid, mid + 1])
            np.testing.assert_allclose(reduced.values[0, 0, 1], expected, rtol=1e-12)
    finally:
        morph.release_runtime()
