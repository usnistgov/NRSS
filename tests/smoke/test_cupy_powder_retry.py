"""Check that an interrupted Gram assembly restarts from clean accumulators."""

import json

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.backends._cupy_powder_shell import ShellPowderPlan
from NRSS.morphology import Material, Morphology


@pytest.mark.gpu
@pytest.mark.parametrize(("sphere_order", "shape"), [
    (48, (13, 17, 19)), (49, (13, 17, 19)), (48, (14, 18, 20)),
])
@pytest.mark.parametrize("interpolation", ("linear_intensity", "linear_amplitude"))
def test_shell_retry_returns_complete_first_result(interpolation, sphere_order, shape, monkeypatch):
    cp = pytest.importorskip("cupy")
    z, y, x = np.indices(shape, dtype=np.float32)
    phase = np.where((x - 7 - z / 8)**2 + (y - 8)**2 + (z - 5)**2 < 25,
                     .75, 0.).astype(np.float32)
    energies = [280., 285., 290.]
    materials = {
        1: Material(
            1, phase, S=np.full(shape, .65, dtype=np.float32),
            theta=.3 + .025 * z, psi=.1 + .045 * x,
            energies=energies, opt_constants={e: [.006, .003, .002, .001] for e in energies},
        ),
        2: Material(
            2, 1 - phase, S=SFieldMode.ISOTROPIC,
            energies=energies, opt_constants={e: [0.] * 4 for e in energies},
        ),
    }
    small = (4, 4096)
    expanded = (8, 4608)

    def run():
        morphology = Morphology(
            2, materials, PhysSize=2.5, config={"Energies": energies},
            backend_options={"powder": "3d", "powder_sphere_order": sphere_order,
                             "result_layout": "i_a", "q_max": .8,
                             "interpolation": interpolation},
        )
        try:
            result = morphology.run(stdout=False, stderr=False)
            geometry = json.loads(result.attrs["ray_geometry"])
            assert geometry["powder_3d_method_counts"] == {"reused_grams": 3}
            return result
        finally:
            morphology.release_runtime()

    with monkeypatch.context() as patch:
        patch.setattr(ShellPowderPlan, "_gram_block_shape", lambda *args: small)
        reference = run()

    attempts = []
    source = ShellPowderPlan._blocks

    def fail_after_first_block(plan, xp, block_shape=None, *, half=False):
        if block_shape is not None:
            attempts.append((block_shape, half))
        for block in source(plan, xp, block_shape, half=half):
            yield block
            if block_shape == expanded:
                raise cp.cuda.memory.OutOfMemoryError(1, 1, 0)

    with monkeypatch.context() as patch:
        patch.setattr(ShellPowderPlan, "_gram_block_shape", lambda *args: expanded)
        patch.setattr(ShellPowderPlan, "_blocks", fail_after_first_block)
        recovered = run()

    folded = sphere_order % 2 == 0
    assert attempts == [(expanded, folded), (small, folded)]
    for coord in ("energy", "q"):
        np.testing.assert_array_equal(reference[coord], recovered[coord])
    for name in ("I", "A"):
        expected = reference[name].values
        actual = recovered[name].values
        assert np.isfinite(expected).any() and not np.isinf(actual).any()
        np.testing.assert_array_equal(np.isfinite(expected), np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-15, equal_nan=True)
