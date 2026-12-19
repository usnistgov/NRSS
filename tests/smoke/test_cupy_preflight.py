"""Validate metadata before importing the CUDA runtime or staging arrays."""

import numpy as np
import pytest

from NRSS.backends import cupy_rsoxs
from tests.smoke.test_cupy_q_window import _morphology


@pytest.mark.parametrize(("field", "value", "message"), (
    ("S", None, "S is not populated"),
    ("theta", np.zeros((1, 2, 3), np.float32), "theta shape"),
    ("opt_constants", {285.: [0., 0., 0., np.nan]}, "four finite optical constants"),
))
def test_preflight_rejects_unsafe_material(field, value, message, monkeypatch):
    model = _morphology((3, 19, 17), [0., 1., 0.], (285.,))
    setattr(model.materials[1], field, value)
    monkeypatch.setattr(cupy_rsoxs, "require_cupy_modules", lambda: pytest.fail("entered GPU setup"))
    with pytest.raises(ValueError, match=message):
        model.run(stdout=False, stderr=False)


@pytest.mark.parametrize("shape", ((8, 1, 32), (8, 32, 1)))
def test_unresolved_lateral_axes_fail_before_gpu_setup(shape, monkeypatch):
    model = _morphology(shape, [0., 1., 0.], (285.,))
    monkeypatch.setattr(cupy_rsoxs, "require_cupy_modules", lambda: pytest.fail("entered GPU setup"))
    with pytest.raises(ValueError, match="Broadcast an invariant grating"):
        model.run(stdout=False, stderr=False)


@pytest.mark.parametrize("angles", ((0., 1.), (0., np.inf, 0.), (0., -1., 10.), (10., 0., 0.)))
def test_preflight_rejects_unsafe_schedule(angles, monkeypatch):
    model = _morphology((3, 19, 17), angles, (285.,))
    monkeypatch.setattr(cupy_rsoxs, "require_cupy_modules", lambda: pytest.fail("entered GPU setup"))
    with pytest.raises(ValueError, match="EAngleRotation"):
        model.run(stdout=False, stderr=False)
