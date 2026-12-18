"""Numerical invariants for the unwindowed, exactly closed scalar pair."""
from types import SimpleNamespace
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _pair(cp, a, b):
    return [
        SimpleNamespace(Vfrac=cp.asarray(v), opt_constants={285.: [d, .003] * 2},
                        is_full_isotropic=True, q_components=None)
        for v, d in ((a, .0020005), (b, .002))
    ]


@pytest.mark.parametrize("offset", [0, 2**23])
def test_scalar_pair_order(offset):
    cp = pytest.importorskip("cupy")
    from NRSS.backends._cupy_scalar_pair import plan_scalar_pair
    shape = (33, 33, 33)
    f = ((np.random.default_rng(57219).integers(1, 17, shape) + offset) * 2.**-24).astype("f")
    pair = _pair(cp, f, 1 - f)
    a, b = -.0020005 + .003j, -.002 + .003j
    ref = ((a-b) * (2+a+b) * np.fft.rfftn(f.astype(float)-f.mean(dtype=float))).ravel()[1:]
    for materials in (pair, pair[::-1]):
        plan = plan_scalar_pair(cp, materials, [285.], (0,), shape)
        assert plan.coefficients.shape == (1, 1, 1)
        buf = cp.empty(shape, dtype=cp.float32)
        plan.fill(cp, materials, 0, buf)
        field = cp.asnumpy(cp.fft.rfftn(buf)).ravel()[1:] * plan.coefficients[0, 0, 0]
        assert np.linalg.norm(field-ref) <= 2.e-6*np.linalg.norm(ref)


@pytest.mark.parametrize("toward", [-1., 1.])
def test_scalar_pair_sub_ulp_defect(toward):
    cp = pytest.importorskip("cupy")
    from NRSS.backends._cupy_scalar_pair import plan_scalar_pair
    a = np.full((3, 4, 5), .75, "f")
    b = np.full_like(a, .25)
    b.flat[-1] = np.nextafter(np.float32(.25), np.float32(toward))
    assert (a+b == 1).all()
    pair = _pair(cp, a, b)
    for materials in (pair, pair[::-1]):
        plan = plan_scalar_pair(cp, materials, [285.], (0,), a.shape)
        if plan is not None:
            assert plan.coefficients.shape == (1, 1, 2)
            buf = cp.empty_like(materials[0].Vfrac)
            plan.fill(cp, materials, 1, buf)
            np.testing.assert_array_equal(cp.asnumpy(buf), a.astype(float) + b - 1.)
