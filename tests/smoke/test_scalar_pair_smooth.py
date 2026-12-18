"""Non-DC complex fields for the two stored scalar fractions, in both orders."""
from types import SimpleNamespace as NS

import numpy as np
import pytest


class _PhysicalGrid:
    def _fourier_axis_orders(self, shape, cp, order):
        assert order == "physical"
        return tuple((cp.arange(n, dtype=cp.int32) - n // 2) % n for n in shape)

    def _material_optical_scalars(self, *args, **kwargs):
        raise AssertionError("Eligible scalar pair fell back to ordinary optics")


def _fields(cp, a, b, pairs, rows):
    from NRSS.backends._cupy_energy_basis import build_energy_basis

    energies = [280. + i for i in range(len(pairs))]
    materials = [
        NS(materialID=i + 1, Vfrac=cp.asarray(f), q_components=None, is_full_isotropic=True,
           opt_constants={e: [-u.real, u.imag] * 2 for e, u in zip(energies, optical)})
        for i, (f, optical) in enumerate(zip((a, b), zip(*pairs)))
    ]
    model = NS(NumZYX=a.shape, backend_options={"fourier_order": "physical"},
               WindowingType=0, _backend_runtime_state={})
    grid = NS(fft_shape=a.shape, components=(0, 1, 3, 5),
              endpoints=lambda *args, **kw: cp.arange(a.size, dtype=cp.int64))
    basis = build_energy_basis(_PhysicalGrid(), model, cp, materials, energies, None,
                               "compact_r2c", None, ray_plan=grid)
    assert basis.values.shape == (rows, a.size)
    coeff = cp.asnumpy(basis.coefficients)
    assert np.all(coeff[:, 1] == 0)
    np.testing.assert_array_equal(coeff[:, 0], coeff[:, 2])
    np.testing.assert_array_equal(coeff[:, 0], coeff[:, 3])
    for m, f in zip(materials, (a, b)):
        np.testing.assert_array_equal(cp.asnumpy(m.Vfrac), f)
    values = cp.asnumpy(basis.coefficients[:, 0] @ basis.values)
    return values.astype(np.complex128).reshape(len(pairs), *a.shape)


def _sample(kind):
    if kind == "single":
        a = np.random.default_rng(97230).integers(8, 112, (32, 64, 64), dtype=np.uint8)
        a = a.astype(np.float32) / 128
        a.flat[0] = .75
        b = 1 - a
        b.flat[0] = np.nextafter(np.float32(.25), np.float32(1))
        return a, b
    z, y, x = np.ogrid[-32:33, -32:33, -32:33]
    r = np.sqrt(x*x + y*y + z*z)
    v = (r < 20) if kind == "binary" else .5 * (1 - np.tanh((r - 20) / 2))
    a = v.astype(np.float32)
    return a, np.float32(1) - a


def _check(cp, kind):
    a, b = _sample(kind)
    assert np.all(a + b == 1)  # Float32 addition conceals the signed defects.
    da, db = a.astype(np.float64), b.astype(np.float64)
    residual = da + db - 1
    if kind == "binary":
        assert not np.any(residual)
    elif kind == "smooth":
        assert residual.min() < 0 < residual.max()
    else:
        assert np.count_nonzero(residual) == 1
    rows = 1 if kind == "binary" else 2
    v = -.002 + .003j
    cases = {"match": (v, v), "weak20": (v - 5e-7, v), "delta": (v - 1e-9, v),
             "beta": (v + 1e-9j, v), "ordinary": (-.001 + .003j, -.002 + .0037j)}
    pairs = list(cases.values())
    ab = _fields(cp, a, b, pairs, rows)
    ba = _fields(cp, b, a, [p[::-1] for p in pairs], rows)
    live = np.ones(a.shape, dtype=bool)
    live[tuple(n // 2 for n in a.shape)] = False
    for i, (label, (u, w)) in enumerate(cases.items()):
        x, y = ab[i][live], ba[i][live]
        assert np.isfinite(x).all() and np.isfinite(y).all()
        if label == "match" and kind == "binary":
            assert np.all(x == 0) and np.all(y == 0)
            print(f"TD37 {kind} {label} rows={rows} both_zero=True")
            continue
        # Sum the stored materials in real space before an independent complex FFT.
        # At a match, remove the unit background before multiplying by susceptibility.
        rho = residual * (u * (2 + u)) if u == w else da * (u * (2 + u)) + db * (w * (2 + w))
        ref = np.fft.fftshift(np.fft.fftn(rho - rho.mean()))[live]
        norm = np.linalg.norm(ref)
        assert np.isfinite(norm) and norm > 0
        ea, eb, order = (np.linalg.norm(d) / norm for d in (x - ref, y - ref, x - y))
        print(f"TD37 {kind} {label} rows={rows} norm={norm:.9g} "
              f"AB={ea:.9g} BA={eb:.9g} order={order:.9g}")
        assert ea <= 2e-6 and eb <= 2e-6 and order <= 4e-6, (kind, label, ea, eb, order)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["binary", "smooth", "single"])
def test_scalar_pair_fields_in_both_orders(kind):
    _check(pytest.importorskip("cupy"), kind)
