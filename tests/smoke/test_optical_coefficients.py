"""Check the generic host optical table independently of the CuPy FFTs."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from NRSS.backends._cupy_energy_basis import _basis_coefficients, _nonzero_basis_rows
from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime


def _oracle(row, mode):
    """Square the absolute indices using exact rationals for the represented inputs."""
    dp, bp, do, bo = (Fraction(float(x)) for x in row)

    def susceptibility(d, b):
        return (1 - d)**2 - b**2 - 1, 2 * (1 - d) * b

    parallel = susceptibility(dp, bp)
    perpendicular = susceptibility(do, bo)
    mean = susceptibility((dp + 2*do) / 3, (bp + 2*bo) / 3)
    result = []
    for p, o, m in zip(parallel, perpendicular, mean):
        ensemble = (p + 2*o) / 3
        if mode == "euler":
            result.append((m, o - m, p - o))
        elif mode == "voxel":
            result.append((m, ensemble - m, 2*(p - o) / 3))
        else:
            fraction = 1 if mode == "ensemble" else Fraction(3, 8)
            result.append(((1 - fraction)*m + fraction*ensemble, 0, 2*(p - o) / 3))
    return [complex(r, i) for r, i in zip(*result)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["euler", "ensemble", "global", "voxel"])
def test_compact_optics_round_only_completed_coefficients(dtype, mode):
    # One input ULP of anisotropy must survive even if rounding n would obscure it.
    d = dtype(.007)
    data = {
        280.: (0., 0., 0., 0.),
        284.: (.0071, .0042) * 2,
        285.: (d, .004, np.nextafter(d, dtype(1)), .004),
        286.: (2.**-32, 0., 2.**-35, 0.),
        287.: (0., 1.e-10, 0., 2.e-10),
        288.: (.005, .009, .004, .007),
        289.: (-.004, 0., .002, 0.),  # Mean index is unity despite birefringence.
    }
    rows = {e: np.asarray(row, dtype=dtype) for e, row in data.items()}
    energies = (285., 280., 287., 284., 286., 288., 289., 285.)
    components = (0, 1, 5)  # xx, xy, zz
    population = {"voxel": np.array([.375, .625], dtype=np.float32), "global": .375}
    material = SimpleNamespace(
        opt_constants=rows, is_full_isotropic=False,
        q_components=None if mode == "euler" else dict.fromkeys(components),
        q_convention="population" if mode in population else mode,
        fraction_basis=mode == "voxel", f_A=population.get(mode),
    )
    actual, counts = _basis_coefficients(CupyRsoxsBackendRuntime(), [material], energies, components)
    fraction_column = mode in ("euler", "voxel")
    assert counts == [5 if fraction_column else 4] and actual.dtype == np.complex64
    expected = np.zeros_like(actual)
    for i, energy in enumerate(energies):
        diagonal, fraction, tensor = _oracle(rows[energy], mode)
        expected[i, (0, 2), 0] = diagonal
        if fraction_column:
            expected[i, (0, 2), 1] = fraction
        expected[i, :, -3:] = np.eye(3) * tensor
    # Test small real components separately from large imaginary components.
    np.testing.assert_array_max_ulp(actual.real, expected.real, maxulp=1)
    np.testing.assert_array_max_ulp(actual.imag, expected.imag, maxulp=1)


def test_weak_pair_plus_vacuum_prunes_only_zero_columns():
    runtime = CupyRsoxsBackendRuntime()
    rows = [(.0071, .0042) * 2, (.00714, .00419) * 2, (0., 0.) * 2]
    materials = [
        SimpleNamespace(opt_constants={284.7: row}, is_full_isotropic=True, q_components=None,
                        Vfrac=np.array([v], np.float32))
        for row, v in zip(rows, (.375, .25, .375))
    ]
    table, counts = _basis_coefficients(runtime, materials, [284.7], (0, 1, 5))
    assert counts == [1, 1, 1]
    expected = np.array([_oracle(row, "euler")[0] for row in rows], np.complex64)
    np.testing.assert_array_equal(table[0, 0], expected)
    np.testing.assert_array_equal(table[0, 1], 0.)
    np.testing.assert_array_equal(table[0, 2], expected)
    np.testing.assert_array_equal(_nonzero_basis_rows(runtime, np, materials, counts, table), [True, True, False])


def test_interpolated_signed_dispersion_crossing():
    from NRSS.morphology import OpticalConstants

    energies = [283., 284., 285.]
    d = 2.**-28
    ref = dict(Energy=[282., 286.], DeltaPara=[-d, d], DeltaPerp=[-d/2, d/2],
               BetaPara=[d, 3*d], BetaPerp=[0., d])
    rows = OpticalConstants.calc_constants(energies, ref).opt_constants
    runtime = CupyRsoxsBackendRuntime()
    material = SimpleNamespace(opt_constants=rows)
    for energy in energies:
        t = (energy-282.)/4
        delta = (2*t-1)*d
        row = (delta, (1+2*t)*d, delta/2, t*d)
        np.testing.assert_array_equal(rows[energy], row)
        actual = np.asarray(runtime._material_optical_scalars(material, energy))
        expected = np.asarray(_oracle(row, "euler"), np.complex64)
        np.testing.assert_array_max_ulp(actual.real, expected.real, maxulp=1)
        np.testing.assert_array_max_ulp(actual.imag, expected.imag, maxulp=1)
