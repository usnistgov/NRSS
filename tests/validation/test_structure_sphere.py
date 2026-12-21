"""Analytical first Born controls for active finite translations and 2D spin.

The CPU case supplies exact optical powers to the same replay used by a
prepared response. The GPU test starts from a 3D morphology and measures
the continuum error without fitting scale or rotating the lab field.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from NRSS import structure as sf

if __package__:
    from . import _sf_sphere as sphere
else:
    import _sf_sphere as sphere


def factors():
    return {
        "single": sf.from_coordinates(xyz_nm=[[0.0, 0.0, 0.0]]),
        "fcc": sf.lattice(vectors_nm=sphere.VECTORS, repeats=sphere.REPEATS),
        "positions": sf.from_coordinates(xyz_nm=sphere.sites()),
    }


def analytic_bank(rho, chi, tilted, order=384):
    """Smooth X, Y and signed cross channels in the rotating specimen frame."""
    beta = 2 * np.pi * np.arange(order) / order
    q = sphere.rays(rho[:, None], beta).reshape(-1, 3)
    outgoing = q / sphere.K + [0.0, 0.0, 1.0]
    cols = sphere.optical(q, tilted)[..., :2]
    cols -= outgoing[:, :, None] * (outgoing[:, :, None] * cols).sum(axis=1, keepdims=True)
    x, y = cols[:, :, 0], cols[:, :, 1]
    power = sphere.SCALE * np.stack(
        [(abs(x) ** 2).sum(axis=1), (abs(y) ** 2).sum(axis=1), 2 * (x.conj() * y).sum(axis=1).real]
    )
    shape = (len(rho), len(chi))
    nodes = SimpleNamespace(
        q=q,
        shape=shape,
        n_angles=order,
        target_omega=None,
        target_map=np.repeat(np.arange(len(rho)), len(chi)),
        target_live=np.ones(np.prod(shape), dtype=bool),
        chi=np.tile(chi, len(rho)),
    )
    return nodes, power


def test_sphere_transform_limits_and_integrals():
    """Compare both radial transforms with direct radial quadrature."""
    from numpy.polynomial.legendre import leggauss
    from scipy.special import spherical_jn

    q = np.array([0.0, 1e-7, 0.031, 0.17, 0.30, 0.49, 0.57])
    nodes, weights = leggauss(48)
    for radius in (sphere.RCORE, sphere.R):
        r = radius * (1 + nodes) / 2
        for ell, observed in zip((0, 2), sphere.radial(q, radius), strict=True):
            ref = 2 * np.pi * radius * (spherical_jn(ell, q[:, None] * r) @ (weights * r * r))
            np.testing.assert_allclose(observed, ref, rtol=2e-11, atol=1e-12)


@pytest.mark.parametrize("tilted", [False, True], ids=["radial", "locked"])
def test_spin_against_closed_sphere(tilted):
    """Continuous pair-Bessel result versus actual NumPy replay at converged order."""
    from NRSS.backends._cupy_structure import _weighted

    rho = np.array([sphere.FOCUS, 0.08, 0.17, 0.30, 0.49])
    chi = np.array([0.0, np.pi / 2, np.pi / 4, -0.63, 1.83])
    nodes, power = analytic_bank(rho, chi, tilted)
    assemblies = factors()
    # Cross-check per-site normalization and signed phases independently.
    q = sphere.rays(rho, chi)
    direct = abs(np.exp(-1j * q @ sphere.sites().T).sum(axis=1)) ** 2 / sphere.NSITES
    for name in ("fcc", "positions"):
        np.testing.assert_allclose(assemblies[name].evaluate(q), direct, rtol=2e-11, atol=1e-13)
    assert assemblies["fcc"].evaluate(np.zeros(3)) == sphere.NSITES
    results = {}
    for name, fac in assemblies.items():
        image = _weighted(np, nodes, power, fac)
        h0, hc, hs = sphere.powder(rho, tilted, name != "single")
        expected = h0[:, None] + hc[:, None] * np.cos(2 * chi) + hs[:, None] * np.sin(2 * chi)
        np.testing.assert_allclose(image, expected, rtol=2e-10, atol=2e-11)
        results[name] = sphere.axial_sectors(image[:, 0], image[:, 1])
    single, packed = results["single"], results["fcc"]
    if tilted:
        # A separate average would leave A unchanged. This is a strong counterexample.
        assert packed[2, 0] - single[2, 0] < -0.18
        # Fixed qz breaks the in-plane antipodal symmetry for this assembly.
        even = sphere.powder(rho, True, drop_odd=True)
        assert abs(sphere.sectors(even)[2, 3] - packed[2, 3]) > 0.005
    else:
        gain = sphere.sf_moments(rho, 0)[:, 0].real
        np.testing.assert_allclose(
            packed[:2] / single[:2], np.broadcast_to(gain, (2, len(rho))), rtol=2e-10
        )
        np.testing.assert_allclose(packed[2], single[2], rtol=0, atol=2e-11)
        assert gain[0] > 7.0


def model(tilted, spin, *, side=5, order=96, voxel_nm=1.0):
    from NRSS import SFieldMode
    from NRSS.morphology import Material, Morphology

    _, core, shell, host, theta, psi = sphere.draw(voxel_nm)
    e = [sphere.ENERGY]

    def material(key, phi, npar, nperp=None, angles=None):
        axis = dict(S=SFieldMode.ISOTROPIC)
        if angles is not None:
            axis = dict(S=np.ones_like(phi), theta=angles[0], psi=angles[1])
        if nperp is None:
            nperp = npar
        oc = (1 - npar.real, npar.imag, 1 - nperp.real, nperp.imag)
        return Material(key, phi, energies=e, opt_constants={e[0]: oc}, **axis)

    first = (
        material(
            1,
            core,
            sphere.CORE_PAR,
            sphere.CORE_PERP,
            (np.full_like(core, sphere.TH), np.full_like(core, sphere.AZ)),
        )
        if tilted
        else material(1, core, sphere.CORE_ISO)
    )
    materials = {
        1: first,
        2: material(2, shell, sphere.SHELL_PAR, sphere.SHELL_PERP, (theta, psi)),
        3: material(3, host, sphere.HOST),
    }
    detector = dict(
        kind="physical",
        pointing="fixed",
        shape_yx=(side, side),
        distance_mm=sphere.DISTANCE,
        pitch_mm=(sphere.PITCH,) * 2,
        center_px=((side - 1) / 2,) * 2,
        pixel_counts=False,
    )
    options = dict(detector=detector, energy_progress_bar=False)
    if spin:
        options.update(powder="2d", powder_azimuth_samples=order)
    return Morphology(
        3,
        materials,
        PhysSize=voxel_nm,
        config=dict(Energies=e, WindowingType=0, EAngleRotation=[0.0, 1.0, 0.0]),
        backend="cupy-rsoxs",
        backend_options=options,
    )


def images(bank, side, voxel_nm):
    # The active solver returns squared voxel sums. Convert once to continuum units.
    return {
        k: np.asarray(bank.apply(f).values).reshape(side, side) * voxel_nm**6
        for k, f in factors().items()
    }


def check_small(got, tilted, spin):
    """Small central panel has no form-factor minima. Use all 24 non-DC rays."""
    side = 5
    expected = {}
    for name in ("single", "fcc"):
        q, ref = sphere.panel(tilted, spin, side=side, with_lattice=name == "fcc")
        assert np.isnan(ref[2, 2]) and np.isfinite(ref).sum() == 24
        expected[name] = ref
        np.testing.assert_array_equal(np.isnan(got[name]), np.isnan(ref))
        np.testing.assert_allclose(got[name], ref, rtol=0.005, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(got["positions"], got["fcc"], rtol=1e-5, atol=1e-9, equal_nan=True)
    if not spin:
        # Check multiplication once on the identical voxel realization.
        phase = abs(np.exp(-1j * q @ sphere.sites().T).sum(axis=-1)) ** 2 / sphere.NSITES
        np.testing.assert_allclose(
            got["fcc"], got["single"] * phase, rtol=1e-5, atol=1e-9, equal_nan=True
        )
        return
    value = {}
    for name in expected:
        value[name] = sphere.focus_sectors(got[name])
        ref = sphere.sectors(sphere.powder([sphere.FOCUS], tilted, name == "fcc"))[:, 0]
        np.testing.assert_allclose(value[name][:2], ref[:2], rtol=0.005)
        assert abs(value[name][2] - ref[2]) < 0.002
    change = value["fcc"][2] - value["single"][2]
    if tilted:
        assert change < -0.18
    else:
        assert abs(change) < 0.0005
        gain = sphere.sf_moments([sphere.FOCUS], 0)[0, 0].real
        np.testing.assert_allclose(value["fcc"][:2] / value["single"][:2], gain, rtol=0.001)


@pytest.mark.gpu
@pytest.mark.parametrize("tilted", [False, True], ids=["radial", "locked"])
@pytest.mark.parametrize("spin", [False, True], ids=["fixed", "spin"])
def test_sphere_voxels_against_continuum(tilted, spin):
    morph = model(tilted, spin)
    try:
        with sf.prepare(morph, host=3) as bank:
            check_small(images(bank, 5, 1.0), tilted, spin)
    finally:
        morph.release_runtime()
