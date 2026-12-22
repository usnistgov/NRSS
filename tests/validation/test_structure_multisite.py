"""Absolute scalar structure-factor tests. No saved simulator output."""
import numpy as np
import pytest

from NRSS import structure as sf


def _check(xp):
    host = np.asarray if xp is np else xp.asnumpy

    def evaluate(factor, q):
        reference = factor.evaluate(q)
        if xp is np:
            return reference
        d = xp.empty((len(q), 6), dtype=xp.float64)
        d[:, ::2] = xp.asarray(q)
        got = sf._weights(factor, d[:, ::2], xp)
        assert got.dtype == xp.float64 and got.shape == (len(q),)
        got = host(got)
        np.testing.assert_allclose(got, reference, rtol=2e-11, atol=2e-11)
        return got

    # Nonzero common shift, an off-plane separation and deep extinctions.
    eps = np.array([0., 1e-9, -1e-9, 1e-7, -1e-7, 1e-4])
    q = np.zeros((len(eps), 3))
    q[:, 2] = -(np.pi + eps) / 2
    sites = np.array([[0.,0.,0.],[4.,-3.,2.]])
    pair = sf.from_coordinates(xyz_nm=sites + 2.**28)
    power = evaluate(pair, q)
    assert 0 <= power[0] < 1e-28
    # A naive 1 + cos(phi) can round these weak but finite values to zero.
    np.testing.assert_allclose(power[1:], 2*np.sin(eps[1:]/2)**2, rtol=3e-6, atol=0.)
    assert evaluate(pair, np.empty((0,3))).size == 0

    rng = np.random.default_rng(792)
    q = np.vstack((np.zeros(3), rng.uniform(-2., 2., (1024,3))))
    f = sf.lattice(vectors_nm=[[115.,0.,0.]], repeats=72, fractional_basis=[[0.],[.5]])
    alternative = sf.line(spacing_nm=57.5, repeats=144)
    np.testing.assert_allclose(evaluate(f,q), evaluate(alternative,q), rtol=1e-10, atol=3e-10)
    assert abs(evaluate(f,q[:1])[0]-144.) < 1e-12

    vec = np.array([[7.,0.,1.],[2.,8.,0.],[1.,-1.,6.]])
    frac = np.array([[.125,0.,0.],[.25,.75,.5],[0.,.25,.25]])
    count = (4,3,2)
    sites = ((np.indices(count).reshape(3,-1).T[:,None,:]+frac)@vec).reshape(-1,3)
    lattice = sf.lattice(vectors_nm=vec, repeats=count, fractional_basis=frac)
    # Direct enumeration. Retain every out-of-plane phase.
    expected = abs(np.exp(-1j*(q@sites.T)).sum(axis=1))**2 / len(sites)
    for spec in (lattice, sf.from_coordinates(xyz_nm=sites), sf.from_coordinates(xyz_nm=sites[::-1]+2.**20)):
        np.testing.assert_allclose(evaluate(spec, q), expected, rtol=2e-11, atol=2e-10)
    for k in (2,3,8,511,512,513):
        x = rng.uniform(-17.,17.,(k,3))
        p = sf.from_coordinates(xyz_nm=x)
        got = evaluate(p, q[:31])
        reference = abs(np.exp(-1j*(q[:31]@x.T)).sum(axis=1))**2/k
        np.testing.assert_allclose(got, reference, rtol=2e-11, atol=2e-10)
        assert abs(got[0]-k) < 1e-10 and got.min() >= 0.
    coincident = sf.from_coordinates(xyz_nm=[[2.,0.,1.]]*3)
    np.testing.assert_allclose(evaluate(coincident, q), 3., atol=1e-13, rtol=0.)


def test_multisite_explicit_oracle_numpy():
    _check(np)


@pytest.mark.gpu
def test_multisite_explicit_oracle_cupy():
    import cupy as cp
    _check(cp)


@pytest.mark.gpu
@pytest.mark.parametrize("count", [2, 3])
def test_active_multisite_against_single_voxel_phasors(count):
    from NRSS import SFieldMode
    from NRSS._detector_geometry import HC_EV_NM
    from NRSS.morphology import Material, Morphology

    pos = np.array([[2., 4., -1.], [-6., 1., 9.], [8., -10., 3.]])[:count]
    energy = 284.8
    v = np.zeros((5, 7, 9), dtype=np.float32)
    v[2, 3, 4] = 1.
    data = [(v, .013, .002), (1-v, .003, .0005)]
    mats = {j: Material(j, field, S=SFieldMode.ISOTROPIC, energies=[energy],
                        opt_constants={energy: (d, b, d, b)})
            for j, (field, d, b) in enumerate(data, 1)}
    detector = dict(kind="physical", pointing="fixed", distance_mm=100., shape_yx=(7, 9),
                    pitch_mm=(7., 7.), center_px=(4., 3.), pixel_counts=False)
    m = Morphology(2, materials=mats, PhysSize=.5, backend="cupy-rsoxs",
                   config=dict(Energies=[energy], EAngleRotation=[0., 1., 0.], WindowingType=0),
                   backend_options=dict(detector=detector, structure_host=2, energy_progress_bar=False,
                                        structure_factor=sf.from_coordinates(xyz_nm=pos)))
    try:
        measured = m.run(stdout=False, stderr=False).values[0]
        y, x = np.indices((7, 9))
        h = np.stack((7.*(x-4), 7.*(y-3), np.full_like(x, 100.)), axis=-1)
        h /= np.linalg.norm(h, axis=-1, keepdims=True)
        k = 2*np.pi*energy/HC_EV_NM
        q = k*(h-(0.,0.,1.))
        contrast = (1-.013+1j*.002)**2 - (1-.003+1j*.0005)**2
        power = abs(contrast*np.exp(-1j*(q@pos.T)).sum(axis=-1))**2/count
        expected = power*(1.-h[...,0]**2)*(k*k/(4*np.pi))**2
        live = np.any(q != 0.,axis=-1)
        np.testing.assert_array_equal(np.isfinite(measured),live)
        np.testing.assert_allclose(measured[live], expected[live], rtol=2e-5, atol=1e-11)
    finally:
        m.release_runtime()
