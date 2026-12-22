"""Independent finite translations, host excess, and same-node replay."""

import numpy as np
import pytest
import xarray as xr

from NRSS import SFieldMode, structure as sf
from NRSS._detector_geometry import DetectorGeometry, HC_EV_NM
from NRSS.morphology import Material, Morphology
from NRSS.observations import axis_rotations


ENERGIES = (285., 310.)
OPTICS = (.013, .002, .013, .002)
HOST = (.003, .0005, .003, .0005)


def _model(options, *, contrast=OPTICS, pitch=1., field=None):
    shape = (5, 7, 9)
    if field is None:
        field = np.zeros(shape, dtype=np.float32)
        field[3, 2, 6] = 1
    materials = {
        i: Material(i, data, S=SFieldMode.ISOTROPIC, energies=ENERGIES,
                    opt_constants={energy: row for energy in ENERGIES})
        for i, data, row in ((1, field, contrast), (2, 1-field, HOST))
    }
    return Morphology(2, materials=materials, PhysSize=pitch, backend="cupy-rsoxs",
                      config={"Energies": ENERGIES, "EAngleRotation": [0., 1., 0.]},
                      backend_options={"energy_progress_bar": False, **options})


def test_finite_geometry_and_radial_bounds():
    vectors = np.array([[7, 0, 0], [1, 6, .5]])
    basis = np.array([[0, 0], [.25, .75]])
    factor = sf.lattice(vectors_nm=vectors, repeats=(4, 3), fractional_basis=basis)
    sites = ((np.indices((4, 3)).reshape(2, -1).T[:, None] + basis) @ vectors).reshape(-1, 3)
    rng = np.random.default_rng(22)
    q = rng.uniform(-1, 1, (51, 3))
    exact = np.abs(np.exp(-1j*(q @ sites.T)).sum(axis=1))**2 / len(sites)
    np.testing.assert_allclose(factor.evaluate(q), exact, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sf.from_coordinates(xyz_nm=sites + 2.**20).evaluate(q),
                               exact, rtol=1e-12, atol=1e-13)
    assert sf.line(spacing_nm=5, repeats=30).evaluate([0, 0, 0]) == 30
    with pytest.raises(ValueError, match="table lacks"):
        sf.table(q_nm_inv=[0, .5], values=[1, 1]).evaluate([.5, .5, 0])
    assert sf.table(q_nm_inv=[0, .5], values=[1, 2], radial="rho").evaluate([.5, 0, 4]) == 2


def test_one_site_phase_bypass_preserves_finite_grating(monkeypatch):
    def unexpected_phase(*args):
        pytest.fail("One-site weights entered the phase evaluator")

    monkeypatch.setattr(sf, "_phase_power", unexpected_phase)
    q = np.array([[[0., 0., 0.], [0., 0., -np.pi/4]],
                  [[-.17, .32, -.38], [.09, -.22, .13]]])
    explicit = sf.from_coordinates(xyz_nm=[[3., -9., 4.]])
    weights = explicit.evaluate(q)
    np.testing.assert_array_equal(weights, np.ones((2, 2)))
    assert weights.dtype == np.float64
    np.testing.assert_array_equal(explicit.evaluate(np.empty((0, 3))), np.empty(0))

    line_vectors = np.array([[4., 0., 2.]])
    for vectors, repeats, basis in (
        (line_vectors, (4,), [.375]),
        (np.array([[4., 0., 2.], [1., 5., -.3], [.9, .6, 4.]]), (3, 2, 4), [.25, .5, .75]),
    ):
        factor = sf.lattice(vectors_nm=vectors, repeats=repeats, fractional_basis=[basis])
        sites = (np.indices(repeats).reshape(len(repeats), -1).T + basis) @ vectors
        oracle = abs(np.exp(-1j * (q @ sites.T)).sum(axis=-1))**2 / len(sites)
        achieved = factor.evaluate(q)
        assert factor.record()["fractional_basis"] == (tuple(basis),)
        assert achieved[0, 0] == len(sites)
        np.testing.assert_allclose(achieved, oracle, rtol=1e-13, atol=1e-13)
    assert sf.lattice(vectors_nm=line_vectors, repeats=4,
                      fractional_basis=[[.375]]).evaluate(q[0, 1]) < 1e-28


def test_phase_bypass_keeps_multisite_extinction_and_input_validation():
    vectors = [[4., 0., 2.]]
    factor = sf.lattice(vectors_nm=vectors, repeats=(1,), fractional_basis=[[0.], [.5]])
    q = np.array([[0., 0., 0.], [0., 0., -np.pi]])
    achieved = factor.evaluate(q)
    assert achieved[0] == 2
    assert achieved[1] < 1e-28
    np.testing.assert_array_equal(achieved, sf.from_coordinates(xyz_nm=[[0., 0., 0.], [2., 0., 1.]]).evaluate(q))

    for invalid in ([], [[np.nan, 0., 0.]], [[1., 2.]]):
        with pytest.raises(ValueError, match="finite coordinates"):
            sf.from_coordinates(xyz_nm=invalid)
    for invalid in ([], [[np.inf]], [[.5, .5]], [[1.]], [[.5], [.5]]):
        with pytest.raises(ValueError, match="fractional_basis|Fractional basis"):
            sf.lattice(vectors_nm=vectors, repeats=(2,), fractional_basis=invalid)
    single = sf.from_coordinates(xyz_nm=[[3., -9., 4.]])
    for invalid in ([.2, .3], [.2, .3, np.nan]):
        with pytest.raises(ValueError, match="finite signed q"):
            single.evaluate(invalid)


def test_hardsphere_direct_correlation():
    from numpy.polynomial.legendre import leggauss
    q = np.geomspace(.0001, 30, 124)
    eta = .331
    nodes, weights = leggauss(256)
    r = (nodes+1)/2
    a = (1+2*eta)**2/(1-eta)**4
    b = -6*eta*(1+eta/2)**2/(1-eta)**4
    c = eta*a/2
    s = 1/(1 + 24*eta * (np.sinc(6*q[:, None]*r/np.pi) @ (weights/2*r*r*(a+b*r+c*r**3))))
    f = sf.hardsphere(radius_nm=3., volume_fraction=eta)
    np.testing.assert_allclose(f.evaluate(np.stack([q, 0*q, 0*q], axis=1)), s, rtol=1e-10)
    np.testing.assert_allclose(f.evaluate([0, 0, 0]), (1-eta)**4/(1+2*eta)**2)


@pytest.mark.gpu
def test_inactive_unity_and_early_bo_guard():
    base = _model({}).run(stdout=False, stderr=False)
    unity = _model({"structure_factor": sf.unity(), "structure_host": "vacuum"}).run(stdout=False, stderr=False)
    xr.testing.assert_identical(base, unity)
    with pytest.raises(ValueError, match="requires rays"):
        _model(dict(depth_sampling="continuous", structure_factor=sf.line(spacing_nm=7, repeats=2), structure_host=2))


@pytest.mark.gpu
@pytest.mark.parametrize("physical", (False, True))
def test_ordered_finite_scan_against_translated_voxel(physical):
    from NRSS._beam import BeamFrame

    axis = (0., 1., 0.)
    angles = (-33., 0., 19., -33.)
    detector = dict(kind="physical", distance_mm=100., shape_yx=(3, 5),
                    pitch_mm=(7., 4.), center_px=(1.65, .85)) if physical else dict(kind="reciprocal")
    factor = sf.line(spacing_nm=20.93, repeats=5)
    options = dict(detector=detector, structure_factor=factor, structure_host=2,
                   sample_rotation_angles=angles, sample_rotation_axis=axis, polarization_angle_deg=37.)
    pitch = .4 if physical else .8
    morph = _model(options, pitch=pitch)
    actual = morph.run(stdout=False, stderr=False)
    np.testing.assert_array_equal(actual.isel(pose=0), actual.isel(pose=3))

    beam = BeamFrame.build(angle_deg=37.)
    panel = DetectorGeometry.build(beam, morph.NumZYX, pitch, morph.backend_options["detector"])
    rotations = axis_rotations(axis, np.deg2rad(angles))
    motif = np.array((2., -1., 1.))*pitch
    placements = np.arange(5)[:, None]*np.array((20.93, 0., 0.)) + motif
    dielectric = (1-OPTICS[0]+1j*OPTICS[1])**2 - (1-HOST[0]+1j*HOST[1])**2
    for i, energy in enumerate(actual.energy.values):
        q, h, _, _ = panel.rays(energy, np.arange(np.prod(panel.shape)), np)
        for j, rotation in enumerate(rotations):
            phase = np.exp(-1j * (q @ rotation @ placements.T)).sum(axis=1)
            electric = np.asarray(beam.electric_field)
            outgoing = electric - (h @ electric)[:, None]*h
            amplitudes = phase[:, None]*outgoing*dielectric
            k = 2*np.pi*energy/HC_EV_NM
            reference = np.sum(np.abs(amplitudes)**2, axis=1)/5 * (k*k/(4*np.pi))**2
            values = actual.values[i, j].ravel()
            live = np.isfinite(values)
            assert live.any()
            np.testing.assert_allclose(values[live], reference[live], rtol=2e-5, atol=1e-11)


def test_prepared_snapshot_public_copies(tmp_path):
    from NRSS._structure_response import PreparedResponse

    meta = dict(version=1, energies=[285.], dims=["energy", "ray"], variables=[],
                attrs={"geometry": {"angles": [10., 20.]}}, partial=False,
                origin="occupied_voxel_center", payload="fixed_ray_power_or_three_powder_terms")
    bank = dict(q=np.array([[.12, .1, -.02], [.21, .2, -.08]]), shape=[2],
                n_angles=0, power=np.array([1., 2.]))
    coords = {"q": (["ray"], np.array([.12, .21]), {"calibration": {"pitch": [0.8, 0.9]}})}
    response = PreparedResponse(meta, [bank], coords)
    original = response.apply(sf.unity())

    view = response.describe()
    view["energies"].clear()
    view["variables"].append("unexpected")
    view["attrs"]["geometry"]["angles"][0] = -30.
    altered = response.apply(sf.unity())
    altered.attrs["geometry"]["angles"].clear()
    altered.q.attrs["calibration"]["pitch"][0] = -1.
    altered.q.values[0] = -1.
    altered.values[0, 0] = -1.
    xr.testing.assert_identical(response.apply(sf.unity()), original)

    path = tmp_path/"owned.h5"
    response.save(path)
    with sf.load(path) as replay:
        xr.testing.assert_identical(replay.apply(sf.unity()), original)


def test_separable_signed_rings_match_voxel_sum():
    from NRSS.backends._cupy_structure_fields import signed_ray_tensor, signed_ring_tensor, signed_tensor

    rng = np.random.default_rng(315)
    shape = (3, 4, 5)
    pitch = 0.83
    values = rng.normal(size=(6, *shape)) + 1j*rng.normal(size=(6, *shape))
    zyx = np.indices(shape).reshape(3, -1).T
    xyz = pitch*(zyx - (np.asarray(shape)-1)/2)[:, ::-1]
    q = rng.uniform(-1., 1., size=(3, 17, 3))
    q[..., 2] = q[:, :1, 2]
    direct = signed_tensor(np, q.reshape(-1, 3), xyz, values.reshape(6, -1))
    np.testing.assert_allclose(signed_ring_tensor(np, q, values, pitch), direct, atol=5e-14, rtol=5e-14)
    q[..., 2] = rng.uniform(-.4, .2, q.shape[:2])
    direct = signed_tensor(np, q.reshape(-1, 3), xyz, values.reshape(6, -1))
    tiled = signed_ray_tensor(np, q.reshape(-1, 3), np.ascontiguousarray(values.transpose(1, 2, 3, 0)),
                              pitch, workspace_bytes=8192)
    np.testing.assert_allclose(tiled, direct, atol=5e-14, rtol=5e-14)


def test_exact_point_route_is_independent_of_whole_panel_work():
    from types import SimpleNamespace
    from NRSS.backends._cupy_structure import _point_route

    grid = SimpleNamespace(q=np.empty((1000, 3)), n_angles=0)
    plan = SimpleNamespace(grid={285.: grid})
    assert _point_route(plan,(120,120,120)) == "ray_sum"
    assert _point_route(plan,(5,7,11)) == "signed_sum"


@pytest.mark.gpu
@pytest.mark.parametrize(("pitch", "pad", "contrast"), [
    (.8, None, OPTICS), (1.13, (24, 25, 26), (.003002, .000501, .003002, .000501)),
])
def test_fixed_panel_crop_and_poses_preserve_signed_sampling(pitch, pad, contrast):
    sites = np.asarray(((0., 0., 0.), (6.5, -2., 1.25)))
    field = np.zeros((23, 23, 23), dtype=np.float32)
    field[3:7, 6:12, 6:16] = .7
    field[8:13, 3:10, 8:11] = .21
    factor = sf.from_coordinates(xyz_nm=sites)
    base = dict(structure_host=2, structure_factor=factor, polarization_angle_deg=37.)
    if pad:
        base["virtual_3d_pad_to"] = pad

    def panel(ny, nx=19, **options):
        detector = dict(kind="physical", distance_mm=100., shape_yx=(ny,nx),
                        pitch_mm=(3.,3.), center_px=(9.,9.))
        m = _model(dict(base, detector=detector, **options), pitch=pitch, field=field, contrast=contrast)
        return m.run(stdout=False, stderr=False)

    small = panel(18)
    same = panel(19)
    repeat = panel(18, sample_rotation_axis=(0.,1.,0.), sample_rotation_angles=(0.,0.))
    larger = panel(31, 29)
    np.testing.assert_allclose(same.values[:, :18], small, rtol=1e-12)
    for j in (0,1):
        np.testing.assert_allclose(repeat.isel(pose=j), small, rtol=1e-12)
    np.testing.assert_allclose(larger.values[:, :18,:19], small, rtol=1e-12)
    ijk = np.argwhere(field)
    xyz = (ijk-11)[:, ::-1]*pitch
    amp = (1-contrast[0]+1j*contrast[1])**2-(1-HOST[0]+1j*HOST[1])**2
    y, x = np.indices((31,29))
    h = np.stack((3.*(x-9),3.*(y-9),np.full_like(x,100.)), axis=-1).reshape(-1, 3)
    h /= np.linalg.norm(h,axis=1)[:, None]
    e = np.array((np.cos(np.deg2rad(37.)),np.sin(np.deg2rad(37.)),0.))
    for energy, actual in zip(larger.energy.values, larger.values, strict=True):
        k = 2*np.pi*energy/HC_EV_NM
        q = k*(h-(0.,0.,1.))
        tensor = (np.exp(-1j*q @ xyz.T) @ field[tuple(ijk.T)])*amp
        power = abs(tensor)**2*(1-(h @ e)**2)*(k*k/(4*np.pi))**2
        power *= abs(np.exp(-1j*q @ sites.T).sum(axis=1))**2/len(sites)
        assert np.array_equal(np.isfinite(actual.ravel()), np.any(q!=0.,axis=1))
        delta = np.nan_to_num(actual.ravel()-power)
        assert np.linalg.norm(delta) <= 1e-4*np.linalg.norm(np.where(np.any(q!=0.,axis=1),power,0.))
        assert max(abs(delta)) <= 1e-4*max(power)


@pytest.mark.gpu
def test_prepared_snapshot_checksums_and_ownership(tmp_path):
    opts = dict(result_layout="i_para_i_perp", powder="2d", powder_azimuth_samples=24)
    f1 = sf.line(spacing_nm=19.5, repeats=2)
    f2 = sf.line(spacing_nm=22., repeats=2)
    morph = _model(opts)
    baseline = _model(dict(**opts, structure_factor=f1, structure_host=2)).run(stdout=False, stderr=False)
    path = tmp_path/"response.h5"
    with sf.prepare(morph, host=2, for_factors=(f1, f2)) as response:
        original = response.apply(f1)
        np.testing.assert_allclose(original.I_para, baseline.I_para, rtol=1e-12)
        assert response.describe()["replay_optical_projections"] == 0
        response.save(path)
        morph.materials[1].Vfrac.fill(0)
        morph.release_runtime()
        xr.testing.assert_identical(response.apply(f1), original)
        altered = response.apply(f2)
        assert not np.array_equal(original.I_para, altered.I_para, equal_nan=True)
    with pytest.raises(RuntimeError, match="closed"):
        response.apply(f1)
    with sf.load(path) as replay:
        xr.testing.assert_identical(replay.apply(f1), original)
        xr.testing.assert_identical(replay.apply(f2), altered)
    with pytest.raises(ValueError, match="max_bytes"):
        sf.load(path, max_bytes=1)

    import h5py
    with h5py.File(path, "r+") as f:
        ds = f["payload/0/q"]
        ds[0, 0] += 1.
    with pytest.raises(ValueError, match="checksum mismatch"):
        sf.load(path)


@pytest.mark.parametrize("size", [82, 83, 255, 256, 300])
@pytest.mark.parametrize("route", ["signed_sum", "ray_sum", "ring_sum"])
def test_exact_workspace_admits_minimum_for_occupied_shape(size, route):
    from NRSS.backends._cupy_structure import _exact_workspace
    from NRSS.backends._cupy_structure_fields import signed_workspace_minimum

    shape = (7, size, size)
    required = signed_workspace_minimum(route, shape)
    source = np.prod(shape) * 480
    outputs = 8192
    budget = source + outputs + required
    values = dict(requested=budget, headroom=budget, source_bytes=source, output_bytes=outputs)
    assert _exact_workspace(route, shape, required, **values) == required
    with pytest.raises(ValueError, match="available signed tile bytes"):
        _exact_workspace(route, shape, required-1, **dict(values, headroom=budget-1))


def test_large_ring_bounded_budget_uses_more_than_normal_scratch_target():
    from NRSS.backends._cupy_structure import _WORKSPACE, _exact_workspace
    from NRSS.backends._cupy_structure_fields import signed_workspace_minimum

    shape = (300, 300, 300)
    minimum = signed_workspace_minimum("ring_sum", shape)
    assert minimum > _WORKSPACE
    total = 14*2**30
    source = 300**3 * 480
    assert _exact_workspace("ring_sum", shape, total-source, requested=total, headroom=total,
                            source_bytes=source, output_bytes=0) == minimum
