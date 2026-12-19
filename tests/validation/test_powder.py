"""Check powder harmonics against explicit rotations and the on-shell projector."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from NRSS import SFieldMode
from NRSS.backends._cupy_powder import ring_harmonics
from NRSS.backends._cupy_powder_ring import fused_ring_harmonics, quadrature_directions
from NRSS.morphology import Material, Morphology


@pytest.mark.physics_validation
@pytest.mark.cpu
def test_ring_harmonics_against_explicit_rotations():
    """An asymmetric response plane must retain the sine and cross harmonics."""
    ny, nx = 31, 45
    y, x = np.mgrid[-15:16, -22:23] / 12
    planes = np.stack((4 + x*y + x/5, 5 + x*x/4, 1 + y*y)).astype(np.float32)
    dx, dy = 0.031, 0.047
    radius = np.array([0, 0.2, 0.51])
    count = 4096
    chi = 2 * np.pi * 541 / count
    h0, hc, hs, coverage = ring_harmonics(planes, radius, (dx, dy), (22, 15), count, False, np)
    turn = 2 * np.pi * np.arange(count) / count
    beta = chi + turn
    coordinates = [radius[:, None] * np.sin(beta) / dy + 15, radius[:, None] * np.cos(beta) / dx + 22]
    xx, yy, cross = [map_coordinates(p.astype(np.float64), coordinates, order=1) for p in planes]
    explicit = (xx * np.cos(turn)**2 + yy * np.sin(turn)**2 + cross * np.cos(turn) * np.sin(turn)).mean(1)
    actual = h0 + hc * np.cos(2 * chi) + hs * np.sin(2 * chi)
    np.testing.assert_array_equal(coverage, 1)
    np.testing.assert_allclose(actual, explicit, rtol=2e-13)
    assert abs(actual[-1] - (h0 + hc * np.cos(2 * chi))[-1]) > 0.05

    planes[:, :14, :] = np.nan
    strict = ring_harmonics(planes, radius, (dx, dy), (22, 15), count, False, np)
    partial = ring_harmonics(planes, radius, (dx, dy), (22, 15), count, True, np)
    assert np.all(np.isnan(strict[:3, 1:]))
    assert np.all(np.isfinite(partial[:3]))
    np.testing.assert_array_equal(strict[3], partial[3])
    assert np.all((partial[3, 1:] > 0) & (partial[3, 1:] < 1))


def _point_morphology(layout, *, powder="2d", shape=(1, 33, 49), **options):
    energy = [284.8, 287.0]
    fraction = np.zeros(shape, dtype=np.float32)
    fraction[0, 0, 0] = 1.0
    material = Material(
        1, Vfrac=fraction, S=SFieldMode.ISOTROPIC, energies=energy,
        opt_constants={value: [0.003, 0.008, 0.003, 0.008] for value in energy},
    )
    matrix = Material(
        2, Vfrac=1 - fraction, S=SFieldMode.ISOTROPIC, energies=energy,
        opt_constants={value: [0., 0., 0., 0.] for value in energy},
    )
    return Morphology(
        2, {1: material, 2: matrix}, PhysSize=3,
        config={"Energies": energy},
        backend_options={"powder": powder, "result_layout": layout, **options},
    )


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_beam_powder_preserves_layouts_and_field_angle():
    """A scalar point has angular response 1−(q_perp/k)² cos²(chi−E)."""
    options = {"polarization_angle_deg": 37., "powder_azimuth_samples": 256, "q_max": 0.7}
    polar = _point_morphology("integrated", **options).run(stdout=False, stderr=False)
    k = (2 * np.pi / 1239.84197) * polar.energy.values[:, None, None]
    theta = np.deg2rad(polar.chi.values[None, :, None] - 37.)
    expected = 1 - (polar.q.values / k)**2 * np.cos(theta)**2
    expected = np.broadcast_to(expected, polar.shape)
    values = polar.values
    live = np.isfinite(values)
    assert (~live[..., 0]).all()
    assert live[..., 1:].all()
    contrast = abs((1 - .003 + .008j)**2 - 1)**2
    reference = k**4 / (4 * np.pi)**2 * contrast
    np.testing.assert_allclose((values / reference)[live], expected[live], rtol=5e-4)

    sectors = _point_morphology("i_para_i_perp", **options).run(stdout=False, stderr=False)
    combined = _point_morphology("i_a", **options).run(stdout=False, stderr=False)
    a = (sectors.I_para - sectors.I_perp) / (sectors.I_para + sectors.I_perp)
    np.testing.assert_allclose(combined.A, a, atol=2e-15)
    np.testing.assert_allclose(combined.I, polar.mean("chi"), rtol=2e-15)
    image = _point_morphology("detector", **options).run(stdout=False, stderr=False)
    assert np.isnan(image.sel(qy=0., qx=0.)).all()
    assert int(image.count()) < image.size


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_powder_rejects_a_second_rotation_ensemble():
    morphology = _point_morphology("integrated")
    morphology.EAngleRotation = [0., 15., 165.]
    with pytest.raises(ValueError, match="requires a single incident field"):
        morphology.run(stdout=False, stderr=False)


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("partial", [False, True])
def test_fused_rings_match_masked_interpolant(partial):
    import cupy as cp

    generator = np.random.default_rng(121)
    planes = generator.normal(size=(3, 32, 51)).astype(np.float32)
    planes[:, 1:7, 15:28] = np.nan
    radii = np.linspace(0, 1.2, 63)
    spacing = (0.046, 0.058)
    center = (17.25, 16.)
    count = 2037
    expect = ring_harmonics(planes, radii, spacing, center, count, partial, np)
    actual = fused_ring_harmonics(
        cp, cp.asarray(planes), cp.asarray(radii), spacing, center, quadrature_directions(count, cp), partial,
    )
    np.testing.assert_allclose(cp.asnumpy(actual), expect, rtol=2e-13, atol=2e-15)


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_tilted_sample_normal_uses_physical_poses():
    """Rotate an anisotropic dielectric direction before the laboratory projector."""
    from scipy.spatial.transform import Rotation

    from NRSS.backends._cupy_powder_poses import pose_rotations

    energy = 284.8
    shape = (1, 17, 21)
    phi = np.zeros(shape, dtype=np.float32)
    phi[0, 0, 0] = 1
    polar, azimuth = 0.61, 0.39
    optics = [0.003, 0.018, 0.001, 0.003]
    material = Material(
        1, phi, np.ones_like(phi), np.full_like(phi, polar), np.full_like(phi, azimuth),
        energies=[energy], opt_constants={energy: optics},
    )
    matrix = Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=[energy], opt_constants={energy: [0.]*4})
    tilt = 0.56
    k_in = np.array([np.sin(tilt), 0, np.cos(tilt)])
    a, b = np.array([np.cos(tilt), 0, -np.sin(tilt)]), np.array([0, 1., 0])
    field, roll = np.deg2rad((37., 21.))
    electric = np.cos(field)*a + np.sin(field)*b
    u, v = np.cos(roll)*a + np.sin(roll)*b, np.cos(roll)*b - np.sin(roll)*a
    detector = dict(kind="physical", shape_yx=(7, 9), distance_mm=110, pitch_mm=(1.5, 2), roll_deg=21.)
    options = dict(powder="2d", k_in=k_in, polarization_angle_deg=37.,
                   detector=detector, powder_azimuth_samples=48)
    model = Morphology(
        2, {1: material, 2: matrix}, PhysSize=3., config={"Energies": [energy]},
        backend_options={**options, "powder_axis": "sample_normal"},
    )
    actual = model.run(stdout=False, stderr=False).values[0]
    beta = np.arange(48)*2*np.pi/48
    angles = np.column_stack((0*beta, 0*beta, beta))
    rotations = Rotation.from_rotvec(angles)
    np.testing.assert_allclose(pose_rotations((0., 0., 1.), 48), rotations.as_matrix(), atol=4e-16)
    direction = np.array([np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar)])
    axis = rotations.apply(direction)
    # The material optics array is [delta_parallel, beta_parallel, delta_perp, beta_perp].
    ne, no = 1-optics[0]+1j*optics[1], 1-optics[2]+1j*optics[3]
    response = (no*no-1)*electric + (ne*ne-no*no)*(axis @ electric)[:, None]*axis
    y, x = np.mgrid[-3:4, -4:5]
    rays = 110*k_in + (1.5*x[..., None])*u + (2*y[..., None])*v
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    outgoing = response - (rays @ response.T)[..., None] * rays[..., None, :]
    k = 2*np.pi*energy/1239.84197
    expected = np.mean(np.sum(np.abs(outgoing)**2, axis=-1), axis=-1)*(k*k/(4*np.pi))**2
    assert np.isnan(actual[3, 4])
    expected[3, 4] = np.nan
    np.testing.assert_allclose(actual, expected, rtol=3e-5)

    clean_materials = {
        1: Material(1, phi, np.ones_like(phi), np.full_like(phi, polar), np.full_like(phi, azimuth),
                    energies=[energy], opt_constants={energy: optics}),
        2: Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=[energy], opt_constants={energy: [0.]*4}),
    }
    beam_model = Morphology(
        2, clean_materials, PhysSize=3., config={"Energies": [energy]}, backend_options=options,
    )
    wrong = beam_model.run(stdout=False, stderr=False).values[0]
    support = np.isfinite(actual)
    np.testing.assert_array_equal(support, np.isfinite(wrong))
    assert np.linalg.norm(actual[support] - wrong[support]) / np.linalg.norm(actual[support]) > 0.01


@pytest.mark.physics_validation
@pytest.mark.cpu
def test_five_rolls_match_lab_tensor_rotation():
    """A general complex tensor aliases under four rolls about a fixed q."""
    from scipy.spatial.transform import Rotation

    from NRSS.backends._cupy_energy_basis import _TENSOR_AXES
    from NRSS.backends._cupy_powder_shell import frame_components, rolled_powers, sphere_frame

    n, t, b, _ = sphere_frame(4)
    rng = np.random.default_rng(491)
    tensor = rng.normal(size=(len(n), 3, 3)) + 1j*rng.normal(size=(len(n), 3, 3))
    tensor = (tensor + tensor.transpose(0, 2, 1)) / 2
    six = np.stack([tensor[:, i, j] for i, j in _TENSOR_AXES])
    components = frame_components(six, n, t, b, np)
    x = 0.41
    cos, sin = np.sqrt(1 - x), np.sqrt(x)
    outgoing = cos*t + sin*n
    incident = np.stack((sin*t + cos*n, b), axis=-1)
    exact = np.zeros((2, len(n)))
    for phase in np.arange(64)*(2*np.pi/64):
        rotations = Rotation.from_rotvec(phase*n).as_matrix()
        lab = rotations @ tensor @ rotations.transpose(0, 2, 1)
        field = lab @ incident
        field -= outgoing[..., None] * np.sum(field*outgoing[..., None], axis=1)[:, None]
        exact += (np.abs(field)**2).sum(axis=1).T / 64
    five = rolled_powers(components, x, np)
    for rolls in (5, 8, 16, 64):
        np.testing.assert_allclose(rolled_powers(components, x, np, rolls=rolls, phase=0.23), exact, rtol=3e-14)
    np.testing.assert_allclose(five, exact, rtol=3e-14)
    assert np.linalg.norm(rolled_powers(components, x, np, rolls=4) - exact) / np.linalg.norm(exact) > 0.01


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_sphere_powder_point_and_incomplete_shells():
    """A scalar point gives P/S=cos^2(scattering angle) on full q shells."""
    model = _point_morphology("integrated", powder="3d", shape=(15, 19, 23),
                              powder_sphere_order=5, polarization_angle_deg=37.)
    polar = model.run(stdout=False, stderr=False)
    k = (2*np.pi/1239.84197) * polar.energy.values[:, None, None]
    chi = np.deg2rad(polar.chi.values[None, :, None] - 37.)
    scattering_cos = 1 - (polar.q.values/k)**2/2
    expected = (scattering_cos*np.cos(chi))**2 + np.sin(chi)**2
    live = np.isfinite(polar.values)
    assert (~live[..., 0]).all()
    assert live[..., 1:3].all()
    assert (~live[..., -1]).all()
    norm = polar.values[..., 1:2]
    np.testing.assert_allclose((polar.values/norm)[live], (expected / expected[..., 1:2])[live], rtol=7e-4)


@pytest.mark.physics_validation
@pytest.mark.cpu
def test_analytic_and_gram_contractions_preserve_complex_cross_terms():
    from NRSS.backends._cupy_powder_gram import analytic_powers, contract_grams, optical_grams
    from NRSS.backends._cupy_powder_shell import rolled_powers

    rng = np.random.default_rng(920)
    components = rng.normal(size=(6, 4, 17, 3)) + 1j*rng.normal(size=(6, 4, 17, 3))
    weights = rng.uniform(size=(4, 17))
    weights /= weights.sum(axis=1, keepdims=True)
    grams = optical_grams(components, weights, np)
    x = np.linspace(0., 1., 4)
    c = np.array([0.8+0.2j, .3-0.5j, -.9+0.4j])
    mixed = components @ c
    expected = (rolled_powers(mixed, x[:, None], np) * weights).sum(axis=-1)
    analytic = (analytic_powers(mixed, x[:, None], np) * weights).sum(axis=-1)
    reused, unstable = contract_grams(grams, c, x, np)
    assert not unstable.any()
    np.testing.assert_allclose(analytic, expected, rtol=2e-15)
    np.testing.assert_allclose(reused, expected, rtol=2e-15)
    diagonal = grams * np.eye(c.size)
    without_coherence, _ = contract_grams(diagonal, c, x, np)
    assert np.linalg.norm(without_coherence - expected) / np.linalg.norm(expected) > 0.05

    weak = np.zeros((6, 1, 1, 1), dtype=complex)
    weak[:2] = 1
    weak[0] += 1e-10
    weak_grams = optical_grams(weak, np.ones((1, 1)), np)
    _, unstable = contract_grams(weak_grams, np.ones(1), np.array([0.5]), np)
    assert unstable.all()
    assert 0.0 < analytic_powers(weak[..., 0], np.array([[0.5]]), np)[0, 0, 0] < 1e-19


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("interpolation", ["linear_intensity", "linear_amplitude"])
def test_3d_powder_reuse_at_public_result_boundary(interpolation):
    from NRSS.backends._cupy_powder_shell import SHELL_METHOD_KEY

    shape = (15, 21, 25)
    z, y, x = np.indices(shape, dtype=np.float32)
    phi = (0.72*np.exp(-((z-6)**2+(y-11)**2+(x-16)**2)/23)).astype(np.float32)
    s = np.full(shape, .79, dtype=np.float32)
    theta = .6 + .025*z + .019*y
    psi = .28 + .062*x
    energies = [282., 284.8, 287.]
    optics = {energy: [.002, .007+(energy-284.8)*.0004, .0012, .0031] for energy in energies}

    def result(method):
        material = Material(1, phi, s, theta, psi, energies=energies, opt_constants=optics)
        matrix = Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=energies,
                          opt_constants={energy: [0.]*4 for energy in energies})
        model = Morphology(
            2, {1: material, 2: matrix}, PhysSize=3.5, config={"Energies": energies},
            backend_options={"powder": "3d", "result_layout": "i_a", "q_max": .58,
                             "interpolation": interpolation, "powder_sphere_order": 5,
                             "result_q_grid_mode": "union", "result_chunk_size": 2},
        )
        model._backend_runtime_state[SHELL_METHOD_KEY] = method
        return model.run(stdout=False, stderr=False)

    ref = result("five_roll")
    for candidate in (result("analytic"), result("reuse"), result("auto")):
        np.testing.assert_array_equal(candidate.q, ref.q)
        np.testing.assert_array_equal(np.isfinite(candidate.I), np.isfinite(ref.I))
        np.testing.assert_allclose(candidate.I, ref.I, rtol=5e-6)
        np.testing.assert_allclose(candidate.A, ref.A, atol=5e-7)
    assert '"reused_grams":3' in candidate.attrs["ray_geometry"]


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(13, 17, 19), (14, 18, 20)])
def test_3d_automatic_reuse_handles_complementary_materials_near_match(monkeypatch, shape):
    import json

    from NRSS.backends._cupy_powder_shell import SHELL_METHOD_KEY, ShellPowderPlan

    rng = np.random.default_rng(97230)
    phi = (rng.integers(1, 127, size=shape)/128).astype(np.float32)
    energies = [280., 285., 292.]
    left = {e: [.002, .003]*2 for e in energies}
    right = {e: [.002 + gap/2, .003]*2 for e, gap in zip(energies, (1e-3, 1e-8, 0.))}
    materials = {
        1: Material(1, phi, SFieldMode.ISOTROPIC, energies=energies, opt_constants=left),
        2: Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=energies, opt_constants=right),
    }
    model = Morphology(2, materials, PhysSize=1.8, config={"Energies": energies},
                       backend_options=dict(powder="3d", interpolation="linear_amplitude",
                                            result_layout="i_a", q_max=.8, powder_sphere_order=8))
    actual = model.run(stdout=False, stderr=False)
    counts = json.loads(actual.attrs["ray_geometry"])["powder_3d_method_counts"]
    assert counts == {"reused_grams": 1, "analytic_weak_channel": 2}

    direct = ShellPowderPlan._direct_shells

    def precise(self, cp, basis, index, k, powers, **kwargs):
        return direct(self, cp, basis, index, k, powers, precise=True)

    monkeypatch.setattr(ShellPowderPlan, "_direct_shells", precise)
    model._backend_runtime_state[SHELL_METHOD_KEY] = "analytic"
    reference = model.run(stdout=False, stderr=False)
    np.testing.assert_array_equal(actual.q, reference.q)
    np.testing.assert_array_equal(np.isfinite(actual.I), np.isfinite(reference.I))
    np.testing.assert_allclose(actual.I, reference.I, rtol=5e-5, atol=1e-34)
    np.testing.assert_allclose(actual.A, reference.A, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(("powder", "shape"), (("2d", (1, 33, 49)), ("3d", (13, 17, 19))))
def test_powder_image_q_cutoff_selects_from_uncapped_image(powder, shape):
    products = []
    for limit in (None, .72):
        model = _point_morphology("detector", powder=powder, shape=shape, q_max=limit)
        try:
            products.append(model.run(stdout=False, stderr=False))
        finally:
            model.release_runtime()
    full, capped = products
    np.testing.assert_array_equal(capped.qx, full.qx)
    np.testing.assert_array_equal(capped.qy, full.qy)
    r = np.hypot(full.qx.values[None], full.qy.values[:, None])
    k = 2 * np.pi / (1239.84197 / full.energy.values[:, None, None])
    qz = -r**2 / (k + np.sqrt(np.maximum(k*k - r*r, 0.)))
    keep = np.hypot(r, qz) <= .72
    expected = np.where(keep, full.values, np.nan)
    assert np.any(np.isfinite(expected))
    np.testing.assert_array_equal(np.isfinite(capped), np.isfinite(expected))
    np.testing.assert_allclose(capped, expected, rtol=3e-6, atol=0.)


@pytest.mark.parametrize(("shape", "order", "fourier", "interpolation", "eligible"), [
    ((5, 7, 9), 16, "physical", "linear_intensity", True),
    ((5, 7, 9), 16, "physical", "linear_amplitude", True),
    ((5, 7, 9), 16, "physical", "nearest", False),
    ((5, 7, 8), 16, "physical", "linear_intensity", True),
    ((6, 8, 10), 16, "physical", "linear_intensity", True),
    ((6, 8, 10), 48, "physical", "linear_amplitude", True),
    ((6, 8, 10), 16, "physical", "nearest", False),
    ((6, 8, 10), 15, "physical", "linear_amplitude", False),
    ((6, 8, 10), 16, "legacy_igor", "linear_intensity", False),
    ((5, 7, 9), 15, "physical", "linear_intensity", False),
    ((5, 7, 9), 16, "legacy_igor", "linear_intensity", False),
])
def test_shell_gram_pairs_only_safe_signed_donors(shape, order, fourier, interpolation, eligible):
    from types import SimpleNamespace
    from NRSS.backends._cupy_powder_shell import ShellPowderPlan

    rays = SimpleNamespace(fft_shape=shape, fourier_order=fourier, interpolation=interpolation)
    shell = ShellPowderPlan(rays, None, None, None, (), 0., order, "reuse")
    assert shell.gram_antipodes is eligible


@pytest.mark.cpu
@pytest.mark.parametrize("shape", [(16, 18, 20), (15, 18, 21)])
@pytest.mark.parametrize("interpolation", ["linear_intensity", "linear_amplitude"])
def test_even_shell_has_paired_nonzero_donors(shape, interpolation):
    from NRSS.backends._cupy_powder_shell import _supported_radius, sphere_frame
    from NRSS.backends._cupy_rays import FourierRayPlan

    # Include Cartesian extrema since no Gauss node is exactly on the pole.
    pitch = 1.5
    cutoff = _supported_radius(shape, pitch)
    np.testing.assert_allclose(cutoff, np.pi / pitch * (1 - 2 / min(n for n in shape if n % 2 == 0)))
    directions = np.vstack((np.eye(3), sphere_frame(8)[0]))
    ray = FourierRayPlan(None, shape, pitch, interpolation, "physical", None, tuple(range(6)),
                         "single", (0., 1., 0.), omit_forward=interpolation == "linear_intensity")
    center = np.array(shape) // 2

    def donors(sign):
        points = sign * cutoff * directions
        tile = ray.tile_for_rays(points, points, np.ones(len(points), bool), None, np)
        assert not tile.reason.any()
        entries = {}
        for coords, weight in tile.corners(shape, np, interpolation):
            for j in np.flatnonzero(weight):
                k = sign * (coords[j] - center)
                assert np.all(np.abs(k) <= (np.array(shape) - 1) // 2)
                entries[(j, *k)] = weight[j]
        return entries

    forward, backward = donors(1), donors(-1)
    assert forward and forward.keys() == backward.keys()
    np.testing.assert_allclose(list(forward.values()), [backward[key] for key in forward],
                               rtol=2e-6, atol=2e-12)


@pytest.mark.cpu
def test_even_g48_preserves_budgeted_gram_blocks():
    from types import SimpleNamespace as NS
    from NRSS.backends._cupy_powder_shell import ShellPowderPlan

    # The full 4608 nodes select the planner. Only 2304 enter its scratch budget.
    xp = NS(cuda=NS(runtime=NS(memGetInfo=lambda: (4 * 2**30, 8 * 2**30))))
    rays = NS(fft_shape=(64, 64, 64), fourier_order="physical", interpolation="linear_intensity")
    shell = ShellPowderPlan(rays, None, np.arange(20), None, (range(4608),), 19., 48, "reuse")
    shells, directions = shell._gram_block_shape(xp, 4)
    assert shells > 4 and directions == 2304


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("interpolation", ["linear_intensity", "linear_amplitude"])
def test_even_gram_matches_full_sphere(interpolation, monkeypatch):
    import json
    from NRSS.backends._cupy_powder_shell import ShellPowderPlan

    shape = (14, 18, 20)
    z, y, x = np.indices(shape, dtype=np.float32)
    a = np.random.default_rng(5601).uniform(.1, .9, shape).astype(np.float32)
    energies = [280., 284.7, 285.2]
    calls = []
    blocks = ShellPowderPlan._blocks

    def trace(plan, xp, block_shape=None, *, half=False):
        if block_shape is not None:
            calls.append(half)
        else:
            assert not half
        yield from blocks(plan, xp, block_shape, half=half)

    monkeypatch.setattr(ShellPowderPlan, "_blocks", trace)

    def run(paired):
        calls.clear()
        mats = {
            1: Material(1, a, .3 + .45 * a, .25 + .03 * z, .1 + .02 * y + .1 * x,
                        energies=energies, opt_constants={e: [.005, .009 + (e - 285)*.0002, .002, .003]
                                                         for e in energies}),
            2: Material(2, 1-a, SFieldMode.ISOTROPIC, energies=energies,
                        opt_constants={e: [.0025, .004]*2 for e in energies}),
        }
        model = Morphology(2, mats, PhysSize=2., config={"Energies": energies},
                           backend_options=dict(powder="3d", powder_sphere_order=8,
                                                interpolation=interpolation, result_layout="i_para_i_perp"))
        try:
            result = model.run(stdout=False, stderr=False)
            assert calls and all(value == paired for value in calls)
            assert json.loads(result.attrs["ray_geometry"])["powder_3d_method_counts"] == {"reused_grams": 3}
            return result
        finally:
            model.release_runtime()

    candidate = run(True)
    monkeypatch.setattr(ShellPowderPlan, "gram_antipodes", property(lambda self: False))
    full = run(False)
    for name in ("energy", "q"):
        np.testing.assert_array_equal(candidate[name], full[name])
    for name in ("I_para", "I_perp"):
        got, expected = candidate[name].values, full[name].values
        assert np.isfinite(expected).any(axis=-1).all() and not np.isinf(got).any()
        np.testing.assert_array_equal(np.isfinite(got), np.isfinite(expected))
        peak = np.nanmax(np.abs(expected), axis=-1)
        assert np.all(peak > 0)
        assert np.all(np.nanmax(np.abs(got - expected), axis=-1) <= 2e-5 * peak)
    p, s = full.I_para.values, full.I_perp.values
    u, v = candidate.I_para.values, candidate.I_perp.values
    bright = p + s > 1e-6 * np.nanmax(p + s, axis=-1, keepdims=True)
    assert bright.any(axis=-1).all() and ((u + v)[bright] > 0).all()
    np.testing.assert_allclose((u - v)[bright] / (u + v)[bright], (p - s)[bright] / (p + s)[bright],
                               atol=4e-6, rtol=0)
