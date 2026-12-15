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


def _point_morphology(layout, *, powder="2d", **options):
    energy = [284.8, 287.0]
    fraction = np.zeros((1, 33, 49), dtype=np.float32)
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
    """A scalar point gives I/I(0)=1-(q_perp/k)^2 cos^2(chi-E)."""
    options = {"polarization_angle_deg": 37., "powder_azimuth_samples": 256, "q_max": 0.7}
    polar = _point_morphology("integrated", **options).run(stdout=False, stderr=False)
    k = (2 * np.pi / 1239.84197) * polar.energy.values[:, None, None]
    theta = np.deg2rad(polar.chi.values[None, :, None] - 37.)
    expected = 1 - (polar.q.values / k)**2 * np.cos(theta)**2
    expected = np.broadcast_to(expected, polar.shape)
    values = polar.values
    live = np.isfinite(values)
    reference = values[..., :1]
    assert live.all()
    np.testing.assert_allclose((values / reference)[live], expected[live], rtol=5e-4)

    sectors = _point_morphology("i_para_i_perp", **options).run(stdout=False, stderr=False)
    combined = _point_morphology("i_a", **options).run(stdout=False, stderr=False)
    a = (sectors.I_para - sectors.I_perp) / (sectors.I_para + sectors.I_perp)
    np.testing.assert_allclose(combined.A, a, atol=2e-15)
    np.testing.assert_allclose(combined.I, polar.mean("chi"), rtol=2e-15)
    image = _point_morphology("detector", **options).run(stdout=False, stderr=False)
    np.testing.assert_allclose(image.sel(qy=0., qx=0.), reference[:, 0, 0], rtol=2e-7)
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
