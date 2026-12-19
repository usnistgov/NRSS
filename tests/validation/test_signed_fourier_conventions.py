"""Direct signed complex Fourier and detector controls for the Euler solver."""

import itertools

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.backends._cupy_energy_basis import _native_indices
from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime
from NRSS.morphology import Material, Morphology


@pytest.mark.parametrize("shape", ((1, 5, 6), (6, 7, 8), (7, 8, 9)))
@pytest.mark.parametrize("order,sign", (("physical", 1), ("legacy_igor", -1)))
def test_half_spectrum_matches_literal_three_axis_complex_sum(shape, order, sign):
    zyx = np.array(list(itertools.product(*(range(n) for n in shape))))
    signed = zyx - np.asarray(shape) // 2
    points = tuple(min(n - 1, n // 2 + 1) for n in shape)
    fields = np.zeros((2, *shape), dtype=np.float32)
    fields[(0, *points)] = 1
    fields[1, 0, 2, 1] = 0.72
    fields[1, 0, 1, 3] = 0.39
    optical = np.array([0.22 + 0.93j, 1.17 - 0.57j])
    native, conjugate = _native_indices(
        CupyRsoxsBackendRuntime(), np, shape, np.arange(len(zyx)), True, order,
    )
    half = np.fft.rfftn(fields, axes=(1, 2, 3)).reshape(2, -1)
    sampled = half[:, native]
    mixed = optical @ np.where(conjugate, sampled.conj(), sampled)
    samples = np.exp(-2j * np.pi * sign * ((signed / shape) @ zyx.T))
    exact = samples @ (optical @ fields.reshape(2, -1))
    np.testing.assert_allclose(mixed, exact, atol=3e-7, rtol=0)
    if shape[0] > 1:
        for axes in ((-1, 1, 1), (1, -1, 1), (1, 1, -1)):
            wrong = np.exp(-2j * np.pi * sign * ((signed * axes / shape) @ zyx.T))
            assert np.max(np.abs(wrong @ (optical @ fields.reshape(2, -1)) - exact)) > 0.5
    wrong = optical @ sampled
    wrong[conjugate] = wrong[conjugate].conj()
    assert np.max(np.abs(wrong - exact)) > 0.5


ENERGY = 289.0
SPACING = 3.2
OPTICS = ((0.0054, 0.0012), (0.0021, 0.004))
SITES = ((1, 6, 3), (5, 3, 10), (3, 8, 7))
MATERIAL_IDS = (0, 1, 0)
PIXELS = ((-3, 2), (-1, -3), (2, 3), (3, -2), (0, 4), (-4, 0))


def exact_panel_samples(shape, sites, order, projection):
    k = 2 * np.pi * ENERGY / 1239.84197
    dq = 2 * np.pi / (np.asarray(shape) * SPACING)
    chi = np.array([(1 - de + 1j * beta)**2 - 1 for de, beta in OPTICS])[list(MATERIAL_IDS)]
    sign = 1 if order == "physical" else -1
    values = []
    for y, x in PIXELS:
        qy, qx = np.array([y, x]) * dq[1:]
        qz = np.sqrt(k*k - qx*qx - qy*qy) - k
        lower = int(np.floor(qz / dq[0]))
        fraction = qz / dq[0] - lower
        value = 0.
        for endpoint, weight in ((lower, 1 - fraction), (lower + 1, fraction)):
            gz = endpoint * dq[0]
            q = np.array((gz, qy, qx))
            amp = np.sum(chi * np.exp(-1j * sign * SPACING * (np.asarray(sites) @ q))) / (4*np.pi)
            outgoing_z = k + (gz if projection == "legacy_endpoint" else qz)
            dipole = (k*k - qx*qx)**2 + (qx*qy)**2 + (qx*outgoing_z)**2
            value += weight * abs(amp)**2 * dipole
        values.append(value)
    return np.asarray(values)


def run_sites(order, projection, padding=None, *, crop=None, angles=None):
    occupied = (7, 13, 17)
    logical = occupied if padding is None else padding
    offset = (np.asarray(logical) - occupied) // 2
    options = {
        "fourier_order": order, "chi_convention": "centered",
        "rotation_convention": "reciprocal", "projection_convention": projection,
    }
    if padding is not None:
        options["virtual_3d_pad_to"] = padding
    if crop is not None:
        options["q_max"] = crop
    fields = np.zeros((3, *occupied), dtype=np.float32)
    for point, material_id in zip(SITES, MATERIAL_IDS):
        fields[(material_id, *point)] = 1
    fields[2] = 1 - fields[0] - fields[1]
    materials = {
        i + 1: Material(i + 1, Vfrac=fields[i], S=SFieldMode.ISOTROPIC, energies=[ENERGY],
                        opt_constants={ENERGY: [*optics, *optics]})
        for i, optics in enumerate((*OPTICS, (0., 0.)))
    }
    config = {} if angles is None else {"EAngleRotation": angles, "RotMask": 1}
    morph = Morphology(3, materials=materials, PhysSize=SPACING, backend_options=options, config=config)
    try:
        panel = morph.run(stdout=False, stderr=False)
    finally:
        morph.release_runtime()
    return panel, logical, np.asarray(SITES) + offset


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("padding", (None, (15, 19, 22)), ids=("explicit", "virtual_xyz"))
@pytest.mark.parametrize("order", ("physical", "legacy_igor"))
@pytest.mark.parametrize("projection", ("physical", "legacy_endpoint"))
def test_three_sites_signed_pixels_match_literal_complex_projection(order, projection, padding):
    panel, shape, sites = run_sites(order, projection, padding)
    indices = np.asarray(PIXELS) + np.asarray(shape[1:]) // 2
    observed = panel.values[0][tuple(indices.T)]
    exact = exact_panel_samples(shape, sites, order, projection)
    mirrored = "legacy_igor" if order == "physical" else "physical"
    wrong = exact_panel_samples(shape, sites, mirrored, projection)
    assert panel.attrs["fourier_order"] == order
    assert panel.attrs["projection_convention"] == projection
    np.testing.assert_allclose(observed, exact, rtol=8e-5, atol=1e-12)
    assert np.max(np.abs(observed - wrong)) > 0.10 * np.max(exact)
    print(order, shape, "relative residual", np.linalg.norm(observed-exact) / np.linalg.norm(exact))
