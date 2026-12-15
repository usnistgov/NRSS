"""Orientation moments and complex Born amplitudes for Q-native inputs."""

import numpy as np
import pytest

from NRSS import QField, SFieldMode
from NRSS.morphology import Material, Morphology
from tests.validation.lib.orientational_contrast import (
    UniaxialOpticalState, predict_uniaxial_material_response,
)


def _uniaxial_tensor(u):
    return (3 * np.einsum("...i,...j->...ij", u, u) - np.eye(3)) / 2


def _packed(tensor):
    return tuple(tensor[..., i, j] for i, j in ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2)))


def _directors(seed=92):
    rng = np.random.default_rng(seed)
    directors = rng.normal(size=(7, 3, 4, 5, 3))
    directors /= np.linalg.norm(directors, axis=-1, keepdims=True)
    weights = np.abs(directors[..., 1])
    fractions = directors[..., 0] ** 2
    weights[:, 0, 0, 0] = 0
    return directors, weights, fractions


@pytest.mark.parametrize("fraction_mode", ["omitted", "constant", "members"])
def test_streamed_weighted_moment(fraction_mode):
    directors, weights, f = _directors()
    factor = {"omitted": None, "constant": 0.31, "members": f}[fraction_mode]
    q = QField.from_directors(iter(directors), iter(weights), factor, optical_convention="population")
    aligned = weights * (1 if factor is None else factor)
    total = weights.sum(axis=0)
    total[total == 0] = 1
    moment = np.einsum("mzyx,mzyxij->zyxij", aligned, _uniaxial_tensor(directors)) / total[..., None, None]
    np.testing.assert_allclose(q.components, _packed(moment), atol=2e-15, rtol=0)
    np.testing.assert_allclose(q.f_A, aligned.sum(axis=0) / total, atol=2e-15, rtol=0)
    flipped = QField.from_directors(-directors, weights, factor)
    np.testing.assert_array_equal(q.components, flipped.components)
    if factor is not None:
        assert np.max(np.abs(moment * q.f_A[..., None, None] - moment)) > 0.02


def test_planar_negative_radial_isotropic_and_empty():
    u = np.broadcast_to(np.eye(3)[:, None, None, None], (3, 2, 3, 4, 3))
    planar = QField.from_directors(u[:2])
    np.testing.assert_array_equal(planar.components, _packed(np.broadcast_to(
        np.diag([0.25, 0.25, -0.5]), (2, 3, 4, 3, 3),
    )))
    negative_radial = QField.from_tensor(-0.5 * _uniaxial_tensor(u[2]), f_A=1)
    np.testing.assert_array_equal(negative_radial.components, planar.components)
    np.testing.assert_array_equal(QField.from_directors(u).components, 0)
    empty = QField.from_directors(np.full_like(u[0], np.nan), f_A=0)
    np.testing.assert_array_equal(empty.components, 0)
    np.testing.assert_array_equal(empty.f_A, 0)


@pytest.mark.parametrize("damage", ["asymmetry", "trace", "nonfinite", "range", "population", "units"])
def test_reject_invalid_q_tensor(damage):
    tensor = np.zeros((2, 3, 4, 3, 3))
    options = {}
    if damage == "asymmetry":
        tensor[..., 0, 1] = 0.1
    elif damage == "trace":
        tensor[..., 2, 2] = 0.01
    elif damage == "nonfinite":
        tensor[..., 1, 1] = np.nan
    elif damage == "range":
        tensor[..., 0, 0], tensor[..., 1, 1] = -0.6, 0.6
    elif damage == "population":
        tensor[..., 0, 0], tensor[..., 1, 1] = -0.4, 0.4
        options.update(f_A=0.5, optical_convention="population")
    else:
        options.update(units="nm")
    with pytest.raises(ValueError):
        QField.from_tensor(tensor, **options)


def test_director_rejections():
    invalid = np.zeros((2, 3, 4, 3))
    with pytest.raises(ValueError, match="unit"):
        QField.from_directors(invalid)
    with pytest.raises(ValueError, match="nonnegative"):
        QField.from_directors(invalid, weights=-1)
    with pytest.raises(ValueError, match="count"):
        QField.from_directors([invalid, invalid], weights=[0])
    with pytest.raises(ValueError, match="count"):
        QField.from_directors([invalid], weights=[0, 0])
    with pytest.raises(ValueError, match="explicit f_A"):
        QField.from_tensor(np.zeros((2, 3, 4, 3, 3)), optical_convention="population")


def test_material_conflicts_and_transaction():
    phi = np.ones((2, 3, 4), dtype=np.float32)
    q = QField.from_tensor(*(np.zeros_like(phi) for _ in range(5)))
    for kwargs in ({"S": SFieldMode.ISOTROPIC}, {"name": "vacuum"}, {"psi": phi}):
        with pytest.raises(ValueError, match="mutually exclusive"):
            Material(Vfrac=phi, Q=q, **kwargs)
    mat = Material(Vfrac=phi, Q=q)
    with pytest.raises(ValueError, match="mutually exclusive"):
        mat.S = phi
    for ownership in ("borrow", "copy"):
        morph = Morphology(1, materials={1: mat}, PhysSize=1, ownership_policy=ownership, input_policy="strict", create_cy_object=False)
        assert (morph.materials[1].Q is q) == (ownership == "borrow")
        morph.check_materials()
        invalid = q.copy()
        invalid.components[0][0, 0, 0] = 1.5
        old = morph.materials[1].Q
        with pytest.raises(ValueError, match="physical range"):
            morph.update_Q(1, invalid)
        assert morph.materials[1].Q is old


@pytest.mark.gpu
def test_q_device_field_ownership():
    cp = pytest.importorskip("cupy")
    from NRSS.backends import get_backend_info
    if not get_backend_info("cupy-rsoxs").available:
        pytest.skip("Requires a CUDA device.")
    directors, weights, fractions = _directors()
    q = QField.from_directors(cp.asarray(directors), cp.asarray(weights), cp.asarray(fractions))
    host = QField.from_directors(directors, weights, fractions)
    for a, b in zip(q.components, host.components):
        np.testing.assert_allclose(cp.asnumpy(a), b, atol=1e-14, rtol=0)
    phi = np.ones(q.shape, np.float32)
    with pytest.raises(TypeError, match="strict"):
        Morphology(1, {1: Material(Vfrac=phi, Q=q)}, PhysSize=1, resident_mode="device", input_policy="strict")
    morph = Morphology(1, {1: Material(Vfrac=phi, Q=q)}, PhysSize=1, resident_mode="device", ownership_policy="copy", create_cy_object=False)
    assert isinstance(morph.materials[1].Vfrac, cp.ndarray)
    assert morph.materials[1].Q.components[0] is not q.components[0]
    morph.check_materials()


def test_contrast_helper_matches_population_susceptibility():
    n_e, n_o = 0.95 + 0.07j, 0.985 + 0.013j
    theta, psi, s = 0.65, -0.3, 0.36
    state = UniaxialOpticalState(1-n_e.real, n_e.imag, 1-n_o.real, n_o.imag, theta, psi, s)
    e = np.array([0.6, 0.8, 0.0])
    u = np.array([np.sin(theta)*np.cos(psi), np.sin(theta)*np.sin(psi), np.cos(theta)])
    chi = (1-s) * (((n_e+2*n_o)/3)**2-1) * np.eye(3)
    chi += s * ((n_o**2-1)*np.eye(3) + (n_e**2-n_o**2)*np.outer(u, u))
    predicted = predict_uniaxial_material_response(state, incident_polarization_xyz=e)
    np.testing.assert_allclose(predicted.induced_polarization_xyz, chi @ e, atol=1e-15)
    assert predicted.induced_polarization_xyz[0].imag > 0
    suppressed = predict_uniaxial_material_response(
        UniaxialOpticalState(0.02, 0.01, 0.02, 0.01, S=s),
        incident_polarization_xyz=e, far_field_direction_xyz=e,
    )
    assert suppressed.far_field_contrast_sq < 1e-30


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["ensemble", "scalar_population", "field_population"])
def test_q_compact_complex_amplitudes(nrss_path, monkeypatch, mode):
    cp = pytest.importorskip("cupy")
    from NRSS.backends import _cupy_energy_basis as compact

    shape = (7, 13, 17)
    z, y, x = np.indices(shape) / np.array(shape)[:, None, None, None]
    phi = (0.37 + 0.15 * np.sin(7*x + 3*y + z)).astype(np.float32)
    directors = np.stack([np.cos(4*x), np.sin(4*x) * np.cos(3*y), np.sin(4*x) * np.sin(3*y)], axis=-1)
    f = (0.3 + 0.25*x) if mode == "field_population" else 0.7
    tensor = _uniaxial_tensor(directors) * np.asarray(f)[..., None, None]
    fields = tuple(a.astype(np.float32) for a in _packed(tensor))
    q = QField.from_tensor(*fields, f_A=None if mode == "ensemble" else f,
                           optical_convention="ensemble" if mode == "ensemble" else "population")
    energies = [282., 286., 285.]
    n = [(0.991+0.012j, 0.96+0.007j), (0.98+0.06j, 0.93+0.04j), (0.95+0.015j, 0.95+0.015j)]
    oc = {energy: [1-ne.real, ne.imag, 1-no.real, no.imag] for energy, (ne, no) in zip(energies, n)}
    morph = Morphology(
        2, {1: Material(1, phi, Q=q, opt_constants=oc), 2: Material(2, 1-phi, name="vacuum", energies=energies)},
        PhysSize=2.0, create_cy_object=False, backend=nrss_path.backend,
        backend_options={"energy_progress_bar": False}, ownership_policy="borrow",
    )
    morph.EAngleRotation = [0, 30, 60]
    morph._set_private_backend_timing_segments(("energy",))
    build = compact.build_energy_basis
    captures = []

    def capture(*args, **kwargs):
        basis = build(*args, **kwargs)
        indices = cp.asnumpy(basis.indices)
        indices = indices[indices != np.ravel_multi_index(tuple(m//2 for m in shape), shape)][::9]
        mixed = cp.stack([compact.mix_endpoint_tensor(cp, basis, i, cp.asarray(indices)) for i in range(3)])
        captures.append((indices, basis.components, cp.asnumpy(mixed)))
        return basis

    with monkeypatch.context() as patch:
        patch.setattr(compact, "build_energy_basis", capture)
        result = morph.run(stdout=False, validate=True, return_xarray=False).to_backend_array()
    assert len(captures) == 1
    indices, components, mixed = captures[0]
    oracle = []
    for ne, no in n:
        mean = (ne + 2*no) / 3
        scalar = (ne**2 + 2*no**2)/3 - 1 if mode == "ensemble" else mean**2 - 1 + f*2/9*(ne-no)**2
        chi = phi[..., None, None] * (
            np.asarray(scalar)[..., None, None] * np.eye(3) + 2/3*(ne**2 - no**2)*tensor
        )
        terms = []
        for j in components:
            i, k = ((0,0), (0,1), (0,2), (1,1), (1,2))[j]
            terms.append(np.fft.fftshift(np.fft.fftn(chi[..., i, k])).ravel()[indices])
        oracle.append(terms)
    np.testing.assert_allclose(mixed, oracle, atol=1.5e-5, rtol=1e-5)
    report = morph.backend_timings["execution"]
    assert report["basis_builds"] == 1
    assert report["fft_count"] == 2 + len(components) + (mode == "field_population")
    before = result.copy()
    replacement = QField.from_tensor(*(np.zeros(shape, np.float32) for _ in range(5)),
                                     f_A=q.f_A, optical_convention=q.optical_convention)
    assert morph.simulated
    morph.update_Q(1, replacement)
    assert not morph.simulated
    changed = morph.run(stdout=False, return_xarray=False).to_backend_array()
    assert np.nanmax(np.abs(changed - before)) > 0.05 * np.nanmax(before)
    np.testing.assert_array_equal(result, before)


@pytest.mark.gpu
@pytest.mark.parametrize("windowed", [False, True])
def test_q_virtual_fill_scalar_fraction(nrss_path, windowed):
    from tests.validation.lib.virtual_z_padding import xy_hann_reference

    shape = (5, 11, 13)
    target = (7, 15, 17)
    phi = np.full(shape, 0.7, np.float32)
    f = 0.4
    qxx = np.sin(np.arange(phi.size).reshape(shape) / 41).astype("f4") * f * 0.4
    zeros = np.zeros_like(phi)
    opt = {284.8: [0.011, 0.009, 0.004, 0.008]}

    def run(fields, fraction, q, options):
        morph = Morphology(
            2, {1: Material(1, fraction, Q=QField.from_tensor(*fields, f_A=q, optical_convention="population"),
                            opt_constants=opt),
                2: Material(2, 1-fraction, name="vacuum", energies=list(opt))},
            PhysSize=2, backend=nrss_path.backend, backend_options=options,
        )
        if windowed and options:
            morph.WindowingType = 1
        elif windowed:
            xy_hann_reference(morph)
        morph.EAngleRotation = [0, 22, 44]
        return morph.run(stdout=False, validate=True)

    fields = (qxx, -qxx, zeros, zeros, zeros)
    virtual = run(fields, phi, f, {"virtual_3d_pad_to": target, "virtual_pad_material": 1})
    pad = tuple(((after-before)//2, (after-before+1)//2) for before, after in zip(shape, target))
    explicit = run(tuple(np.pad(x, pad) for x in fields), np.pad(phi, pad, constant_values=1),
                   np.pad(np.full(shape, f, np.float32), pad), {})
    np.testing.assert_array_equal(virtual.qx, explicit.qx)
    np.testing.assert_array_equal(virtual.qy, explicit.qy)
    np.testing.assert_array_equal(np.isfinite(virtual), np.isfinite(explicit))
    actual = virtual.values[np.isfinite(virtual.values)]
    expected = explicit.values[np.isfinite(explicit.values)]
    assert np.linalg.norm(actual - expected) < 2e-5 * np.linalg.norm(expected)
    assert np.max(abs(actual - expected)) < 2e-5 * np.max(abs(expected))


@pytest.mark.gpu
def test_q_optical_edit_activates_pruned_rows(nrss_path):
    shape = (4, 10, 12)
    coords = np.indices(shape, dtype=np.float32)
    phi = coords[2] / shape[2]
    zero = np.zeros_like(phi)
    q = QField.from_tensor(zero + 0.4, zero - 0.2, zero, zero, zero,
                           f_A=zero + 0.4, optical_convention="population")
    e = 284.8
    oc = {e: [0.02, 0.01, 0.02, 0.01]}
    morph = Morphology(
        2, {1: Material(1, phi, Q=q, opt_constants=oc), 2: Material(2, 1-phi, name="vacuum", energies=[e])},
        PhysSize=2.0, backend=nrss_path.backend,
    )
    morph.EAngleRotation = [0, 15, 45]
    morph._set_private_backend_timing_segments(("energy",))
    first = morph.run(stdout=False, validate=True)
    assert morph.backend_timings["execution"]["fft_count"] == 2
    assert [p.field_name for p in morph.last_runtime_staging_report] == ["Vfrac", "Vfrac"]

    morph.invalidate_runtime()
    morph.materials[1].opt_constants = {e: [0.014, 0.012, 0.02, 0.01]}
    second = morph.run(stdout=False, validate=True)
    assert morph.backend_timings["execution"]["fft_count"] == 8
    assert np.nanmax(abs(second.values-first.values)) > 0.1 * np.nanmax(first.values)
    morph.invalidate_runtime()
    morph.materials[1].opt_constants = oc
    np.testing.assert_array_equal(morph.run(stdout=False).values, first.values)
