"""Maintained CPU tests for the proposed NRSS API. Adapt import/plumbing only.
Keep these independent analytical assertions in tests/validation. No SCFT install.
"""
import numpy as np
from NRSS.radial import RadialMorphology
if __package__:
    from . import _radial_truth as ref
else:
    import _radial_truth as ref


def form(data, vectors, energies):
    r = RadialMorphology.from_radial_v1(data, optics=ref.optics(), copy=False)
    return np.asarray(r.form_tensor(q_xyz_nm_inv=vectors, energy_eV=energies))


def test_radial_sphere_forward_first_zero_and_matching_matrix():
    root = 4.493409457909064  # first positive zero of j1
    q = np.array([0., 1e-9, .04, root/ref.RS, .48])
    xyz = np.column_stack((0*q, q, 0*q))
    F = form(ref.profile(homogeneous=True), xyz, [284.8])
    assert F.shape == (1, 1, q.size, 3, 3)
    assert F.dtype == np.complex128
    ref0 = (ref.CORE[0]**2-ref.HOST[0]**2)*4*np.pi*ref.RS**3/3
    np.testing.assert_allclose(F[0,0,0], ref0*np.eye(3), rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(F[0,0,1], F[0,0,0], rtol=2e-11, atol=2e-11)
    assert np.max(np.abs(F[0,0,3])) < 1e-11*abs(ref0)
    assert F[0,0,4,1,1].real * ref0.real < 0
    null = form(ref.profile(matched=True), xyz, [284.8])
    assert np.all(np.isfinite(null)) and np.max(abs(null)) < 1e-13


def test_radial_core_shell_matrix_signed_qrr_absolute_tensor_and_polarization():
    q,h = ref.panel_rays(284.8)
    off = np.array([[0,0,0],[.002,0.,.7],[-.12,.18,.31],[.12,-.18,-.31]])
    xyz = np.concatenate((q.reshape(-1,3),off))
    for order in (0., 1., -.5, -.25, .2):
        f = form(ref.profile(order=order), xyz, ref.ENERGIES)
        expected = np.stack([ref.tensor(e,xyz,order=order) for e in ref.ENERGIES])
        assert f.shape == (1,4,len(xyz),3,3)
        np.testing.assert_allclose(f[0], expected, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(f[0,:,-1], f[0,:,-2], rtol=1e-12, atol=1e-12)
        v = f[0,1,:q.size//3,:,0].reshape(h.shape)
        v = v - h*np.sum(v*h, axis=-1, keepdims=True)
        I = (2*np.pi*284.8/ref.HC)**4/(4*np.pi)**2*np.sum(abs(v)**2,axis=-1)
        p,s = ref.amplitude(284.8,np.linalg.norm(q,axis=-1),order=order)
        chi = np.arctan2(q[...,1],q[...,0])
        np.testing.assert_allclose(I,abs(p*np.cos(chi))**2+abs(s*np.sin(chi))**2,
                                   rtol=2e-10,atol=2e-10)


def _euler_shell(energy, q, theta, order, psi=0.):
    q_norm = np.linalg.norm(q, axis=-1)
    core, _ = ref.moments(q_norm, ref.RC)
    particle, _ = ref.moments(q_norm, ref.RS)
    e, o, c, h = [np.interp(energy, ref.CAL, col)
                  for col in (ref.EXTRA, ref.ORD, ref.CORE, ref.HOST)]
    director = np.array([np.sin(theta)*np.cos(psi), np.sin(theta)*np.sin(psi), np.cos(theta)])
    along = np.outer(director, director)
    identity = np.eye(3)
    aligned = e**2 * along + o**2 * (identity - along)
    planar = o**2 * along + (e**2 + o**2)/2 * (identity - along)
    fraction = order if order >= 0 else -2*order
    shell = (1 - fraction)*((e+2*o)/3)**2 * identity + fraction*(aligned if order >= 0 else planar)
    return ((c**2 - h**2) * core[..., None, None] * identity
            + (particle - core)[..., None, None] * (shell - h**2 * identity))


def test_fixed_euler_shell_and_forward_anisotropy():
    vectors = np.array([[0., 0., 0.], [.03, -.08, .19], [.19, -.08, .03]])
    for theta, psi, order in ((.61, 0., .73), (.45, -.24, -.5), (.5, 0., 0.)):
        euler = dict(theta=theta, S=order, material_ids=("shell",))
        if psi:
            euler["psi"] = psi
        radial = RadialMorphology.from_radial_v1(ref.profile(order=0.), optics=ref.optics(), euler_order=euler)
        restored = RadialMorphology.from_radial_v1(radial.to_radial_v1(), optics=ref.optics())
        expected = np.stack([_euler_shell(e, vectors, theta, order, psi) for e in ref.ENERGIES])
        f = restored.case("test").form_tensor(energy_eV=ref.ENERGIES, q_xyz_nm_inv=vectors)
        np.testing.assert_allclose(f[0], expected, rtol=2e-10, atol=2e-10)
        np.testing.assert_array_equal(f[0, :, 1], f[0, :, 2])
        if order:
            assert abs(f[0, 0, 0, 0, 2]) > 1.


def test_fixed_euler_on_core_and_conflicting_radial_order():
    import pytest

    payload = ref.profile(homogeneous=True)
    payload["r_nm"] = np.array([ref.RS])
    payload["phi"] = np.ascontiguousarray(payload["phi"][..., :1])
    payload["Qrr"] = np.ascontiguousarray(payload["Qrr"][..., :1])
    optics = ref.optics()
    optics["core"] = optics["shell"]
    q = np.array([[0., 0., 0.], [.05, -.08, .04]])
    radial = RadialMorphology.from_radial_v1(payload, optics=optics,
                                           euler_order=dict(theta=0., S=1., material_ids=("core",)))
    actual = radial.form_tensor(energy_eV=[284.8], q_xyz_nm_inv=q)[0, 0]
    volume, _ = ref.moments(np.linalg.norm(q, axis=1), ref.RS)
    expected = np.diag(np.array([ref.ORD[0], ref.ORD[0], ref.EXTRA[0]])**2 - ref.HOST[0]**2)
    np.testing.assert_allclose(actual, volume[:, None, None] * expected, rtol=2e-10, atol=2e-10)
    with pytest.raises(ValueError, match="same material"):
        RadialMorphology.from_radial_v1(ref.profile(), euler_order=dict(theta=.45, S=.21))
    with pytest.raises(ValueError, match="lie in"):
        RadialMorphology.from_radial_v1(payload, euler_order=dict(theta=.45, S=1.1))


def test_fixed_euler_detector_projects_lab_field_and_replays():
    from NRSS import structure as sf

    theta, order = .61, .73
    energy = 284.8
    options = dict(detector=dict(ref.PANEL))
    radial = RadialMorphology.from_radial_v1(ref.profile(order=0.), optics=ref.optics(),
                                           euler_order=dict(theta=theta, S=order, material_ids=("shell",)),
                                           config={"Energies": [energy]}, backend_options=options)
    q, h = ref.panel_rays(energy)
    k = 2*np.pi*energy/ref.HC
    f = _euler_shell(energy, q, theta, order)[..., 0]
    projected = f - h*np.sum(f*h, axis=-1, keepdims=True)
    expected = sf.from_coordinates(xyz_nm=ref.XYZ)
    phase = np.exp(-1j * (q @ ref.XYZ.T))
    power = (k*k/(4*np.pi))**2 * np.sum(abs(projected)**2, axis=-1)
    power *= abs(phase.sum(axis=-1))**2 / len(ref.XYZ)
    power[~np.any(q, axis=-1)] = np.nan
    with sf.prepare(radial, host="exterior") as prepared:
        np.testing.assert_allclose(prepared.apply(expected).values[0], power, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(radial.run(factor=expected).values[0], power, rtol=2e-10, atol=2e-10)


def test_fixed_euler_bare_and_packed_spin_against_rotated_lab_field():
    from scipy.spatial.transform import Rotation
    from NRSS import structure as sf

    energy, theta, order = 284.8, .61, .73
    options = dict(detector=dict(ref.PANEL), powder="2d", powder_azimuth_samples=96)
    radial = RadialMorphology.from_radial_v1(ref.profile(order=0.), optics=ref.optics(),
                                           euler_order=dict(theta=theta, S=order, material_ids=("shell",)),
                                           config={"Energies": [energy, energy]}, backend_options=options)
    q, h = ref.panel_rays(energy)
    q, h = q.reshape(-1,3), h.reshape(-1,3)
    k = 2*np.pi*energy/ref.HC
    rotations = Rotation.from_euler("z", (np.arange(192)*2*np.pi/192)[:, None]).as_matrix()
    signed = q @ rotations
    out = h @ rotations
    e = rotations[:,0,:]
    f = np.einsum("rpij,rj->rpi", _euler_shell(energy, signed, theta, order), e)
    f -= out*(f*out).sum(axis=-1, keepdims=True)
    powers = (k*k/(4*np.pi))**2 * np.sum(abs(f)**2,axis=-1)
    phase = abs(np.exp(-1j*(signed @ ref.XYZ.T)).sum(axis=-1))**2/len(ref.XYZ)
    model = sf.from_coordinates(xyz_nm=ref.XYZ)
    for measured, expected in ((radial.run(), powers.mean(0)),
                               (radial.run(factor=model), (powers*phase).mean(0))):
        expected[~np.any(q, axis=1)] = np.nan
        np.testing.assert_array_equal(measured.energy, [energy, energy])
        np.testing.assert_allclose(measured.values[0].ravel(), expected, rtol=2e-10, atol=2e-10)
