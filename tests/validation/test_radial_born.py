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
