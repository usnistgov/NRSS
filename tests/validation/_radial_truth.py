"""Independent analytical test inputs. Synthetic indices only. Lengths in nm.

No imports from NRSS, its radial solver, or any of their helpers. The first
energy and fully radial case also match the isotropic-core CD22 optical model.
"""
import numpy as np
from scipy.special import j0, sici, spherical_jn

HC = 1239.84197
RC, RS = 11., 16.
CAL = np.array([284.8, 290.0])
ENERGIES = np.array([290., 284.8, 285.4, 290.])
Q = np.array([0., 1e-9, .004, .063, .178, .29, .414, .655, 1.04, 1.37])
HOST = np.array([.997+.00030j, .9963+.0025j])
CORE = np.array([np.sqrt(((.989+.004j)**2+2*(.996+.0015j)**2)/3), .9921+.0013j])
EXTRA = np.array([.991+.001j, .998+.0061j])
ORD = np.array([.995+.002j, .989+.001j])
# Distinct, non-overlapping sites with unequal z. Cartesian axes are XYZ.
XYZ = np.array([[0.,0.,0.],[52.,8.,24.],[-14.,41.,-31.]])
PANEL = dict(kind="physical", pointing="fixed", distance_mm=100.,
             shape_yx=(7,9), pitch_mm=(7.,6.), center_px=(4.,3.), pixel_counts=False)


def optics():
    return {label: dict(energy_eV=CAL.copy(), n_e=e.copy(), n_o=o.copy())
            for label, e, o in (("core", CORE, CORE), ("shell", EXTRA, ORD),
                                ("matrix", HOST, HOST))}


def profile(order=1., homogeneous=False, matched=False):
    """Two shell endpoints. Uniform extensions supply the core and matrix."""
    labels = ("matrix", "core", "shell")
    ext = np.array([[1., 0., 0.]])
    core = ext.copy() if matched else np.array([[0., 1., 0.]])
    shell = core if homogeneous or matched else np.array([[0., 0., 1.]])
    frac = np.repeat(shell[..., None], 2, axis=2)
    qrr = np.zeros_like(frac)
    if not homogeneous and not matched:
        qrr[0, 2, :] = order
    return dict(schema="radial-morph/1", case_ids=("test",), material_ids=labels,
                r_nm=np.array([RC, RS]), phi=frac, Qrr=qrr, core_phi=core,
                exterior_phi=ext, density_mode="volume_fraction")


def moments(q, radius):
    """Closed integrals of 4 pi r² times j0 and j2, with small-argument series."""
    u = np.asarray(q, dtype=float)*radius
    x = np.where(np.abs(u)<.5, 1., u)
    w0 = spherical_jn(1,x)/x
    w2 = (3*sici(x)[0] + x*np.cos(x) - 4*np.sin(x))/x**3
    def series(ell):
        z = np.where(np.abs(u)<.5, u, 0.)
        term = z**ell / (1 if ell == 0 else 15)
        value = term/(ell+3)
        for m in range(1, 10):
            term = -term*z*z/(2*m*(2*ell+2*m+1))
            value += term/(ell+2*m+3)
        return value
    return tuple(4*np.pi*radius**3*np.where(np.abs(u)<.5, series(l), v)
                 for l,v in ((0,w0),(2,w2)))


def coeff(energy, q, order=1., homogeneous=False, matched=False):
    """Return A0 and A2 of F = A0 I + A2 (3 qhat qhat - I)/2 in nm³."""
    e,o,c,h = [np.interp(energy,CAL,x) for x in (EXTRA,ORD,CORE,HOST)]
    a0,a2 = moments(q,RC)
    b0,b2 = moments(q,RS)
    if matched:
        return 0j*b0, 0j*b0
    if homogeneous:
        return (c-h)*(c+h)*b0, 0j*b0
    # Use the explicit two-population mixture, independent of the implementation.
    mean = (e+2*o)/3
    mix = order if order >= 0 else -2*order
    radial = (e**2 if order >= 0 else o**2)
    transverse = (o**2 if order >= 0 else (e**2+o**2)/2)
    scalar = (1-mix)*mean**2 + mix*(radial+2*transverse)/3 - h**2
    angular = 2*mix*(radial-transverse)/3
    return (c**2-h**2)*a0 + scalar*(b0-a0), -angular*(b2-a2)


def tensor(energy, qxyz, **kwargs):
    qxyz = np.asarray(qxyz)
    q = np.linalg.norm(qxyz,axis=-1)
    u = qxyz/np.where(q==0,1.,q)[...,None]
    a,b = coeff(energy,q,**kwargs)
    I = np.eye(3)
    return a[...,None,None]*I + b[...,None,None]*(3*u[..., :,None]*u[...,None,:]-I)/2


def amplitude(energy, q, **kwargs):
    """Independent meridional projection onto outgoing p and s."""
    k = 2*np.pi*energy/HC
    mu = 1 - (q/k)**2/2
    st = q/k*np.sqrt(1-(q/(2*k))**2)
    vec = k*np.stack((st,0*q,-.5*(q/k)**2),axis=-1)
    f = tensor(energy,vec,**kwargs)*(k**2/(4*np.pi))
    return mu*f[...,0,0]-st*f[...,2,0], f[...,1,1]


def sectors(p,s,width=90.):
    w=np.deg2rad(width)
    mid=(np.abs(p)**2+np.abs(s)**2)/2
    d=(np.abs(p)**2-np.abs(s)**2)*np.sin(w)/(2*w)
    return np.stack((mid+d,mid-d,mid,np.divide(d,mid,where=mid>0,
                      out=np.full_like(mid,np.nan))))


def panel_rays(energy):
    y,x = np.indices((7,9),dtype=float)
    a,b = (x-4)*7., (y-3)*6.
    ray=np.stack((a,b,100.+0*a),axis=-1)
    ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
    return 2*np.pi*energy/HC*(ray-[0,0,1]),ray


def point_intensity(energy, q, outgoing, electric=(1.,0.,0.), **kwargs):
    f=tensor(energy,q,**kwargs)@np.asarray(electric)
    proj=f-outgoing*(f*outgoing).sum(axis=-1,keepdims=True)
    return (2*np.pi*energy/HC)**4/(4*np.pi)**2*np.sum(np.abs(proj)**2,axis=-1)


def positions(q, xyz=XYZ, spin=False):
    """Per-site positional intensity. Spin means uniform rotation about z only."""
    xyz=np.asarray(xyz)
    if not spin:
        return np.abs(np.exp(-1j*(q@xyz.T)).sum(axis=-1))**2/len(xyz)
    i,j=np.triu_indices(len(xyz),k=1)
    d=xyz[i]-xyz[j]
    t=np.linalg.norm(q[...,:2],axis=-1)[...,None]*np.linalg.norm(d[:,:2],axis=1)
    return 1+2/len(xyz)*np.sum(j0(t)*np.cos(q[...,2,None]*d[:,2]),axis=-1)


def panel(energy, xyz=XYZ, spin=False, **kwargs):
    q,h=panel_rays(energy)
    p=point_intensity(energy,q,h,**kwargs)*positions(q,xyz,spin)
    p[3,4]=np.nan
    return p
