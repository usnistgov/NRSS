"""Closed-form first Born reference, nm and eV. No NRSS or orientation quadrature.
A fixed 3D FCC crystallite of spherical motifs is averaged over *azimuth only*.
Incident k is +Z and lab E is +X. Normalize powers per site.
"""

from itertools import product

import numpy as np
from scipy.special import jv, sici, spherical_jn

ENERGY = 284.8
K = 2 * np.pi * ENERGY / 1239.84197
SCALE = (K * K / (4 * np.pi)) ** 2
RCORE, R = 11.0, 16.0
D = 40.0
REPEATS = (6, 3, 4)
VECTORS = D * np.array(
    [[1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0], [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)]]
)
NSITES = int(np.prod(REPEATS))
HOST = 0.997 + 0.00030j
SHELL_PAR, SHELL_PERP = 0.991 + 0.001j, 0.995 + 0.002j
CORE_PAR, CORE_PERP = 0.989 + 0.004j, 0.996 + 0.0015j
CORE_ISO = np.sqrt((CORE_PAR**2 + 2 * CORE_PERP**2) / 3)
TH, AZ = np.deg2rad([52.0, 15.0])
U = np.array([np.sin(TH) * np.cos(AZ), np.sin(TH) * np.sin(AZ), np.cos(TH)])
E = np.array([1.0, 0.0, 0.0])


def sites():
    index = np.array(list(product(*(range(n) for n in REPEATS))), float)
    return (index - index.mean(axis=0)) @ VECTORS


def radial(q, r):
    """W_l = 4 pi integral_0^r t^2 j_l(qt) dt for l=0,2. Stable at q=0."""
    u = np.asarray(q, dtype=float) * r
    if np.any(u < 0):
        raise ValueError("Use the magnitude of the full scattering vector.")
    x = np.where(u < 0.35, 1.0, u)
    w0 = spherical_jn(1, x) / x
    w2 = (3 * sici(x)[0] + x * np.cos(x) - 4 * np.sin(x)) / x**3

    def small(l):
        v = np.where(u < 0.35, u, 0.0)
        term = v**l / (1 if l == 0 else 15)
        y = term / (l + 3)
        for p in range(1, 8):
            term = term * (-v * v) / (2 * p * (2 * l + 2 * p + 1))
            y = y + term / (l + 3 + 2 * p)
        return y

    return tuple(4 * np.pi * r**3 * np.where(u < 0.35, small(l), w) for l, w in ((0, w0), (2, w2)))


def coefficients(q, tilted=False):
    """F = a I + b qhat qhat^T + c u u^T, after subtracting the host."""
    wo, vo = radial(q, R)
    wi, vi = radial(q, RCORE)
    delta = SHELL_PAR**2 - SHELL_PERP**2
    b = -delta * (vo - vi)
    base = (SHELL_PERP**2 - HOST**2 + delta / 3) * (wo - wi) - b / 3
    core = CORE_PERP if tilted else CORE_ISO
    a = base + (core**2 - HOST**2) * wi
    c = (CORE_PAR**2 - CORE_PERP**2) * wi if tilted else wi * 0.0
    return a, b, c


def rays(rho, chi):
    """Forward Ewald geometry. rho is transverse radius, chi measured from E."""
    rho, chi = np.broadcast_arrays(np.asarray(rho, float), np.asarray(chi, float))
    if np.any((rho < 0) | (rho > K)):
        raise ValueError("Outside the forward shell")
    z = -(rho**2) / (K + np.sqrt(np.maximum(0.0, K * K - rho**2)))
    return np.stack([rho * np.cos(chi), rho * np.sin(chi), z], axis=-1)


def optical(qvec, tilted=False, u=U):
    q = np.linalg.norm(qvec, axis=-1)
    unit = qvec / np.where(q > 0, q, 1.0)[..., None]
    a, b, c = coefficients(q, tilted)
    return (
        a[..., None, None] * np.eye(3)
        + b[..., None, None] * unit[..., None, :] * unit[..., :, None]
        + c[..., None, None] * np.outer(u, u)
    )


def instantaneous(qvec, tilted=False):
    """Continuum per-site intensity before multiplying by S at one pose."""
    out = qvec / K + [0.0, 0.0, 1.0]
    f = optical(qvec, tilted) @ E
    proj = f - out * np.sum(f * out, axis=-1)[..., None]
    return SCALE * np.sum(abs(proj) ** 2, axis=-1)


def finite_lattice(qvec):
    """Product of normalized finite grating factors for unit lattice occupancy."""
    phases = qvec @ VECTORS.T / (2 * np.pi)
    t = phases - np.rint(phases)
    return np.prod(np.asarray(REPEATS) * (np.sinc(t * REPEATS) / np.sinc(t)) ** 2, axis=-1)


def lags():
    ind = np.array(list(product(*(range(1 - n, n) for n in REPEATS))))
    multiplicity = np.prod(np.array(REPEATS) - np.abs(ind), axis=1)
    return ind @ VECTORS, multiplicity / NSITES


def sf_moments(rho, max_order=4):
    """Return <exp(i m alpha) S(alpha)> for a target at chi=0, m=0..max_order."""
    rho = np.atleast_1d(rho)
    z = rays(rho, 0.0)[:, 2]
    d, w = lags()
    r = np.linalg.norm(d[:, :2], axis=1)
    phi = np.arctan2(d[:, 1], d[:, 0])
    p = np.exp(-1j * z[:, None] * d[None, :, 2]) * w
    return np.stack(
        [
            ((-1j) ** m) * ((p * jv(m, rho[:, None] * r)) @ np.exp(-1j * m * phi))
            for m in range(max_order + 1)
        ],
        axis=-1,
    )


def optical_harmonics(rho, chi, tilted):
    """Power coefficients p_m for sum p_m exp(i m alpha), 0 <= m <= 4.
    The rotated core axis is a first-degree vector Laurent polynomial.
    Its dyad is quadratic. A fixed outgoing projection precedes the norm.
    """
    qv = rays(rho, chi)
    outgoing = qv / K + [0.0, 0.0, 1.0]
    q = np.linalg.norm(qv, axis=-1)
    qhat = qv / np.where(q > 0, q, 1.0)[..., None]
    a, b, c = coefficients(q, tilted)
    plus = 0.5 * (U[0] + 1j * U[1]) * np.array([1.0, -1j, 0.0])
    v = [plus.conj(), [0.0, 0.0, U[2]], plus]
    f = np.zeros((5, len(q), 3), complex)
    f[2] = a[:, None] * E + (b * (qhat @ E))[:, None] * qhat
    for i in range(3):
        for j in range(3):
            f[i + j] += c[:, None] * np.outer(v[i], v[j])[:, 0]
    f -= outgoing[None, :, :] * np.sum(f * outgoing[None, :, :], axis=-1, keepdims=True)
    return SCALE * np.stack([np.sum(f[: 5 - m].conj() * f[m:], axis=(0, 2)) for m in range(5)], axis=-1)


def powder(rho, tilted=False, with_lattice=True, drop_odd=False, sf_coeff=None):
    """H0, Hc and Hs for I(chi) = H0 + Hc cos(2chi) + Hs sin(2chi).
    with_lattice=True includes all 72 sites. False returns the single-site powder.
    """
    rho = np.atleast_1d(rho)
    s = sf_moments(rho) if sf_coeff is None else sf_coeff

    def eval_at(chi):
        p = optical_harmonics(rho, chi, tilted)
        if not with_lattice:
            return p[:, 0].real
        ps = p * s * np.exp(1j * chi * np.arange(5))
        if drop_odd:
            ps[:, 1::2] = 0.0
        return ps[:, 0].real + 2 * ps[:, 1:].real.sum(axis=1)

    par, per, diag = (eval_at(x) for x in (0.0, np.pi / 2, np.pi / 4))
    return np.array([(par + per) / 2, (par - per) / 2, diag - (par + per) / 2])


def sectors(H):
    """Continuous opposite 90-degree sectors at fixed transverse radius."""
    h0, hc, hs = H
    par = h0 + (2 / np.pi) * hc
    perp = h0 - (2 / np.pi) * hc
    return np.array([par, perp, (par - perp) / (par + perp)])


FOCUS = 0.031
DISTANCE = 100.0
PITCH = DISTANCE * FOCUS / np.sqrt(K * K - FOCUS**2)
SIDE = 25


def panel(tilted=False, spin=False, side=SIDE, pitch=PITCH, distance=DISTANCE, with_lattice=True):
    y, x = np.indices((side, side), dtype=float) - (side - 1) / 2
    chi = np.arctan2(y, x)
    rr = np.hypot(x, y) * pitch
    rho = K * rr / np.sqrt(distance**2 + rr**2)
    q = rays(rho, chi)
    if spin:
        rs, inv = np.unique(rho, return_inverse=True)
        h = powder(rs, tilted, with_lattice)[:, inv.ravel()].reshape((3,) + rho.shape)
        I = h[0] + h[1] * np.cos(2 * chi) + h[2] * np.sin(2 * chi)
    else:
        I = instantaneous(q, tilted)
        if with_lattice:
            I *= finite_lattice(q)
    return q, np.where(rr == 0, np.nan, I)


def draw(pitch, sub=4):
    """Fractional boundary cells with a center-sampled director. The box is 40 nm wide."""
    n = int(round(40.0 / pitch))
    if n % 2 or not np.isclose(n * pitch, 40.0) or sub < 1:
        raise ValueError("Use an even grid with side length 40 nm and positive subcell count")
    x = (np.arange(n) - (n - 1) / 2) * pitch
    z, y, t = x[:, None, None], x[None, :, None], x[None, None, :]
    r = np.sqrt(z * z + y * y + t * t)

    def interior(rad):
        near = np.nonzero(abs(r - rad) <= pitch * np.sqrt(3.0) / 2)
        out = (r < rad).astype("f")
        offsets = pitch * ((np.arange(sub) + 0.5) / sub - 0.5)
        dz, dy, dx = [(x[indices][:, None] + offsets) ** 2 for indices in near]
        hit = np.zeros(len(near[0]), dtype=np.int32)
        for i in range(sub):
            for j in range(sub):
                hit += np.sum(dz[:, i, None] + dy[:, j, None] + dx < rad**2, axis=1)
        out[near] = hit / sub**3
        return out

    core = interior(RCORE)
    total = interior(R)
    shell = total - core
    host = 1.0 - total
    theta = np.arccos(z / r).astype("f")
    psi = np.broadcast_to(np.arctan2(y, t) % (2 * np.pi), r.shape).astype("f", order="C")
    assert (shell >= 0).all() and np.allclose(host + core + shell, 1.0)
    return x, core, shell, host, theta, psi


def axial_sectors(x, y):
    """Integrate 90-degree wedges from the two axial powers for a complete spin."""
    mean = (x + y) / 2
    diff = (x - y) / np.pi
    return np.array([mean + diff, mean - diff, diff / mean])


def focus_sectors(image):
    c = len(image) // 2
    x = (image[c, c - 1] + image[c, c + 1]) / 2
    y = (image[c - 1, c] + image[c + 1, c]) / 2
    return axial_sectors(x, y)
