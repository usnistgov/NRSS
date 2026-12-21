"""Private dimensionless positional models for identical translated motifs."""

import math

import numpy as np

from . import structure as sf


def displaced(factor, *, covariance_nm2, additional_jitter=False):
    factor = sf._decode(factor)
    if factor.kind in ("trial_displaced", "trial_mixture"):
        raise ValueError("Specify the independent site jitter once per component.")
    if factor.kind in ("table", "hardsphere") and additional_jitter is not True:
        raise ValueError("Declare additional_jitter=True for a normalized fluid or table.")
    covariance = np.asarray(covariance_nm2, dtype=np.float64)
    if (covariance.shape != (3,3) or not np.isfinite(covariance).all()
            or not np.array_equal(covariance, covariance.T)
            or np.linalg.eigvalsh(covariance)[0] < -1.e-13*np.linalg.norm(covariance)):
        raise ValueError("Covariance must be a finite symmetric positive semidefinite matrix in nm².")
    if not np.any(covariance) or factor.kind == "unity":
        return factor
    return sf._factor("trial_displaced", factor=factor.record(), covariance_nm2=tuple(map(tuple,covariance)),
                      additional_jitter=additional_jitter is True)


def paracrystal(factor, *, spacing_rms_fraction):
    factor = sf._decode(factor)
    if factor.kind != "lattice":
        raise ValueError("Independent primitive-axis walks require a finite lattice.")
    repeats = dict(factor.parameters)["repeats"]
    g = np.asarray(spacing_rms_fraction, dtype=float)
    if g.shape != (len(repeats),) or not np.isfinite(g).all() or np.any(g < 0):
        raise ValueError("Give a finite nonnegative spacing RMS fraction per lattice axis.")
    if not np.any(g):
        return factor
    return sf._factor("trial_paracrystal", factor=factor.record(), spacing_rms_fraction=tuple(g))


def _domain_grid(vectors, radius, center):
    # Bound the indices of any site that can fall in the Cartesian ball.
    inverse = np.linalg.pinv(vectors)
    mid = center @ inverse
    bound = radius*np.linalg.norm(inverse, axis=0)
    lo = np.floor(mid-bound).astype(int)-1
    hi = np.ceil(mid+bound).astype(int)+1
    shape = tuple(hi-lo+1)
    if math.prod(shape) > 250_000:
        raise ValueError("Domain enumeration exceeds 250000 cells.")
    return np.indices(shape).reshape(len(shape), -1).T + lo


def domain(*, vectors_nm, diameter_nm, center_nm=(0.,0.,0.), fractional_basis=None):
    """Clip lattice centers within a sphere (3D) or in-plane disk (2D)."""
    vectors = np.asarray(vectors_nm, dtype=float)
    if vectors.shape not in ((2,3),(3,3)):
        raise ValueError("Supply two disk vectors or three crystallite vectors.")
    validated = sf.lattice(vectors_nm=vectors, repeats=(1,)*len(vectors),
                           fractional_basis=fractional_basis)
    basis = np.asarray(dict(validated.parameters)["fractional_basis"])
    center = np.asarray(center_nm, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Supply a finite Cartesian domain center.")
    radius = sf._positive(diameter_nm, "diameter_nm")/2
    if len(vectors) == 2 and np.linalg.norm(center-(center @ np.linalg.pinv(vectors)) @ vectors) > 1.e-10:
        raise ValueError("The disk center must be in the lattice plane.")
    grid = _domain_grid(vectors, radius, center)
    points = np.concatenate([(grid+b) @ vectors for b in basis])
    within = np.sum((points-center)**2, axis=1) <= radius*radius
    return sf.from_coordinates(xyz_nm=points[within])


def averaged_sphere(*, vectors_nm, diameter_nm):
    """Ratio of expected pair counts to expected site count for uniform registry."""
    vectors = np.asarray(vectors_nm, dtype=float)
    if vectors.shape != (3,3):
        raise ValueError("Supply three independent primitive vectors.")
    sf.lattice(vectors_nm=vectors, repeats=(1,1,1))
    diameter = sf._positive(diameter_nm, "diameter_nm")
    return sf._factor("trial_sphere_overlap", vectors_nm=tuple(map(tuple,vectors)), diameter_nm=diameter)


def mixture(*, factors, site_counts, number_fractions):
    components = tuple(sf._decode(factor) for factor in factors)
    counts = sf._counts(tuple(site_counts), len(components))
    p = np.asarray(number_fractions, dtype=float)
    if not components or p.shape != (len(components),) or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("Give one finite nonnegative number fraction per component, summing to one.")
    return sf._factor("trial_mixture", factors=tuple(f.record() for f in components), site_counts=counts,
                      number_fractions=tuple(p))


def decode(kind, parameters):
    builder = {"trial_displaced": displaced, "trial_paracrystal": paracrystal,
               "trial_mixture": mixture, "trial_sphere_overlap": averaged_sphere}.get(kind)
    if builder is None:
        raise ValueError(f"Unknown private positional model {kind!r}.")
    return builder(**parameters)


def weights(factor, q, xp):
    p = dict(factor.parameters)
    if factor.kind == "trial_displaced":
        parent = sf._weights(sf._decode(p["factor"]), q, xp)
        covariance = xp.asarray(p["covariance_nm2"])
        return 1+xp.exp(-xp.sum((q @ covariance)*q, axis=1))*(parent-1)
    if factor.kind == "trial_mixture":
        site_weights = np.multiply(p["site_counts"], p["number_fractions"])
        site_weights /= site_weights.sum()
        return sum(weight*sf._weights(sf._decode(component),q,xp)
                   for weight, component in zip(site_weights,p["factors"],strict=True))
    if factor.kind == "trial_sphere_overlap":
        vectors = np.asarray(p["vectors_nm"])
        diameter = p["diameter_nm"]
        lag = _domain_grid(vectors, diameter, np.zeros(3)) @ vectors
        ratio = np.linalg.norm(lag,axis=1)/diameter
        inside = ratio < 1
        r = ratio[inside]
        lag = lag[inside]
        taper = (1-r)**2*(1+r/2)
        result = xp.zeros(len(q), dtype=xp.float64)
        for start in range(0,len(r),256):
            stop = start+256
            result += xp.cos(q @ xp.asarray(lag[start:stop]).T) @ xp.asarray(taper[start:stop])
        return result
    if factor.kind != "trial_paracrystal":
        raise ValueError(f"Unknown private positional model {factor.kind!r}.")
    lattice = dict(sf._decode(p["factor"]).parameters)
    vectors = xp.asarray(lattice["vectors_nm"])
    positions = xp.asarray(lattice["fractional_basis"]) @ vectors
    factor_per_cell = sf._phase_power(q, positions, xp)
    for phase, n, g in zip((q @ vectors.T).T, lattice["repeats"], p["spacing_rms_fraction"], strict=True):
        if not g or n == 1:
            factor_per_cell *= sf._lattice_chains(xp,phase[:,None],n)
            continue
        chain = xp.ones(len(q), dtype=xp.float64)
        for first in range(1,n,128):
            lag = xp.arange(first,min(n,first+128))
            chain += 2*xp.sum((1-lag/n)*xp.cos(phase[:,None]*lag)
                             *xp.exp(-0.5*(phase[:,None]*g)**2*lag),axis=1)
        factor_per_cell *= chain
    return factor_per_cell
