"""Experimental physical-pixel integration independent of the detector defaults."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass(frozen=True)
class PixelIntegral:
    counts: float
    solid_angle_sr: float
    mean: float
    coverage: float
    samples: int
    converged: bool
    relative_change: float


@lru_cache(maxsize=12)
def _quadrature(order):
    points, weights = np.polynomial.legendre.leggauss(order)
    return points/2, weights/2


def _estimate(center, edges, k_in, k, shape, optical, positional, accepted, reverse):
    lengths = [np.arange(n)/n-0.5 for n in shape]
    u, weights = _quadrature(4)
    if reverse:
        # Independent nested rule on a differently partitioned aperture.
        u, weights = _quadrature(5)
    coords = [(starts[:,None] + (u+.5)/n).ravel() for n,starts in zip(shape,lengths,strict=True)]
    weights = [np.broadcast_to(weights/n, (n,len(u))).ravel() for n in shape]
    xy = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1).reshape(-1,2)
    rays = center + xy @ edges
    distance = np.linalg.norm(rays,axis=1)
    directions = rays/distance[:,None]
    q = k*(directions-k_in)
    # The planar triple product is constant across the pixel.
    weight = np.outer(*weights).ravel()*abs(center @ np.cross(*edges))/distance**3
    live = np.ones(len(q),dtype=bool) if accepted is None else accepted(q, directions)
    count = weight[live] @ (optical(q[live])*positional(q[live]))
    return count, np.sum(weight[live]), weight.sum(), len(q)


def integrate(*, center_mm, edges_mm, k_in, k_nm_inv, optical, positional, spans_rad,
              accepted=None, max_samples=120_000, rtol=.005):
    """Integrate P·S over accepted solid angle with directional refinement."""
    center = np.asarray(center_mm,dtype=float)
    edges = np.asarray(edges_mm,dtype=float)
    beam = np.asarray(k_in,dtype=float)
    span = np.asarray(spans_rad,dtype=float)
    if (center.shape != (3,) or edges.shape != (2,3) or span.shape != (2,)
            or not np.isfinite(span).all() or np.any(span < 0)
            or not np.isfinite(k_nm_inv) or k_nm_inv <= 0
            or not np.isfinite(center).all() or not np.isfinite(edges).all()
            or beam.shape != (3,) or not np.isclose(np.linalg.norm(beam),1)
            or abs(center @ np.cross(*edges)) == 0):
        raise ValueError("Supply valid Cartesian pixel geometry, phase spans and wavenumber.")
    divisions = tuple(max(1,math.ceil(2*s/math.pi)) for s in span)
    used = 0
    previous = None
    streak = 0
    error = math.inf
    for refinement in range(8):
        shifted = refinement % 2
        shape = tuple(d*2**(refinement//2) + shifted for d in divisions)
        count = (4+shifted)**2*math.prod(shape)
        if count+used > max_samples:
            break
        result = _estimate(center,edges,beam,k_nm_inv,shape,optical,positional,accepted,shifted)
        used += result[-1]
        if previous is not None:
            changes = [abs(a-b)/max(abs(a),abs(b),np.finfo(float).tiny)
                       for a,b in zip(previous[:2],result[:2],strict=True)]
            error = max(changes)
            streak = streak+1 if error <= rtol else 0
        previous = result
        if streak >= 2:
            break
    if previous is None:
        return PixelIntegral(math.nan,math.nan,math.nan,math.nan,0,False,math.inf)
    power, omega, full, _ = previous
    return PixelIntegral(float(power),float(omega),float(power/omega) if omega else math.nan,
                         float(omega/full),used,streak >= 2,error)
