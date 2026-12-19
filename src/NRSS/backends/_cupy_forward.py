"""Repair the bounded stencil around the ordinary intensity origin."""

from functools import lru_cache
import math

import numpy as np

from ._cupy_compact_rotation import _rotation_parameters


FORWARD_ORIGIN_ATTR = "forward_origin"
FORWARD_ORIGIN_SUPPRESSED = "suppressed"


def suppressed_origin_attrs(attrs):
    return {**(attrs or {}), FORWARD_ORIGIN_ATTR: FORWARD_ORIGIN_SUPPRESSED,
            "forward_origin_version": 1}


def pixel_origin(qy, qx):
    """Locate an exact reciprocal pixel from its axis coordinates."""
    y, x = (np.flatnonzero(axis == 0.) for axis in (qy, qx))
    return (int(y[0]), int(x[0])) if y.size == x.size == 1 else None


def retained_linear_weight(distances, xp):
    """Weight of all but the declared corner, without subtractive cancellation."""
    remaining = xp.zeros_like(distances[..., 0])
    for axis in range(distances.shape[-1] - 1, -1, -1):
        distance = distances[..., axis]
        remaining = distance + (1. - distance) * remaining
    return remaining


_SOURCE = r"""
// This file also compiles as plain C++ for the independent CPU unit tests.
#ifdef TD38_HOST
#include <cmath>
using namespace std;
#define DEVICE inline
#else
#define DEVICE __device__ inline
#endif

DEVICE float td_weight(const float *x, const float *y, const float *xy, long long p,
                       int family, const float *w) {
    if (family == 0) return x[p];
    if (family == 1) return y[p];
    return x[p]*w[0]+y[p]*w[1]+xy[p]*w[2];
}

// The ordinary reduction has a known hole only at the detector center.
// A finite internal zero there supplies the weighted numerator at polar sampling.
// No subtraction of a large measured center, no cancellation in the denominator.
DEVICE double td_rest(double yy,double xx,int cy,int cx) {
    const int by=(int)floor(yy), bx=(int)floor(xx);
    const double fy=yy-by,fx=xx-bx;
    bool hit=false;
    double den=0.;
    for(int dy=0;dy<2;dy++) for(int dx=0;dx<2;dx++){
        const double a=(dy?fy:1.-fy)*(dx?fx:1.-fx);
        if(a<=0.) continue;
        if(by+dy==cy && bx+dx==cx) hit=true;
        else den+=a;
    }
    return hit ? den : 1.;
}

#ifndef TD38_HOST
extern "C" __global__ void td_polar(double *dst, long long se,long long sc,long long sr,
    int nrows,int prefix,int cy,int cx,double dy,double dx,double start,double missing) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nrows*prefix) return;
    const int j=i%prefix,k=i/prefix;
    const int e=k/360,c=k%360;
    double *p=dst+se*e+sc*c+sr*j;
    if(j==0) { *p=missing; return; }
    const double theta=(start+c)*0.01745329251994329577;
    const double den=td_rest(cy+sin(theta)*(dy*j),cx+cos(theta)*(dx*j),cy,cx);
    if (den!=1.) *p=den>0. ? *p/den : missing;
}
#endif

// One block per candidate pixel, one thread per angle in the current tile.
// Preserve the ordered FP32 sum. No temporary global work array.
#define TD_TILE 128
DEVICE float td_one(const float *x, const float *y, const float *xy,
                    const double *aff, const float *weights, const int *family,
                    int h,int w,int iy,int ix,int oy,int ox,int pitch,int j,
                    float missing,int *hit) {
    *hit=0;
    const int code=family[j], mode=code&3;
    const double *m=aff+6*j;
    const double yy=(code&4) ? iy : fma(m[1],(double)ix,m[0]*iy)+m[2];
    const double xx=(code&4) ? ix : fma(m[4],(double)ix,m[3]*iy)+m[5];
    if (!(yy>=0. && xx>=0. && yy<=h-1 && xx<=w-1)) return missing;
    const int by=(int)yy, bx=(int)xx;
    const double fy=yy-by, fx=xx-bx;
    double kept=0.;
    float numerator=0.f;
    for(int dy=0;dy<2;dy++) for(int dx=0;dx<2;dx++) {
        const double a=(dy?fy:1.-fy)*(dx?fx:1.-fx);
        if (a<=0.) continue;
        if (by+dy==h/2 && bx+dx==w/2) { *hit=1; continue; }
        const long long p=(long long)(by+dy-oy)*pitch+(bx+dx-ox);
        numerator+=td_weight(x,y,xy,p,mode,weights+3*j)*(float)a;
        kept+=a;
    }
    if(kept<=0.) return missing;
    return *hit ? (float)(numerator/kept) : numerator;
}

extern "C" __global__ void td_cooperative(
    const float *x,const float *y,const float *xy,const double *aff,const float *weights,
    const int *family,float *output,int h,int w,int angles,int mask,float missing,
    int sy,int sx,int sw,int ty,int tx,int tw,int ymin,int xmin,int spanx,int size,float hole) {
#ifdef TD_SIMULATE_TILES
    const int i=threadIdx.x, tid=0;
    float val[TD_TILE];
    int hit[TD_TILE];
#else
    const int i=blockIdx.x, tid=threadIdx.x;
    __shared__ float val[TD_TILE];
    __shared__ int hit[TD_TILE];
#endif
    if(i>=size) return;
    const int iy=ymin+i/spanx, ix=xmin+i%spanx;
    float *out=output+(long long)(iy-ty)*tw+ix-tx;
    if(iy==h/2 && ix==w/2) {
        if(tid==0) *out=hole;
        return;
    }
    float sum=0.f;
    int count=0, touched=0;
    for(int first=0;first<angles;first+=TD_TILE) {
        const int n=(angles-first<TD_TILE)?angles-first:TD_TILE;
#ifdef TD_SIMULATE_TILES
        for(int lane=0;lane<n;lane++) {
#else
        const int lane=tid;
        if(lane<n) {
#endif
            int flag;
            val[lane]=td_one(x,y,xy,aff,weights,family,h,w,iy,ix,sy,sx,sw,
                             first+lane,missing,&flag);
            hit[lane]=flag;
        }
#ifndef TD_SIMULATE_TILES
        __syncthreads();
#endif
        if(tid==0) {
            for(int j=0;j<n;j++) {
                touched|=hit[j];
                const float v=val[j];
                if(mask && !isfinite(v)) continue;
                sum+=v;
                ++count;
            }
        }
#ifndef TD_SIMULATE_TILES
        __syncthreads();
#endif
    }
    if(tid==0 && touched) *out=count ? sum/count : 0.f;
}
"""


@lru_cache(maxsize=None)
def _kernel(cp, device_id, name):
    return cp.RawKernel(_SOURCE, name)


def halfwidth(height, width):
    """Bound the rotated one-pixel footprint in rectangular pixel units."""
    return math.ceil(math.hypot(1, height / width)), math.ceil(math.hypot(1, width / height))


def repair_projection(runtime, morphology, cp, x, y, xy, angles, panel, demand, *, reduced):
    base = x if x is not None else y
    height, width = demand.logical_shape if demand is not None else base.shape
    sy, sx = demand.source.origin if demand is not None else (0, 0)
    oy, ox = demand.output.origin if demand is not None else (0, 0)
    cy, cx = height // 2, width // 2
    hole = np.float32(0 if reduced else np.nan)
    if len(angles.angles) == 1 and angles.angles[0].is_identity_rotation:
        if 0 <= cy - oy < panel.shape[0] and 0 <= cx - ox < panel.shape[1]:
            panel[cy - oy, cx - ox] = hole
            return "identity_fills"
        return None

    hy, hx = halfwidth(height, width)
    y0, x0 = max(oy, cy - hy), max(ox, cx - hx)
    y1 = min(oy + panel.shape[0], cy + hy + 1)
    x1 = min(ox + panel.shape[1], cx + hx + 1)
    if y1 <= y0 or x1 <= x0:
        return None

    matrices, weights, families = _rotation_parameters(runtime, morphology, cp, angles, (height, width))
    size = (y1 - y0) * (x1 - x0)
    planes = tuple(v if v is not None else np.uintp(0) for v in (x, y, xy))
    region = (sy, sx, base.shape[1], oy, ox, panel.shape[1], y0, x0, x1 - x0, size)
    kernel = _kernel(cp, cp.cuda.Device().id, "td_cooperative")
    kernel(
        (size,), (128,),
        (*planes, matrices, weights, families, panel,
         *map(np.int32, (height, width, len(angles.angles), int(morphology.RotMask))),
         np.float32(np.nan), *map(np.int32, region), hole),
    )
    return "cooperative_launches"


def repair_polar(cp, values, center, radial_step_pixels, chi_samples_deg):
    dy, dx = radial_step_pixels
    first = -179.5 if chi_samples_deg is not None else 0.
    prefix = min(values.shape[2], math.ceil(math.hypot(1 / dy, 1 / dx)) + 1)
    rows = values.shape[0] * values.shape[1]
    kernel = _kernel(cp, cp.cuda.Device().id, "td_polar")
    kernel(
        ((rows * prefix + 127) // 128,), (128,),
        (values, *(np.int64(t // values.itemsize) for t in values.strides),
         *map(np.int32, (rows, prefix, *center)), *map(np.float64, (dy, dx, first, np.nan))),
    )



def repair_saved_polar(values, polar, center, radial_step_pixels, chi_samples_deg):
    """Re-evaluate only stencils that sample the declared hole in a saved panel."""
    dy, dx = radial_step_pixels
    prefix = min(polar.shape[2], math.ceil(math.hypot(1 / dy, 1 / dx)) + 1)
    chi = np.arange(polar.shape[1]) if chi_samples_deg is None else chi_samples_deg
    theta = np.deg2rad(chi)
    radial = np.arange(prefix)
    cy, cx = center
    y = cy + np.sin(theta)[:, None] * (dy * radial)
    x = cx + np.cos(theta)[:, None] * (dx * radial)
    iy, ix = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    fy, fx = y - iy, x - ix
    kept = np.zeros_like(y)
    touched = np.zeros_like(y, dtype=bool)
    numerator = np.zeros((values.shape[0], *y.shape), dtype=np.float64)
    height, width = values.shape[-2:]
    for row, wy in ((iy, 1. - fy), (iy + 1, fy)):
        for col, wx in ((ix, 1. - fx), (ix + 1, fx)):
            weight = wy * wx
            excluded = (row == cy) & (col == cx) & (weight > 0)
            touched |= excluded
            keep = (weight > 0) & ~excluded
            valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
            sample = values[:, np.clip(row, 0, height - 1), np.clip(col, 0, width - 1)]
            numerator += np.where(keep & valid, sample, 0.) * weight
            kept += np.where(keep, weight, 0.)
    repaired = np.divide(numerator, kept, where=kept > 0, out=np.full_like(numerator, np.nan))
    polar[..., :prefix] = np.where(touched, repaired, polar[..., :prefix])
