"""Fused bounded-memory quadrature on the GPU."""

import numpy as np


_KERNEL = None
_THREADS = 128
_QUADRATURE = r"""
extern "C" __global__ void integrate_rings(
    const float* xx, const float* yy, const float* xy, const double* radius,
    const double* sine, const double* cosine, int nodes, int nx, int ny,
    double dx, double dy, double cx, double cy, int origin, bool partial, double missing,
    double* result)
{
    const int thread = threadIdx.x;
    const int ring = blockIdx.x;
    const double rx = radius[ring] / dx, ry = radius[ring] / dy;
    double a = 0, b = 0, c = 0;
    int count = 0;
    const double rq = radius[ring];
    const bool near_origin = origin >= 0 && rq*rq < dx*dx + dy*dy;
    for (int i = thread; i < nodes; i += blockDim.x) {
        const double cs = cosine[i], sn = sine[i];
        const double x = rx * cs + cx, y = ry * sn + cy;
        if (x < 0 || x > nx - 1 || y < 0 || y > ny - 1) {
            continue;
        }
        const int ix = (int)x, iy = (int)y;
        const double fx = x - ix, fy = y - iy;
        const int ix1 = min(ix + 1, nx - 1), iy1 = min(iy + 1, ny - 1);
        const int addresses[] = {iy*nx + ix, iy*nx + ix1, iy1*nx + ix, iy1*nx + ix1};
        const double weights[] = {(1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx};
        double X = 0, Y = 0, Z = 0, kept = 0;
        bool excluded = false;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = addresses[j];
            const double w = weights[j];
            if (w > 0) {
                if (near_origin) {
                    if (at == origin) {
                        excluded = true;
                        continue;
                    }
                    kept += w;
                }
                X += w * xx[at];
                Y += w * yy[at];
                Z += w * xy[at];
            }
        }
        if (excluded) {
            if (kept == 0) continue;
            X /= kept;
            Y /= kept;
            Z /= kept;
        }
        if (isfinite(X) && isfinite(Y) && isfinite(Z)) {
            const double cs2 = cs*cs - sn*sn, sn2 = 2*sn*cs;
            a += (X + Y) * 0.5;
            b += ((X - Y)*cs2 + Z*sn2) * 0.5;
            c += ((X - Y)*sn2 - Z*cs2) * 0.5;
            count++;
        }
    }
    __shared__ double accum[3][128];
    __shared__ int counts[128];
    accum[0][thread] = a;
    accum[1][thread] = b;
    accum[2][thread] = c;
    counts[thread] = count;
    __syncthreads();
    for (int stride = blockDim.x/2; stride; stride /= 2) {
        if (thread < stride) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                accum[j][thread] += accum[j][thread + stride];
            }
            counts[thread] += counts[thread + stride];
        }
        __syncthreads();
    }
    if (thread == 0) {
        const int used = counts[0];
        const bool live = partial ? used > 0 : used == nodes;
        for (int j = 0; j < 3; ++j) {
            result[j*gridDim.x + ring] = live ? accum[j][0] / used : missing;
        }
        result[3*gridDim.x + ring] = (double)used / nodes;
    }
}
"""


def quadrature_directions(nodes, cp):
    angle = np.arange(nodes, dtype=np.float64) * (2 * np.pi / nodes)
    return cp.asarray(np.sin(angle)), cp.asarray(np.cos(angle))


def fused_ring_harmonics(cp, planes, radii, step_xy, center_xy, directions, partial, *, origin=None):
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = cp.RawKernel(_QUADRATURE, "integrate_rings")
    sin, cos = directions
    ny, nx = planes.shape[1:]
    output = cp.empty((4, radii.size), dtype=cp.float64)
    if radii.size:
        _KERNEL(
            (radii.size,), (_THREADS,),
            (*planes, radii, sin, cos, *map(np.int32, (sin.size, nx, ny)),
             *map(np.float64, (*step_xy, *center_xy)),
             np.int32(-1 if origin is None else origin[0] * nx + origin[1]),
             np.bool_(partial), np.float64(np.nan), output),
        )
    return output
