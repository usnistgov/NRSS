"""Stable scalar susceptibility differences for native, unwindowed pair bases."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# Every input voxel participates in the mean. Reduce closure and validity in
# the same pass. The temporary holds three doubles per block, at most 96 KiB.
_REDUCE = r"""
extern "C" __global__ void nrss_pair_stats(
    const float *x, const float *y, unsigned long long n, double *parts
) {
    const unsigned int t = threadIdx.x;
    const unsigned long long step = (unsigned long long)blockDim.x * gridDim.x;
    double total = 0.;
    unsigned int flags = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + t;
         i < n; i += step) {
        const float a = x[i], b = y[i];
        total += (double)a;
        if (!(a >= 0.f && a <= 1.f && b >= 0.f && b <= 1.f)) flags |= 2;
        // A closed pair has hi >= 1/2, so 1 - hi is exact in binary32.
        // Testing a + b == 1 would discard real sub-ULP closure defects.
        const float hi = fmaxf(a,b), lo = fminf(a,b);
        if (!(hi >= 0.5f && __fsub_rn(1.f,hi) == lo)) flags |= 1;
    }
    __shared__ double sums[256];
    __shared__ unsigned int states[256];
    sums[t] = total;
    states[t] = flags;
    __syncthreads();
    for (unsigned int stride = 128; stride; stride >>= 1) {
        if (t < stride) {
            sums[t] += sums[t+stride];
            states[t] |= states[t+stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        parts[blockIdx.x] = sums[0];
        parts[gridDim.x + blockIdx.x] = (states[0] & 1) != 0;
        parts[2 * gridDim.x + blockIdx.x] = (states[0] & 2) != 0;
    }
}
"""


@lru_cache(maxsize=1)
def _kernels(cp):
    options = ("--ftz=false",)
    stats = cp.RawKernel(_REDUCE, "nrss_pair_stats", options=options)
    centered = cp.ElementwiseKernel(
        "float32 x, float64 mu", "float32 out", "out = (float)((double)x - mu);",
        "nrss_center_scalar", options=options,
    )
    residual = cp.ElementwiseKernel(
        "float32 x, float32 y", "float32 out",
        "out = (float)(((double)fmaxf(x,y) - 1.0) + (double)fminf(x,y));",
        "nrss_scalar_closure_residual", options=options,
    )
    return stats, centered, residual


def _statistics(cp, x, y):
    blocks = min(4096, (x.size + 255) // 256)
    partials = cp.empty((3, blocks), dtype=cp.float64)
    _kernels(cp)[0]((blocks,), (256,), (x, y, np.uint64(x.size), partials))
    # One small synchronized read per build, never per energy in a reused basis.
    total, defects, invalid = cp.asnumpy(partials.sum(axis=1))
    return np.float64(total / x.size), bool(defects), bool(invalid)


@dataclass(frozen=True)
class ScalarPair:
    coefficients: np.ndarray
    mean: np.float64

    def fill(self, cp, materials, row, buffer):
        if row == 0:
            _kernels(cp)[1](materials[0].Vfrac, self.mean, buffer)
        else:
            # Compute the signed defect directly into the reusable FFT buffer.
            _kernels(cp)[2](materials[0].Vfrac, materials[1].Vfrac, buffer)


def plan_scalar_pair(cp, materials, energies, components, shape):
    """Use one fraction plus a signed residual whenever closure is imperfect."""
    if not all(m.is_full_isotropic and m.q_components is None for m in materials):
        return None
    x, y = (m.Vfrac for m in materials)
    if not all(isinstance(a, cp.ndarray) and a.shape == shape and a.dtype == np.float32
               and a.flags.c_contiguous and a.size for a in (x, y)):
        return None
    # Reject the whole batch if an energy would need anisotropic coefficients.
    eta = []
    for material in materials:
        optical = np.asarray([material.opt_constants[e] for e in energies], dtype=np.float64)
        if (optical.shape != (len(energies), 4) or not np.isfinite(optical).all()
                or not np.array_equal(optical[:, :2], optical[:, 2:])):
            return None
        eta.append(-optical[:, 0] + 1j * optical[:, 1])
    mean, defects, invalid = _statistics(cp, x, y)
    if invalid:
        return None
    a, b = eta
    diagonal = [i for i, c in enumerate(components) if c in (0, 3, 5)]
    coefficients = np.zeros((len(energies), len(components), 1 + int(defects)), dtype=np.complex64)
    coefficients[:, diagonal, 0] = ((a - b) * (2 + a + b))[:, None]
    if defects:
        coefficients[:, diagonal, 1] = (b * (2 + b))[:, None]
    return ScalarPair(coefficients, mean)
