"""CuPy scalar phase power for small motifs."""
import cupy as cp
import numpy as np


@cp.memoize(for_each_device=True)
def _kernel():
    return cp.ElementwiseKernel(
        "float64 x, float64 y, float64 z, raw float64 positions, int64 count",
        "float64 power",
        r"""
            const double tau = 6.283185307179586476925286766559;
            double real_sum = 1.0;
            double imag_sum = 0.0;
            for (long long j = 1; j < count; ++j) {
                double phase = x * positions[3*j] + y * positions[3*j+1] + z * positions[3*j+2];
                phase -= tau * nearbyint(phase / tau);
                double sine, cosine;
                sincos(phase, &sine, &cosine);
                real_sum += cosine;
                imag_sum -= sine;
            }
            power = (real_sum * real_sum + imag_sum * imag_sum) / double(count);
        """,
        "nrss_multisite_power",
        options=("--fmad=false",),
    )


def phase_power(q, positions):
    """Accumulate equal coherent amplitudes relative to the first site."""
    relative = cp.ascontiguousarray(positions - positions[0])
    return _kernel()(q[:, 0], q[:, 1], q[:, 2], relative, np.int64(len(positions)))
