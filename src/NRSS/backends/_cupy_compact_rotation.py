"""Fused tensor weighting, bilinear rotation, and angle accumulation."""

import numpy as np


_ROTATION_KERNELS = {}


_ROTATION_SOURCE = r"""
__device__ inline float weighted_pixel(
    const long long index, const float *x, const float *y, const float *xy,
    const int family, const float *weights
) {
    if (family == 0) {
        return x[index];
    }
    if (family == 1) {
        return y[index];
    }
    return x[index] * weights[0] + y[index] * weights[1] + xy[index] * weights[2];
}

extern "C" __global__ void compact_rotate_accumulate(
    const float *x, const float *y, const float *xy,
    const double *transforms, const float *weights, const int *families,
    float *output, const int height, const int width, const int angles,
    const bool mask, const float nan_value
#ifdef NRSS_PIXEL_RECTANGLE
    , const int source_y, const int source_x, const int source_width,
    const int output_y, const int output_x, const int output_width, const long long output_size,
    const int angle_start, const int angle_stop, int *counts
#endif
) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
#ifdef NRSS_PIXEL_RECTANGLE
    if (index >= output_size) {
        return;
    }
    const int iy = output_y + index / output_width, ix = output_x + index % output_width;
#else
    if (index >= (long long)height * width) {
        return;
    }
    const int iy = index / width, ix = index % width;
#endif
    float sum = 0.0f;
    int count = 0;
#ifdef NRSS_PIXEL_RECTANGLE
    if (angle_start != 0) {
        sum = output[index];
        if (mask) {
            count = counts[index];
        } else if (isnan(sum)) {
            return;
        }
    }
#else
    const int angle_start = 0, angle_stop = angles;
#endif
    for (int angle = angle_start; angle < angle_stop; ++angle) {
        const int flags = families[angle];
        const int family = flags & 3;
        const float *const w = weights + 3 * angle;
        float pixel = nan_value;
        if (flags & 4) {
#ifdef NRSS_PIXEL_RECTANGLE
            const long long source = (long long)(iy - source_y) * source_width + ix - source_x;
#else
            const long long source = index;
#endif
            pixel = weighted_pixel(source, x, y, xy, family, w);
        } else {
            const double *const m = transforms + 6 * angle;
            const double sample_y = fma(m[1], (double)ix, m[0] * iy) + m[2];
            const double sample_x = fma(m[4], (double)ix, m[3] * iy) + m[5];
            if (sample_y >= 0.0 && sample_y <= height - 1 &&
                sample_x >= 0.0 && sample_x <= width - 1) {
                const int y0 = (int)sample_y, x0 = (int)sample_x;
                const double fy = sample_y - y0, fx = sample_x - x0;
                const int y_count = fy == 0.0 ? 1 : 2;
                const int x_count = fx == 0.0 ? 1 : 2;
                pixel = 0.0f;
                for (int dy = 0; dy < y_count; ++dy) {
                    const double wy = dy == 0 ? 1.0 - fy : fy;
                    for (int dx = 0; dx < x_count; ++dx) {
                        const double wx = dx == 0 ? 1.0 - fx : fx;
#ifdef NRSS_PIXEL_RECTANGLE
                        const long long source = (long long)(y0 + dy - source_y) * source_width + x0 + dx - source_x;
#else
                        const long long source = (long long)(y0 + dy) * width + x0 + dx;
#endif
                        pixel += weighted_pixel(source, x, y, xy, family, w) * (float)(wy * wx);
                    }
                }
            }
        }
        if (mask) {
            if (isfinite(pixel)) {
                sum += pixel;
                ++count;
            }
        } else {
            if (isnan(pixel)) {
                output[index] = nan_value;
                return;
            }
            sum += pixel;
        }
    }
#ifdef NRSS_PIXEL_RECTANGLE
    if (angle_stop < angles) {
        output[index] = sum;
        if (mask) counts[index] = count;
        return;
    }
#endif
    output[index] = mask ? (count > 0 ? sum / count : 0.0f) : sum / angles;
}
"""


def _rotation_parameters(runtime, morphology, cp, angle_family, shape):
    angles = angle_family.angles
    key = ("compact_rotation_parameters", runtime._rotation_key(morphology, cp, shape))
    params = morphology._backend_runtime_state.get(key)
    if params is not None:
        return params
    matrices = np.empty((len(angles), 2, 3), dtype=np.float64)
    weights = np.empty((len(angles), 3), dtype=np.float32)
    families = np.empty(len(angles), dtype=np.int32)
    family_codes = {"x": 0, "y": 1, "general": 2}
    for index, (angle, (matrix, offset)) in enumerate(zip(angles, runtime._rotation_affines(morphology, cp, shape))):
        matrices[index, :, :2] = matrix
        matrices[index, :, 2] = offset
        weights[index] = angle.mx * angle.mx, angle.my * angle.my, angle.mx * angle.my
        families[index] = family_codes[angle.family] | (4 if angle.is_identity_rotation else 0)
    params = cp.asarray(matrices), cp.asarray(weights), cp.asarray(families)
    morphology._backend_runtime_state[key] = params
    return params


def rotate_and_accumulate(
    runtime, morphology, cp, proj_x, proj_y, proj_xy, angle_family, demand=None,
    *, output=None, angle_range=None, counts=None,
):
    cropped = demand is not None
    kernel = _ROTATION_KERNELS.get(cropped)
    if kernel is None:
        options = ("-DNRSS_PIXEL_RECTANGLE",) if cropped else ()
        kernel = cp.RawKernel(_ROTATION_SOURCE, "compact_rotate_accumulate", options=options)
        _ROTATION_KERNELS[cropped] = kernel
    shape = demand.logical_shape if cropped else (proj_x if proj_x is not None else proj_y).shape
    matrices, weights, families = _rotation_parameters(runtime, morphology, cp, angle_family, shape)
    projection = cp.empty(demand.output.shape if cropped else shape, dtype=cp.float32) if output is None else output
    region_args = ()
    if cropped:
        start, stop = (0, len(angle_family.angles)) if angle_range is None else angle_range
        region_args = (
            *demand.source.kernel_args, *demand.output.kernel_args, np.int64(projection.size),
            np.int32(start), np.int32(stop), counts if counts is not None else np.uintp(0),
        )
    threads = 128
    kernel(
        ((projection.size + threads - 1) // threads,), (threads,),
        (
            proj_x if proj_x is not None else np.uintp(0),
            proj_y if proj_y is not None else np.uintp(0),
            proj_xy if proj_xy is not None else np.uintp(0),
            matrices, weights, families, projection, np.int32(shape[0]), np.int32(shape[1]),
            np.int32(len(angle_family.angles)), np.bool_(morphology.RotMask), np.float32(np.nan),
            *region_args,
        ),
    )
    return projection
