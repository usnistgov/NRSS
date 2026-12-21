#include <cupy/complex.cuh>

__device__ int wrap(int i, int m) {
    int k = i % m;
    return k < 0 ? k + m : k;
}

template<class T>
__global__ void gather(
    const complex<T>* grid,
    const int* first, const double* weights, complex<double>* output,
    long long stride, int rays, int mz, int my, int mx, int wz, int wy, int wx
) {
    const int lane = threadIdx.x % 32;
    const int ray = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = blockIdx.y;
    if (ray >= rays) return;
    const int count = wz * wy * wx, width = wz + wy + wx, half = mx / 2 + 1;
    const double* w = weights + ray * width;
    const int* base = first + 3 * ray;
    double real = 0., imag = 0.;
    for (int j = lane; j < count; j += 32) {
        const int bx = j % wx, by = j / wx % wy, bz = j / (wy * wx);
        int z = wrap(base[0] + bz, mz);
        int y = wrap(base[1] + by, my);
        int x = wrap(base[2] + bx, mx);
        const bool flip = x >= half;
        if (flip) {
            z = z ? mz - z : 0;
            y = y ? my - y : 0;
            x = mx - x;
        }
        const long long key = ((long long)z * my + y) * half + x;
        const complex<T> v = grid[row * stride + key];
        const double weight = w[bz] * w[wz + by] * w[wz + wy + bx];
        real += weight * v.real();
        imag += weight * (flip ? -v.imag() : v.imag());
    }
    for (int delta = 16; delta; delta /= 2) {
        real += __shfl_down_sync(0xffffffff, real, delta);
        imag += __shfl_down_sync(0xffffffff, imag, delta);
    }
    if (lane == 0) output[row * rays + ray] = complex<double>(real, imag);
}
