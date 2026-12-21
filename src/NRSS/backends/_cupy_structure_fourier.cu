#include <cupy/complex.cuh>

__device__ int wrap(int i, int m) {
    int k = i % m;
    return k < 0 ? k + m : k;
}

template<class T, bool band>
__device__ void gather_rows(
    const complex<T>* grid,
    const int* first, const double* weights, complex<double>* output,
    long long stride, int rays, int mz, int my, int mx, int wz, int wy, int wx, int by_bound, int x_count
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
        const long long key = band
            ? (static_cast<long long>(wrap(y + by_bound, my)) * x_count + x) * mz + z
            : (static_cast<long long>(z) * my + y) * half + x;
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

template<class T>
__global__ void gather(
    const complex<T>* data, const int* first, const double* weights, complex<double>* output,
    long long stride, int rays, int mz, int my, int mx, int wz, int wy, int wx
) {
    gather_rows<T, false>(data, first, weights, output, stride, rays, mz, my, mx, wz, wy, wx, 0, 0);
}

template<class T>
__global__ void gather_band(
    const complex<T>* data, const int* first, const double* weights, complex<double>* output,
    long long stride, int rays, int mz, int my, int mx, int wz, int wy, int wx, int by, int nx
) {
    gather_rows<T, true>(data, first, weights, output, stride, rays, mz, my, mx, wz, wy, wx, by, nx);
}

template<class T>
__global__ void gather_depth(
    const complex<T>* data, const int* lateral, const double* depth, complex<double>* output,
    long long stride, int rays, int nz, int my, int mx, int by, int nx
) {
    const int lane = threadIdx.x % 32;
    const int ray = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = blockIdx.y;
    if (ray >= rays) return;
    int x = wrap(lateral[2 * ray], mx), y = wrap(lateral[2 * ray + 1], my);
    const bool reflect = x > mx / 2;
    if (reflect) {
        x = mx - x;
        y = wrap(-y, my);
    }
    const long long column = (static_cast<long long>(wrap(y + by, my)) * nx + x) * nz;
    const complex<T>* spectrum = data + row * stride + column;
    double real = 0., imag = 0.;
    for (int z = lane; z < nz; z += 32) {
        double sine, cosine;
        sincos(-depth[ray] * (z - (nz - 1) / 2.), &sine, &cosine);
        const double a = spectrum[z].real();
        const double b = reflect ? -spectrum[z].imag() : spectrum[z].imag();
        real += a * cosine - b * sine;
        imag += a * sine + b * cosine;
    }
    for (int delta = 16; delta; delta /= 2) {
        real += __shfl_down_sync(0xffffffff, real, delta);
        imag += __shfl_down_sync(0xffffffff, imag, delta);
    }
    if (lane == 0) output[row * rays + ray] = complex<double>(real, imag);
}
