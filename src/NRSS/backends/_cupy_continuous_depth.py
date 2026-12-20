"""Exact continuous axial sampling on a native, normal-incidence Born panel."""
from functools import lru_cache
import math

import numpy as np

from .._detector_geometry import HC_EV_NM
from ._cupy_energy_basis import build_energy_basis
from ._cupy_rays import FourierRayPlan
from ._cupy_run import _reclaim_workspace, _try_basis


@lru_cache(maxsize=1)
def _depth_kernel(cp):
    return cp.RawKernel(r"""
#include <cupy/complex.cuh>
extern "C" __global__ void evaluate_depth(
    const complex<float>* layers, const complex<float>* coefficients, const double* wave,
    float* result, int first_energy, int energies,
    int nz, int ny, int nx, int rows, double pitch, double dx, double dy) {
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long plane = (long long)ny * nx;
    if (index >= energies * plane) return;
    const int energy = first_energy + index / plane;
    const long long pixel = index % plane;
    const int x = pixel % nx - nx/2;
    const int y = pixel / nx - ny/2;
    const double qx = x * dx, qy = y * dy, k = wave[energy];
    const double r2 = __dadd_rn(__dmul_rn(qx,qx), __dmul_rn(qy,qy));
    const double radicand = __dsub_rn(__dmul_rn(k,k), r2);
    if (radicand < 0.0) {
        result[index] = nanf("");
        return;
    }
    // The denominator form avoids cancellation near forward scattering.
    const double qz = -r2 / (k + sqrt(radicand));
    const double axial = -qz * pitch;
    double si, co, start_i, start_r;
    sincos(axial, &si, &co);
    sincos(0.5 * (pitch * (qx * (nx-1) + qy * (ny-1)) - axial * (nz-1)), &start_i, &start_r);

    const int half_x = nx/2 + 1;
    // Reflect the real spatial row before mixing resonant complex coefficients.
    const int ky = ((x < 0 ? -y : y) + ny) % ny;
    const long long stride = (long long)ny * half_x;
    const long long transverse = ky*half_x + abs(x);
    const complex<float>* optical = coefficients + energy*3*rows;
    float field_r[3] = {0.f, 0.f, 0.f}, field_i[3] = {0.f, 0.f, 0.f};
    for (int row = 0; row < rows; ++row) {
        const complex<float>* l = layers + (long long)row*nz*stride + transverse;
        double ar = 0., ai = 0., wr = start_r, wi = start_i;
        for (int z = 0; z < nz; ++z) {
            const auto a = l[z*stride];
            const double re = a.real(), im = x < 0 ? -a.imag() : a.imag();
            ar += re*wr - im*wi;
            ai += re*wi + im*wr;
            const double next_r = wr*co - wi*si;
            wi = wi*co + wr*si;
            wr = next_r;
        }
        for (int c = 0; c < 3; ++c) {
            const auto coeff = optical[c*rows+row];
            const float re = (float)ar, im = (float)ai;
            field_r[c] += coeff.real()*re - coeff.imag()*im;
            field_i[c] += coeff.real()*im + coeff.imag()*re;
        }
    }
    const float h[3] = {(float)(qx/k), (float)(qy/k), (float)(1. + qz/k)};
    float dot_r = 0.f, dot_i = 0.f;
    for (int c = 0; c < 3; ++c) {
        dot_r += h[c]*field_r[c];
        dot_i += h[c]*field_i[c];
    }
    float power = 0.f;
    for (int c = 0; c < 3; ++c) {
        const float re = field_r[c] - h[c]*dot_r;
        const float im = field_i[c] - h[c]*dot_i;
        power += re*re + im*im;
    }
    const double scale = k*k/(4.*3.14159265358979323846);
    result[index] = power*(float)(scale*scale);
}
""", "evaluate_depth", options=("--std=c++17",))


def run_continuous_depth(runtime, morphology, cp, *, return_xarray):
    morphology._backend_timings = {}
    recorder = runtime._segment_recorder(morphology, cp)
    nz, ny, nx = runtime._shape_tuple(morphology)
    shape = (nz, ny, nx)
    rays = FourierRayPlan.build(morphology, runtime, shape)
    energies = tuple(map(float, morphology.Energies))
    materials = recorder.measure(
        "A2", lambda: runtime._runtime_material_views(morphology, cp, required_components=(0, 1, 2)),
    )

    def build_layers(tile):
        return recorder.measure("basis_build", lambda: build_energy_basis(
            runtime, morphology, cp, materials, tile, None, "compact_r2c", recorder.execution,
            recorder=recorder, raw_dc=True, layer_spectra=True,
        ))

    basis = _try_basis(build_layers, energies, cp)
    if basis is None:
        _reclaim_workspace(cp)
        raise RuntimeError("The continuous-depth layer spectra exceeded GPU memory. Reduce the input grid.")
    if recorder.execution is not None:
        recorder.execution.record_basis(basis)
    host = runtime._result_residency(morphology) == "host"
    allocate = np.empty if host else cp.empty
    result = allocate((len(energies), ny, nx), dtype=np.float32)
    batch = min(2, runtime._result_chunk_size(morphology, energy_count=len(energies)))
    scratch = None
    if host:
        def allocate_tile(width):
            return cp.empty((width, ny, nx), dtype=cp.float32)

        scratch = _try_basis(allocate_tile, batch, cp)
        if scratch is None and batch > 1:
            _reclaim_workspace(cp)
            batch = 1
            scratch = _try_basis(allocate_tile, batch, cp)
        if scratch is None:
            _reclaim_workspace(cp)
            raise RuntimeError("One continuous-depth output plane exceeded GPU memory. Reduce the input grid.")

    waves = cp.asarray([2 * math.pi / (HC_EV_NM / e) for e in energies], dtype=cp.float64)
    kernel = _depth_kernel(cp)
    rows = basis.values.shape[0]
    pitch = float(morphology.PhysSize)
    dx, dy = rays.detector.step_xy
    raw_forward = []
    copies = 0
    for first in range(0, len(energies), batch):
        count = min(batch, len(energies) - first)
        span = slice(first, first + count)
        target = scratch[:count] if host else result[span]
        with recorder.range("D"):
            kernel(((count*ny*nx+127)//128,), (128,),
                   (basis.values, basis.coefficients, waves, target, np.int32(first), np.int32(count),
                    np.int32(nz), np.int32(ny), np.int32(nx), np.int32(rows),
                    np.float64(pitch), np.float64(dx), np.float64(dy)))
            if recorder.execution is not None:
                raw_forward.extend(target[:, ny//2, nx//2].get().tolist())
                recorder.execution.record_tile("continuous_depth", energies[span])
            target[:, ny//2, nx//2] = cp.nan
        if host:
            with recorder.range("d2h"):
                target.get(out=result[span])
            copies += 1

    ray_metadata = {**rays.metadata(), "depth_sampling": "continuous",
                    "interpolation": "none", "forward_origin": "omitted_exact_forward",
                    "forward_fourier_sample": "raw_nonzero"}
    native = runtime._assemble_result(
        morphology, result, energies, ray_metadata=ray_metadata, ray_detector=rays.detector,
        padding_attrs={"forward_origin": "omitted_exact_forward"},
    )
    output = native.to_xarray() if return_xarray else native
    seconds, segments, measurement = recorder.finalize()
    if recorder.selected_segments:
        morphology._backend_timings = {
            "measurement": measurement, "selected_segments": list(recorder.selected_segments),
            "segment_seconds": seconds, "segment_measurements": segments,
        }
        if recorder.execution is not None:
            morphology._backend_timings.update(
                execution=recorder.execution.as_dict(), sample_seconds=recorder.sample_seconds,
                layer_spectra_bytes=basis.values.nbytes, raw_forward_power=raw_forward,
                host_output_copies=copies, host_output_bytes=result.nbytes if host else 0,
            )
    morphology._backend_result = native
    morphology.scatteringPattern = native
    morphology._simulated = True
    morphology._lock_results()
    return output
