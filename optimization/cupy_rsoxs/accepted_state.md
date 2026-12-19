# Accepted `cupy-rsoxs` State

Open this file when you need the current maintained optimization state.

For new work, use the [prioritized speed tickets](speed_tickets/README.md).
If you need benchmark commands or acceptance gates, go to `benchmarking_guide.md`.

## Current source path

`tensor_coeff` is the maintained compact R2C route for both single-energy
and multi-energy workflows. Historical direct-polarization and energy-basis
selectors redirect to this route. The tiled virtual XYZ policy selects its
plan from shape and output demand at runtime. It can fall back to a scalar
energy path after allocation failure. Beam and shell powder have
specialized projection and reduction paths.

Optical mixing retains the TD37 signed residual and TD39 weak-contrast
corrections. The TD38 forward policy omits the unsupported diffuse origin
while preserving neighboring observations. The ZP08 sphere reference
compares unscaled intensities with Fourier-specific signed support.
See the [current behavior](backend_spec.md#maintained-behavior) and
[final TD handoff](final_td_handoff.md) for the active convention.

## Earlier qualification record

This record preserves the optimized paths and defaults at the time of
those experiments.

### Execution paths at the earlier milestone

- `tensor_coeff`
  - maintained execution path that reuses tensor transforms across E angles
  - primary optimization target for angle-heavy workloads
- `direct_polarization`
  - per-energy fallback in the normalized runtime contract
  - available explicitly for direct-path comparisons

## Automatic energy-basis reuse

The CuPy default and explicit `tensor_coeff` select the compact real Fourier basis for full-depth FP32 single- and multi-energy scans. Explicit direct polarization follows its per-energy path. Set `energy_basis_mode=None` to select the configured per-energy route. [Qualification](speed_tickets/RESULTS.md#compact-tensor-default-at-all-energy-counts)

The compact tensor route uses a fused projector at each energy and fuses angle weighting, rotation, and accumulation for multiple electric-field directions. [Qualification](speed_tickets/RESULTS.md#s07--combined-compact-projection-and-rotation-qualification)

Peak VRAM can exceed dense tensor for thin models with broad detector coverage. [Memory guidance](../../docs/source/user_guide/cupy_rsoxs_memory.rst)

## Current Accepted Optimizations

### Shared

- Exact-zero `legacy_zero_array` materials now stage only `Vfrac` on both
  maintained execution paths in both supported residency modes:
  - `resident_mode='host'`
  - `resident_mode='device'`
- The device-resident runtime zero-field shortcut is a runtime-view
  optimization only:
  - authoritative `Material.S/theta/psi` fields remain concrete device arrays,
  - the shortcut does not rewrite the material contract to the explicit
    isotropic enum.
- Host-resident float32 anisotropic materials now use standard GPU reusable
  staging in `A2` on both maintained execution paths:
  - stage raw `Vfrac`, `S`, `theta`, `psi`,
  - build `phi_a`, `sx`, `sy`, `sz` on GPU,
  - drop raw staged `S`, `theta`, `psi`,
  - keep `Vfrac + phi_a + sx + sy + sz` as the steady-state runtime layout.
- Detector / projection geometry caching remains part of the accepted runtime.
- Windowed compact tensor runs apply separable Hann factors while generating each real basis field. [Qualification](speed_tickets/RESULTS.md#s07--separable-hann-window-qualification)
- CuPy plans each energy's common-q interpolation indices once and applies the remap to all azimuthal rows in each output chunk. [Qualification](speed_tickets/RESULTS.md#s07--batched-common-q-qualification)

### `tensor_coeff`

- Detector-grid helper path is accepted for both:
  - general-angle projection families
  - aligned `x` / `y` families
- Float32 `Segment B` uses fused isotropic accumulation rather than
  materializing a full-volume `isotropic_term` temporary.

### `direct_polarization`

- Detector-plane direct projection is accepted in the maintained path.
- Detector projection kernels prefer `nvcc` when available and fall back to
  `nvrtc`.
- Constructor-time kernel preload is the accepted default for this path.
- Accepted direct-path defaults are:
  - `kernel_preload_stage='a1'`
  - `igor_shift_backend='nvcc'`
  - `direct_polarization_backend='nvrtc'`
- `Segment C` uses in-place cuFFT plus in-place Igor-order swap.
- Float32 direct-path isotropic work is fused into direct accumulation.
- The current float32 direct-path reusable staging kernel still keeps `Vfrac`
  for fused isotropic accumulation; anisotropic-only kernel splitting remains a
  separate open optimization rather than part of the accepted state.

## Fast Approximation State

- `z_collapse_mode='mean'` exists on both maintained execution paths.
- It remains expert-only rather than a generally recommended default.
- `z_collapse_mode='mean'` does not support the half-input mixed-precision path.
- Approximation-specific details live in `fast_approximations.md`.

## Current Caveats That Still Matter

- The normalized execution path records the per-energy fallback. Use the execution report to confirm the route.
- Cross-backend GPU-memory claims should use host-resident `cupy-rsoxs` as the
  comparison authority.
- Old long-form optimization notes have been archived; do not open them unless
  the compact docs fail to answer a specific historical question.
