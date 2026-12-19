# Final tech-debt handoff

Implementation examined at `7553faab5deddc12895f27a824dada7075fe26d6`. The external qualification report
records the final commit, trial results and exact replay commands.

- TD12 established physical Fourier and registered angles in `881f0e2` and
  `951fcb7`. TD36 repeated the independent comparisons with all 19 reference
  fixture hashes preserved. Later accepted branch revisions use these
  conventions and keep Igor replay available.
- TD31e was replayed as TD41 on ZP08 `dd854ae`. For identity and independent
  +90° X and Y rotations, equal-weight pooling of P and S gave the same
  support for moving-apparatus and active sample rotations. The largest
  pooled sector relative L2 was (5.43 × 10⁻⁸) across the two operators and
  six tested routes. The triad remains a directional screening quadrature.
- TD34's direct 3D shared-grid fix landed in `b303645`. It recovered 8,760
  finite entries on its pinned control. TD34b's large-model peak and timing
  figures apply to its specified q range. TD38 later qualified its positive
  ring support and diffuse origin on the lean route.

## Structure-factor work

Define morphology pitch, signed Fourier support, observation nodes and bin
edges, orientation quadrature, and detector integration independently.
A 52 × 90 grid at 0.4 nm has native radial spacing approximately
0.213600 nm⁻¹. For a separate ideal triangular lattice of 20.93 nm spacing
the first order is 0.346641 nm⁻¹. With 36 repeats along one phase direction
its first zero is only 0.009629 nm⁻¹ away. The nearest native center samples
about 0.145% of peak on the axial cut. Preserve the distinct orders of a
rectangular cell and test integrated area, width, and extinction. Averaging
a finite chain over phase bin Δu gives
`Σₘ (1 − |m|/N) exp(−imu₀) sinc(mΔu/2)` for `|m| < N`,
with `sinc(x) = sin(x)/x`. A full period averages to one.

Build bounded, immutable or generation-verified local responses at physical
observation nodes. Reuse the transforms and local responses from
`_cupy_energy_basis.py` and `_cupy_rays.py` for batched position-only
parameter sweeps. Invalidate when fields, optical table, energy, shape,
metric, origin, polarization, calibration, support, interpolation or
precision changes. Apply directional structure factors before powder and
instrument reduction. Sector powers suffice for a common scalar on an
exact shell. Coherent basis and polydispersity need registered complex
amplitudes before squaring. Keep number-weighted ensemble P and S
independent through remapping and calculate A last. Count each particle
represented in the solved cell once.

The first periodic fixture should select one exact lateral reciprocal order
with continuous finite-depth phase at each Ewald intersection. Reconstruct
reflected real-field XY coefficients before complex depth sums and optical
mixing. Compare explicit replicas, primitive and two-site extinction, and
a sharply integrated finite peak. Leave periodic axes untapered and
unpadded. Track finite motif excess amplitude relative to host, diffuse DC
omission, optical transmission and physical apertures independently.

Keep step 3b optional. For a fractional field with cell columns H, use
`Hᵀq/(2π)` for indices and `2πH⁻ᵀh` for physical reciprocal vectors.
Retain Cartesian tensor, E and k components. Apply the phase anchor and
voxel measure `|det H|/(Nx Ny Nz)` exactly once in the amplitude and
record the metric and periodic axes in cache provenance. Ordinary Cartesian
motifs can use an analytic lattice with their existing voxel metrics.

## Later field solvers

Choose the solver before Born basis construction in `_cupy_run.py`.
Keep the material fields, late optical tables, geometry, polarization
and `_cupy_reduction.py` observable stages reusable. Retain the uniform
term in the unpruned local complex susceptibility action `χ(r,E)·v`,
both independent incident transverse fields and complex radiation before
detection. Start with isotropic 3D multislice and a fixed-trace first
orientation variation. Evaluate the full vector one-way and return steps,
DWBA and preconditioning, then transverse Fourier sources and on-device
Krylov or GMRES with residual-checked reuse for Maxwell. Re-establish the
validity of FFT energy reuse and the diffuse-origin policy for propagation.
