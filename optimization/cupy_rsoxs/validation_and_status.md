# Validation And Status

Open this file when you need the current maintained `cupy-rsoxs` validation,
path-matrix, and implementation-status picture without reading the archived
repo plan.

If you need benchmark commands or optimization acceptance gates, use
`benchmarking_guide.md` instead.

## Maintained runtime and validation

- The locked CUDA 13 environment uses Python 3.12, CuPy and NRSS native integration.
  The active solver is the compact R2C tensor route.
- Run CPU smoke with `uv run --locked python -m pytest tests/smoke -m "not gpu"`.
  Use `tests/smoke -m gpu` for GPU smoke and `tests/validation` for maintained
  scientific comparisons. Collect the exact checkout before recording a count.
- Coverage includes independent sphere and disk form factors, Bragg lattices,
  CoreShell and MWCNT reference data, signed Fourier projection, registered
  angles, weak optical contrast and powder reduction. It also exercises
  calibrated rays, forward handling, q windows, material HDF5 and runtime
  release.
- Device residency and streaming host results are covered. Validation uses
  one visible GPU per worker. Use the documented legacy selectors for
  historical reproduction.

## Current Open Repo-Level Work

- resident-mode refinement
- segment-targeted optimization
- export timing follow-up
- deeper memory instrumentation
- GPU CI strategy and final gating matrix

## Archived Experiment Note

- Manual GPU graphics-clock thermal tuning was explored as a `cupy-rsoxs`
  experiment and saved on branch `thermal-tuning-spike`.
- Result summary: low requested graphics clocks do slow the workload, but the
  tested medium `direct_polarization` long-run lane did not show a compelling
  sustained-throughput benefit from practical fixed graphics-clock settings
  over the default unlocked behavior.
- The branch is retained so the harness/telemetry work can be revived and
  rebased later if future GPU policy, telemetry, or memory-clock experiments
  justify reopening the study.

## Fast Approximation Status

- Expert-only `z_collapse_mode='mean'` exists on both maintained execution
  paths.
- Approximation-specific support posture and half-input caveats live in
  `fast_approximations.md`.

## Archive Boundary

- The long-form pre-cleanup repo plan is preserved at:
  - `archive/REPO_UPGRADE_PLAN_pre_cleanup.md`
- Do not open that archive unless you need historical implementation detail
  that is intentionally absent from this compact status view.
