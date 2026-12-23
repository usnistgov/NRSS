"""Small, maintained candidate tests for cache lifetime on actual CuPy."""
import numpy as np
import pytest
import xarray as xr

from NRSS import SFieldMode, structure as sf
from NRSS.morphology import Material, Morphology


def _model(zero=False, *, mode="ordinary", borrow=False):
    shape = (12, 16, 16)
    z, y, x = np.indices(shape, dtype=np.float32)
    v = np.ascontiguousarray(.25 + .45 * ((x-8)**2 + (y-6)**2 + (z-5)**2 < 22), dtype=np.float32)
    s = np.zeros_like(v) if zero else np.where(x < 8, .8, .12).astype("f")
    energies = [284.8, 285.4]
    first = Material(1, v, S=s, theta=np.full_like(v, np.pi/2), psi=np.zeros_like(v),
                     energies=energies, opt_constants={e: (.009,.001,.005,.002) for e in energies})
    host = Material(2, 1-v, S=SFieldMode.ISOTROPIC, energies=energies,
                    opt_constants={e: (.003,.0003,.003,.0003) for e in energies})
    options = {"energy_progress_bar": False}
    if mode != "ordinary":
        options["detector"] = dict(kind="physical", pointing="fixed", distance_mm=100.,
                                   shape_yx=(7, 7), pitch_mm=(8., 8.), center_px=(3., 3.))
    if mode == "active":
        options.update(structure_factor=sf.line(spacing_nm=29., repeats=4), structure_host=2)
    return Morphology(2, {1: first, 2: host}, PhysSize=1.,
                      config=dict(Energies=energies, EAngleRotation=[0., 1., 0.], WindowingType=0),
                      backend="cupy-rsoxs", backend_options=options,
                      ownership_policy="borrow" if borrow else "copy")


def _check_signal(before, after):
    x, y = before.values, after.values
    np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
    assert np.nanmax(abs(x-y)) > 1e-5 * np.nanmax(abs(x))


@pytest.mark.gpu
def test_release_preserves_warm_infrastructure_and_rebuilds_ordinary_result(monkeypatch):
    import cupy as cp
    from NRSS.backends import cupy_rsoxs as rt

    m, fresh = _model(), _model(zero=True)
    try:
        material = m.materials[1]
        original_inputs = {name: getattr(material, name) for name in ("Vfrac", "S", "theta", "psi", "opt_constants")}
        m._set_private_backend_timing_segments(("energy",))
        a = m.run(stdout=False, stderr=False)
        execution = m.backend_timings["execution"]
        assert execution["basis_builds"] == 1
        assert execution["routes"] == ["compact_r2c"]
        snapshot = a.copy(deep=True)
        # An unrelated plan makes a broad clear visible even on tiny morphologies.
        cp.fft.rfft(cp.arange(4093, dtype=cp.float32))
        cp.cuda.get_current_stream().synchronize()
        plans = cp.fft.config.get_plan_cache()
        count = plans.get_curr_size()
        workspace = plans.get_curr_memsize()
        kernels = {key: id(v) for key, v in rt._CUPY_KERNEL_CACHE.items()}
        assert count > 0 and workspace > 0 and kernels
        assert m.last_runtime_staging_report
        m.release_runtime(preserve_cache=True)
        assert all(getattr(material, name) is original for name, original in original_inputs.items())
        assert not m.last_runtime_staging_report
        assert not m.last_kernel_backend_report and not m.last_kernel_preload_report
        assert not m._backend_runtime_state and not m._results_locked
        assert m._backend_result is None and m.scatteringPattern is None
        assert plans.get_curr_size() == count and plans.get_curr_memsize() == workspace
        assert kernels == {key: id(v) for key, v in rt._CUPY_KERNEL_CACHE.items()}
        m.update_S(1, np.zeros_like(m.materials[1].S))
        b = m.run(stdout=False, stderr=False)
        xr.testing.assert_identical(b, fresh.run(stdout=False, stderr=False))
        _check_signal(snapshot, b)
        m.update_S(1, original_inputs["S"])
        xr.testing.assert_identical(m.run(stdout=False, stderr=False), snapshot)

        clear_local = m._backend_runtime._release_morphology_owned_cupy_state

        def fail_after_local_cleanup(morphology):
            clear_local(morphology)
            raise RuntimeError("injected release failure")

        with monkeypatch.context() as patch:
            patch.setattr(m._backend_runtime, "_release_morphology_owned_cupy_state", fail_after_local_cleanup)
            with pytest.raises(RuntimeError, match="injected release failure"):
                m.release_runtime(preserve_cache=True)
        assert not m._backend_runtime_state and not m._results_locked
        assert m._backend_result is None
        xr.testing.assert_identical(m.run(stdout=False, stderr=False), snapshot)

        m.release_runtime()
        assert plans.get_curr_size() == plans.get_curr_memsize() == 0
        assert not rt._CUPY_KERNEL_CACHE
        m.release_runtime(preserve_cache=False)
        xr.testing.assert_identical(a, snapshot)
    finally:
        m.release_runtime()
        fresh.release_runtime()


@pytest.mark.gpu
def test_release_preserves_caller_owned_response_and_new_bank_uses_new_fields():
    m, fresh = _model(mode="prepared"), _model(zero=True, mode="prepared")
    factor = sf.line(spacing_nm=29., repeats=4)
    try:
        with sf.prepare(m, host=2) as original:
            old = original.apply(factor)
            snapshot = old.copy(deep=True)
            m.release_runtime(preserve_cache=True)
            m.update_S(1, np.zeros_like(m.materials[1].S))
            with sf.prepare(m, host=2) as changed, sf.prepare(fresh, host=2) as rebuilt:
                assert original.describe()["source_sha256"] != changed.describe()["source_sha256"]
                b = changed.apply(factor)
                xr.testing.assert_identical(b, rebuilt.apply(factor))
                _check_signal(snapshot, b)
            xr.testing.assert_identical(original.apply(factor), snapshot)
        with pytest.raises(RuntimeError, match="closed"):
            original.apply(factor)
        m.release_runtime()
        xr.testing.assert_identical(old, snapshot)
    finally:
        m.release_runtime()
        fresh.release_runtime()


@pytest.mark.gpu
def test_active_sf_release_after_borrowed_edit():
    m = _model(mode="active", borrow=True)
    reference = _model(zero=True, mode="active", borrow=True)
    try:
        first = m.run(stdout=False, stderr=False)
        snapshot = first.copy(deep=True)
        m.release_runtime(preserve_cache=True)
        xr.testing.assert_identical(m.run(stdout=False, stderr=False), snapshot)
        m.materials[1].S.fill(0.)
        m.invalidate_runtime()
        current = m.run(stdout=False, stderr=False)
        _check_signal(first, current)
        xr.testing.assert_identical(current, reference.run(stdout=False, stderr=False))
        xr.testing.assert_identical(first, snapshot)
    finally:
        m.release_runtime()
        reference.release_runtime()
