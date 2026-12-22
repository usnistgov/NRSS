"""Small host-side release policy tests. Real GPU coverage is separate."""
import pytest

from NRSS.morphology import Morphology
from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime


def _runtime(monkeypatch):
    obj = object.__new__(Morphology)
    rt = CupyRsoxsBackendRuntime()
    obj._backend_runtime = rt
    obj._backend_runtime_state = {"prepared": True, "_private_probe": object()}
    obj._backend_result = obj.scatteringPattern = obj.scattering_data = object()
    obj._simulated = obj._results_locked = True
    obj._backend_timings = {"sentinel": 1}
    trace = []
    monkeypatch.setattr(rt, "_clear_process_global_cupy_state", lambda: trace.append("kernels"))
    monkeypatch.setattr(rt, "_drain_cupy_memory_pools", lambda: trace.append("pools"))
    return obj, trace


def test_warm_release_is_local_and_default_still_purges(monkeypatch):
    obj, trace = _runtime(monkeypatch)
    for _ in range(2):
        obj.release_runtime(preserve_cache=True)
        assert not trace
        assert not obj._backend_runtime_state and not obj._backend_timings
        assert not obj._simulated and not obj._results_locked
        assert obj._backend_result is obj.scatteringPattern is obj.scattering_data is None
    obj.release_runtime()
    obj.release_runtime(preserve_cache=False)
    assert trace == ["kernels", "pools"] * 2


def test_bad_release_policy_cannot_detach_a_good_result(monkeypatch):
    obj, trace = _runtime(monkeypatch)
    result = obj._backend_result
    for value in ("false", 1, None):
        with pytest.raises(TypeError):
            obj.release_runtime(preserve_cache=value)
    with pytest.raises(TypeError):
        obj.release_runtime(True)
    assert obj._results_locked and obj._backend_result is result and not trace


def test_release_failure_still_resets_and_propagates(monkeypatch):
    obj, trace = _runtime(monkeypatch)

    def fail(morphology):
        raise RuntimeError("injected release failure")

    monkeypatch.setattr(obj._backend_runtime, "_release_morphology_owned_cupy_state", fail)
    with pytest.raises(RuntimeError, match="injected release failure"):
        obj.release_runtime(preserve_cache=True)
    assert not trace and not obj._backend_runtime_state
    assert obj._backend_result is None and not obj._results_locked
