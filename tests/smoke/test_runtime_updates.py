"""Runtime ownership and replacement of an Euler S field."""

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology


def specimen(*, xp=np, resident="host", ownership="borrow", chunk=1, s=None):
    shape = (7, 18, 22)
    z, y, x = np.indices(shape)
    fraction = np.where((z < 5) & (y > 3) & (y < 12) & (x > z + 2) & (x < 14), 0.65, 0.).astype(np.float32)
    energies = [276., 285., 296.]
    s = xp.asarray((0.12 + x * 0.01).astype(np.float32)) if s is None else s
    optics = {e: [0.004 + (e - 285) * 4e-5, 0.005, 0.001, 0.0005] for e in energies}
    materials = {
        1: Material(1, Vfrac=xp.asarray(fraction), S=s,
                    theta=xp.asarray((0.45 + 0.04 * z).astype(np.float32)),
                    psi=xp.asarray((0.26 + 0.03 * y + 0.07 * x).astype(np.float32)),
                    energies=energies, opt_constants=optics),
        2: Material(2, Vfrac=xp.asarray(1 - fraction), S=SFieldMode.ISOTROPIC, energies=energies,
                    opt_constants={e: [0.] * 4 for e in energies}),
    }
    return Morphology(
        2, materials=materials, PhysSize=2.5, resident_mode=resident,
        ownership_policy=ownership, input_policy="strict",
        backend_options={"result_chunk_size": chunk},
        config={"EAngleRotation": [13., 10., 33.]},
    )


@pytest.mark.gpu
@pytest.mark.parametrize(("resident", "ownership", "chunk"), (
    ("host", "borrow", 1), ("host", "copy", 2), ("device", "borrow", 2), ("device", "copy", 1),
))
def test_update_s_preserves_retained_result_and_matches_fresh(resident, ownership, chunk, monkeypatch):
    cp = pytest.importorskip("cupy")
    xp = np if resident == "host" else cp
    morph = specimen(xp=xp, resident=resident, ownership=ownership, chunk=chunk)
    material = morph.materials[1]
    untouched = tuple(getattr(material, name) for name in ("Vfrac", "theta", "psi", "opt_constants"))
    a = morph.run(stdout=False, stderr=False, return_xarray=False)
    a_snapshot = a.to_xarray().copy(deep=True)
    old_s = material.S
    invalid = xp.full_like(old_s, np.nan)
    with pytest.raises(ValueError, match="finite values"):
        morph.update_S(1, invalid)
    assert material.S is old_s
    assert morph.scatteringPattern is a
    z, y, x = np.indices(old_s.shape)
    new_s = xp.asarray((0.85 - 0.055 * z - 0.02 * (x % 5)).astype(np.float32))
    morph.update_S(1, new_s)
    assert (material.S is new_s) == (ownership == "borrow")
    assert morph.scatteringPattern is None
    assert all(getattr(material, name) is value for name, value in zip(("Vfrac", "theta", "psi", "opt_constants"), untouched))

    def fail(*args, **kwargs):
        raise RuntimeError("injected solve failure")

    with monkeypatch.context() as patch:
        patch.setattr(morph._backend_runtime, "_run_energy_from_basis", fail)
        with pytest.raises(RuntimeError, match="injected solve failure"):
            morph.run(stdout=False, stderr=False)
    assert morph.scatteringPattern is None
    assert not morph.simulated

    b = morph.run(stdout=False, stderr=False)
    fresh = specimen(xp=xp, resident=resident, ownership=ownership, chunk=chunk, s=new_s)
    expected = fresh.run(stdout=False, stderr=False)
    np.testing.assert_array_equal(b, expected)
    assert np.nanmax(np.abs(b - a_snapshot)) > np.nanmax(a_snapshot) * 0.01
    morph.release_runtime()
    morph.release_runtime()
    fresh.release_runtime()
    np.testing.assert_array_equal(a.to_xarray(), a_snapshot)


@pytest.mark.gpu
def test_alternating_s_updates_keep_live_allocations_bounded():
    cp = pytest.importorskip("cupy")
    morph = specimen(xp=cp, resident="device", chunk=2)
    s = morph.materials[1].S.copy()
    patterns = (s, cp.full_like(s, 0.72))
    live = []
    for index in range(25):
        morph.update_S(1, patterns[index % 2])
        morph.run(stdout=False, stderr=False)
        cp.cuda.get_current_stream().synchronize()
        live.append(cp.get_default_memory_pool().used_bytes())
    print("live CUDA pool bytes", live)
    assert max(live[2:]) == min(live[2:])
    morph.release_runtime()


@pytest.mark.gpu
def test_borrowed_edits_rebuild_spatial_basis_and_match_fresh():
    cp = pytest.importorskip("cupy")
    shape = (7, 18, 22)
    borrowed = np.zeros(shape, dtype=np.float32)
    morph = specimen(s=borrowed)
    morph._set_private_backend_timing_segments(("energy",))
    a = morph.run(stdout=False, stderr=False)
    # External writes bypass Material.__setattr__.
    borrowed[1:6, 3:14, 4:9] = 0.83
    b = morph.run(stdout=False, stderr=False)
    reference = specimen(s=borrowed.copy())
    expected = reference.run(stdout=False, stderr=False)
    np.testing.assert_array_equal(b, expected)
    assert not np.array_equal(a.values, b.values, equal_nan=True)
    assert morph.backend_timings["execution"]["basis_builds"] == 1

    morph.invalidate_runtime()
    assert not morph.simulated
    # Change composition in place, one optical coefficient, pitch, energy grid,
    # and electric-field orientations. Compare with an independently bound model.
    for current in (morph, reference):
        current.invalidate_runtime()
        current.materials[1].Vfrac[2:5] *= 0.75
        current.materials[2].Vfrac[...] = 1 - current.materials[1].Vfrac
        current.materials[1].opt_constants[285.][0] += 0.001
        current.PhysSize *= 1.03
        current.Energies = [285., 296.]
        current.EAngleRotation = [8., 1., 8.]
    c = morph.run(stdout=False, stderr=False)
    expected_c = reference.run(stdout=False, stderr=False)
    np.testing.assert_array_equal(c, expected_c)
    np.testing.assert_array_equal(c.energy, [285., 296.])
    assert cp.get_default_memory_pool().used_bytes() > 0
    morph.release_runtime()
    reference.release_runtime()
