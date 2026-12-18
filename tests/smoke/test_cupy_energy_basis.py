"""Check automatic Fourier reuse through the public CuPy morphology API."""

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology


@pytest.mark.parametrize(
    ("options", "mode"),
    [
        ({}, "compact_r2c"),
        ({"execution_path": "tensor_coeff"}, "compact_r2c"),
        ({"execution_path": "direct_polarization"}, "compact_r2c"),
        ({"energy_basis_mode": None}, "compact_r2c"),
    ],
)
def test_energy_basis_defaults_respect_explicit_backend_options(options, mode):
    """The automatic policy is enabled for default and explicit tensor workflows."""
    morphology = Morphology(1, backend="cupy-rsoxs", backend_options=options, create_cy_object=False)
    assert morphology._energy_basis_mode == mode
    assert ("energy_basis_mode" in morphology.backend_options) == ("energy_basis_mode" in options)


@pytest.mark.gpu
@pytest.mark.path_subset("cupy_tensor_coeff")
@pytest.mark.parametrize(
    ("energy_count", "shape"),
    [(1, (1, 24, 28)), (4, (7, 24, 28))],
    ids=["single_energy_single_slice", "energy_scan"],
)
@pytest.mark.parametrize("allocation_failure", [None, "recoverable", "exhausted"])
@pytest.mark.parametrize("exact_closure", [True, False], ids=["exact_pair", "imperfect_pair"])
def test_energy_basis_automatic_dispatch(
    nrss_path, energy_count, shape, allocation_failure, exact_closure, monkeypatch,
):
    """Compact basis dispatch retries allocations without changing the numerical route."""
    cp = pytest.importorskip("cupy")
    from NRSS.backends import _cupy_energy_basis

    attempts = []
    if allocation_failure:
        build = _cupy_energy_basis.build_energy_basis

        def allocation_error(runtime, morph, xp, fields, energies, *args, **kwargs):
            attempts.append(len(energies))
            if allocation_failure == "exhausted" or len(attempts) == 1 or len(energies) > 2:
                raise cp.cuda.memory.OutOfMemoryError(1024, 0)
            return build(runtime, morph, xp, fields, energies, *args, **kwargs)

        monkeypatch.setattr(_cupy_energy_basis, "build_energy_basis", allocation_error)

    energies = [280 + i / 2 for i in range(energy_count)]
    phase = np.zeros(shape, dtype=np.float32)
    inclusion = tuple(slice(n // 4, max(1, n // 2)) for n in shape)
    phase[inclusion] = np.float32(1)
    complement = 1 - phase
    if not exact_closure:
        phase.flat[0] = np.float32(0.75)
        complement.flat[0] = np.nextafter(np.float32(0.25), np.float32(1))
        # Float32 addition rounds this pair to one. The stored pair has a signed defect.
        assert np.all(phase + complement == 1)
        assert np.float64(phase.flat[0]) + complement.flat[0] > 1
    materials = {
        1: Material(
            1, Vfrac=phase, S=SFieldMode.ISOTROPIC, energies=energies,
            opt_constants={e: [0.001 + (e - 280) * 1e-5, 0.0001] * 2 for e in energies},
        ),
        2: Material(
            2, Vfrac=complement, S=SFieldMode.ISOTROPIC, energies=energies,
            opt_constants={e: [0.0] * 4 for e in energies},
        ),
    }
    morphology = Morphology(
        2, materials=materials, PhysSize=2.5, backend=nrss_path.backend,
        input_policy="strict", ownership_policy="borrow",
    )
    try:
        morphology._set_private_backend_timing_segments(("energy",))
        if allocation_failure == "exhausted":
            with pytest.raises(RuntimeError, match=r"ZYX shape .* with one energy.*MiB free"):
                morphology.run(stdout=False, stderr=False, return_xarray=False)
            assert attempts == ([1, 1, 1] if energy_count == 1 else [4, 4, 2, 1])
            assert morphology._backend_result is None
            monkeypatch.setattr(_cupy_energy_basis, "build_energy_basis", build)

        result = morphology.run(stdout=False, stderr=False, return_xarray=False)
        assert result.to_backend_array().shape == (energy_count, *shape[1:])
        assert np.any(result.to_backend_array() > 0)
        assert morphology.materials[1].Vfrac is phase
        report = morphology.backend_timings["execution"]
        assert report["routes"] == ["compact_r2c"]
        assert report["fallback_reasons"] == []
        transforms_per_basis = 1 if exact_closure else 2
        assert report["fft_count"] == transforms_per_basis * report["basis_builds"]
        if allocation_failure == "recoverable":
            assert attempts == ([1, 1] if energy_count == 1 else [4, 4, 2, 2])
            assert report["basis_builds"] == (1 if energy_count == 1 else 2)
            retry_result = result.to_backend_array().copy()
            monkeypatch.setattr(_cupy_energy_basis, "build_energy_basis", build)
            expected = morphology.run(stdout=False, stderr=False, return_xarray=False)
            np.testing.assert_array_equal(retry_result, expected.to_backend_array())
        else:
            assert report["basis_builds"] == 1
    finally:
        morphology.release_runtime()
