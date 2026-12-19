"""Check powder FFT donors before the optical and angular reductions."""

from dataclasses import replace

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.backends._cupy_powder import build_powder_plan
from NRSS.morphology import Material, Morphology


def _powder_plan(cp, shape, powder="2d", **options):
    energies = [284.7]
    phase = np.zeros(shape, dtype=np.float32)
    phase[0, 0, 0] = 1.
    materials = {
        i: Material(i, field, S=SFieldMode.ISOTROPIC, energies=energies, opt_constants={284.7: optical})
        for i, field, optical in ((1, phase, [.003, .008] * 2), (2, 1 - phase, [0.] * 4))
    }
    model = Morphology(
        2, materials, PhysSize=2., config={"Energies": energies, "EAngleRotation": [0., 1., 0.]},
        backend_options={"powder": powder, "result_layout": "detector", **options},
    )
    try:
        return build_powder_plan(model._backend_runtime, model, cp, shape, energies, "detector", {})
    finally:
        model.release_runtime()


@pytest.mark.gpu
def test_beam_source_only_interpolates_z_on_aligned_fft_nodes():
    cp = pytest.importorskip("cupy")
    shape = (4, 9, 10)
    plan = _powder_plan(cp, shape).endpoint_plan
    assert plan.beam_z_only and plan.flat_powder and not plan.beam_plane
    full = replace(plan, beam_z_only=False, flat_powder=False)
    tile = next(plan.tiles(284.7, cp))
    np.testing.assert_array_equal(cp.asnumpy(tile.fraction[:, 1:]), 0.)
    terms = list(tile.corners(shape, cp, plan.interpolation))
    assert len(terms) == 2
    assert cp.any((terms[0][1] > 0) & (terms[1][1] > 0))
    cp.testing.assert_array_equal(plan.endpoints([284.7], cp), full.endpoints([284.7], cp))

    # Arbitrary rays on the same plan may have fractional lateral offsets.
    q = cp.array([[.21, .13, -.09]])
    custom = plan.tile_for_rays(q, cp.zeros_like(q), cp.ones(1, dtype=bool), None, cp)
    assert not custom.beam_z_only
    weights = cp.stack([w for _, w in custom.corners(shape, cp, plan.interpolation)])
    assert weights.shape == (8, 1)
    assert cp.count_nonzero(weights) == 7  # The origin is omitted.
    assert not _powder_plan(cp, shape, k_in=(.13, -.07, 1.)).endpoint_plan.beam_z_only
    assert not _powder_plan(cp, shape, interpolation="linear_amplitude").endpoint_plan.beam_z_only


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [1, 5])
def test_powder_flat_indices_preserve_omitted_and_unresolved_donors(nz):
    cp = pytest.importorskip("cupy")
    shape = (nz, 6, 5)
    plan = replace(_powder_plan(cp, shape).endpoint_plan, q_max=1.2)
    # Exact DC, tiny displacement, mixed stencil, z-only, invalid, outside FFT, past q_max.
    q = np.array([[0., 0., 0.], [1e-8, 0., 0.], [.3, .2, -.1], [0., 0., -.19],
                  [0., 0., 0.], [8., 0., 0.], [2., 0., 0.]]) * np.pi / np.array(shape[::-1])
    valid = np.arange(len(q)) != 4

    def sample(xp):
        return plan.tile_for_rays(xp.asarray(q), xp.zeros_like(xp.asarray(q)), xp.asarray(valid), None, xp)

    host, device = sample(np), sample(cp)
    np.testing.assert_array_equal(cp.asnumpy(device.reason), [4, 0, 0, 0, 1, 2, 3])
    np.testing.assert_array_equal(cp.asnumpy(device.omit_origin), host.omit_origin)
    np.testing.assert_allclose(cp.asnumpy(device.retained), host.retained, atol=2e-15, rtol=0)
    donors = list(host.corners(shape, np, plan.interpolation))
    np.testing.assert_allclose(np.sum([w for _, w in donors], axis=0), host.reason == 0, rtol=2e-7)
    center = np.array(shape) // 2
    dc = sum(w * (coords == center).all(axis=1) for coords, w in donors)
    np.testing.assert_array_equal(dc, [0, 0, 0, int(nz == 1), 0, 0, 0])

    # Endpoint selection uses an extra slot. Contraction reuses a safe basis index.
    for missing in (np.prod(shape), cp.array([1], dtype=cp.int64)[0]):
        actual = plan._indexed_corners(cp, device, missing)
        for (indices, weight, xyz), (coords, expected) in zip(actual, donors, strict=True):
            assert xyz is None
            linear = np.ravel_multi_index(coords.T, shape)
            np.testing.assert_array_equal(cp.asnumpy(indices), np.where(expected != 0, linear, int(missing)))
            np.testing.assert_array_equal(cp.asnumpy(weight), expected)


def test_bounded_fourier_endpoints_match_dense_signed_union():
    from NRSS.backends._cupy_endpoints import collect_endpoints

    sentinel = 4096
    blocks = [np.array(ids, dtype=np.int64) for ids in (
        (12, 12, sentinel, 3000), (sentinel,), (0, 17, 12), (4095, 17),
    )]
    bounded = collect_endpoints(np, sentinel, iter(blocks), maximum_visits=10)
    dense = collect_endpoints(np, sentinel, iter(blocks), maximum_visits=sentinel)
    np.testing.assert_array_equal(bounded, [0, 12, 17, 3000, 4095])
    np.testing.assert_array_equal(bounded, dense)

    wide_sentinel = 2**36
    wide = np.array([wide_sentinel, 2**32 + 7, 7, wide_sentinel - 1], dtype=np.int64)
    union = collect_endpoints(np, wide_sentinel, iter((wide,)), maximum_visits=wide.size)
    np.testing.assert_array_equal(union, [7, 2**32 + 7, wide_sentinel - 1])
