"""Independent reciprocal-space controls for the E-angle resampler."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from NRSS.backends._cupy_compact_rotation import rotate_and_accumulate
from NRSS.backends._cupy_q_window import CartesianQWindow, ProjectionDemand
from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime
from NRSS.morphology import Morphology


SHAPES = ((192, 192), (192, 208), (208, 192), (193, 193), (33, 41), (41, 33), (34, 41))
ANGLES = (0, 15, -31, 31, 45, 90)


def model(shape, angles, convention="reciprocal"):
    return SimpleNamespace(
        NumZYX=(1, *shape), EAngleRotation=angles, PhysSize=2.5, RotMask=0,
        backend_options={"rotation_convention": convention}, _backend_runtime_state={},
    )


def q_grid(shape):
    axes = [2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=2.5)) for n in shape]
    qy, qx = np.meshgrid(*axes, indexing="ij")
    return qy, qx, axes[0][1] - axes[0][0], axes[1][1] - axes[1][0]


def source_q(shape, angle):
    qy, qx, _, _ = q_grid(shape)
    theta = np.deg2rad(angle)
    return np.sin(theta) * qx + np.cos(theta) * qy, np.cos(theta) * qx - np.sin(theta) * qy


def sample_coords(shape, angle):
    _, _, dy, dx = q_grid(shape)
    qy, qx = source_q(shape, angle)
    return np.stack((qy / dy + shape[0] // 2, qx / dx + shape[1] // 2))


def production_coords(runtime, morph, shape, xp=np):
    matrix, offset = runtime._rotation_affines(morph, xp, shape)[0]
    indices = np.indices(shape).reshape(2, -1)
    return (matrix @ indices + offset[:, None]).reshape(2, *shape)


def test_rotation_convention_resolves_independently():
    modern = Morphology(1, create_cy_object=False)
    historical = Morphology(1, backend_options={"fourier_order": "legacy_igor"}, create_cy_object=False)
    crossed = Morphology(1, backend_options={"fourier_order": "legacy_igor", "rotation_convention": "reciprocal"},
                         create_cy_object=False)
    assert modern.backend_options["rotation_convention"] == "reciprocal"
    assert historical.backend_options["rotation_convention"] == "legacy_pixel"
    assert crossed.backend_options["rotation_convention"] == "reciprocal"
    assert crossed.backend_options["chi_convention"] == "legacy_igor"
    with pytest.raises(ValueError, match="rotation_convention"):
        Morphology(1, backend_options={"rotation_convention": "invalid"}, create_cy_object=False)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("angle", ANGLES)
def test_rotation_coordinates_ramps_and_fft_origin(shape, angle):
    runtime = CupyRsoxsBackendRuntime()
    m = model(shape, (angle, 0, angle))
    actual = production_coords(runtime, m, shape)
    expected = sample_coords(shape, angle)
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
    mid = tuple(n // 2 for n in shape)
    np.testing.assert_allclose(actual[:, *mid], mid, atol=4e-14, rtol=0)
    qy, qx, _, _ = q_grid(shape)
    want_y, want_x = source_q(shape, angle)
    valid = ((expected[0] > 1) & (expected[0] < shape[0] - 2)
             & (expected[1] > 1) & (expected[1] < shape[1] - 2))
    actual_y = map_coordinates(qy, actual, order=1, prefilter=False)
    actual_x = map_coordinates(qx, actual, order=1, prefilter=False)
    np.testing.assert_allclose(actual_y[valid], want_y[valid], atol=5e-14, rtol=0)
    np.testing.assert_allclose(actual_x[valid], want_x[valid], atol=5e-14, rtol=0)
    np.testing.assert_allclose(np.hypot(actual_x, actual_y)[valid], np.hypot(qx, qy)[valid],
                               atol=5e-14, rtol=0)
    if angle and (shape[0] != shape[1] or shape[0] % 2):
        old = production_coords(runtime, model(shape, m.EAngleRotation, "legacy_pixel"), shape)
        assert np.max(np.abs(old - expected)) > 0.05


def test_signed_marker_and_polarized_gaussian_converge():
    runtime = CupyRsoxsBackendRuntime()
    angle = 31
    theta = np.deg2rad(angle)
    center_x, center_y = 0.35, 0.15
    marker_x = np.cos(theta) * center_x + np.sin(theta) * center_y
    marker_y = -np.sin(theta) * center_x + np.cos(theta) * center_y
    errors = []
    for shape in ((33, 41), (65, 81), (129, 161)):
        qy, qx, dy, dx = q_grid(shape)
        m = model(shape, (angle, 0, angle))
        actual = production_coords(runtime, m, shape)
        marker = np.exp(-((qx - center_x)**2 + (qy - center_y)**2) / 0.018)
        transformed = map_coordinates(marker, actual, order=1, prefilter=False, mode="constant")
        peak = np.unravel_index(np.argmax(transformed), shape)
        assert abs(qx[peak] - marker_x) <= dx
        assert abs(qy[peak] - marker_y) <= dy
        e_dot_q = np.cos(theta) * qx + np.sin(theta) * qy
        polarized = (1 - 0.22 * e_dot_q**2) * np.exp(-(qx*qx + qy*qy) / 0.13)
        expected = (1 - 0.22 * qx*qx) * np.exp(-(qx*qx + qy*qy) / 0.13)
        interior = np.hypot(qx, qy) < 0.7
        observed = map_coordinates(polarized, actual, order=1, prefilter=False)
        errors.append(float(np.sqrt(np.mean((observed[interior] - expected[interior])**2))))
    assert errors[0] > 3 * errors[1] > 9 * errors[2]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", ((192, 208), (193, 193), (33, 41), (34, 41)))
def test_gpu_rotation_real_crop_and_identity(shape):
    cp = pytest.importorskip("cupy")
    from cupyx.scipy import ndimage

    runtime = CupyRsoxsBackendRuntime()
    qy, qx, _, _ = q_grid(shape)
    ramp = (2. + 0.24 * qx - 0.48 * qy).astype(np.float32)
    field = cp.asarray(ramp)
    zero = cp.zeros_like(field)
    # Exercise the same single-angle map in the fused and affine samplers.
    m = model(shape, (-31., 0., -31.))
    plan = runtime._angle_family_plan(m)
    gpu_fused = rotate_and_accumulate(runtime, m, cp, field, field, zero, plan)
    gpu_affine = runtime._rotate_and_accumulate_projection_coefficients(m, cp, ndimage, field, field, zero, plan)
    sample = sample_coords(shape, -31.)
    reference = map_coordinates(ramp, sample, order=1, prefilter=False, mode="constant", cval=np.nan)
    np.testing.assert_array_equal(cp.asnumpy(cp.isfinite(gpu_fused)), np.isfinite(reference))
    np.testing.assert_array_equal(cp.asnumpy(cp.isfinite(gpu_affine)), np.isfinite(reference))
    for gpu in (gpu_fused, gpu_affine):
        np.testing.assert_allclose(cp.asnumpy(gpu), reference, atol=5e-7, rtol=2e-7)

    # The multi-angle crop has a logical grid larger than both crop operands.
    # Origin and halo must agree with projection on the entire padded grid.
    m = model(shape, (0., 15., 45.))
    plan = runtime._angle_family_plan(m)
    window = CartesianQWindow.plan(qy[:, 0], qx[0], [285.], (1, *shape), 0.27, cp)
    demand = ProjectionDemand.plan(runtime, m, cp, shape, window, None)
    assert min(demand.source.origin) > 0 and min(demand.output.origin) > 0
    full = rotate_and_accumulate(runtime, m, cp, field, field, zero, plan)
    source = demand.source.slices
    inputs = [cp.ascontiguousarray(channel[source]) for channel in (field, field, zero)]
    crop = rotate_and_accumulate(runtime, m, cp, *inputs, plan, demand)
    cp.testing.assert_array_equal(crop, full[demand.output.slices])
    expected = np.mean([map_coordinates(ramp, sample_coords(shape, angle), order=1, prefilter=False)
                        for angle in (0, 15, 30, 45)], axis=0)
    np.testing.assert_allclose(cp.asnumpy(crop), expected[demand.output.slices], atol=6e-7, rtol=2e-7)
