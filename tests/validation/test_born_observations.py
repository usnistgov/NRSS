"""Pose observations use one laboratory field and preserve individual exposures."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NRSS import SFieldMode
from NRSS.backends.contracts import BackendOptionError, normalize_backend_options
from NRSS.morphology import Material, Morphology
from NRSS.observations import pose_q


def sample(options, *, scalar=False, shape=(5, 7, 9)):
    z, y, x = np.indices(shape, dtype=np.float32)
    phi = (1 + (x + 2*y + 3*z) % 13) / 16
    energies = [276., 289.]
    optic = {e: [.014, .005, .003, .001] for e in energies}
    orientation = dict(S=.35 + .2 * phi, theta=.15 + phi, psi=.24 + x / 6)
    if scalar:
        orientation = dict(S=SFieldMode.ISOTROPIC)
        optic = {e: [e*4e-5, .001] * 2 for e in energies}
    materials = {
        1: Material(1, phi, energies=energies, opt_constants=optic, **orientation),
        2: Material(2, 1-phi, name="vacuum", energies=energies),
    }
    return Morphology(len(materials), materials, PhysSize=1.6,
                      config=dict(Energies=energies, WindowingType=0, EAngleRotation=[0., 1., 0.]),
                      backend_options=options)


def solve(options, **kwargs):
    model = sample(options, **kwargs)
    try:
        return model.run(stdout=False, stderr=False)
    finally:
        model.release_runtime()


@pytest.mark.cpu
@pytest.mark.parametrize("options", [
    {"sample_rotation_axis": [0, 0, 1]},
    {"sample_rotation_angles": [0]},
    {"sample_rotation_axis": [0, 0, 0], "sample_rotation_angles": [0]},
    {"sample_rotation_axis": [0, 0, 1], "sample_rotation_angles": []},
    {"sample_rotation_axis": [0, 0, 1], "sample_rotation_angles": [np.inf]},
    {"sample_rotation_axis": [0, 0, 1], "sample_rotation_angles": [0], "powder": "2d"},
    {"sample_rotation_axis": [0, 0, 1], "sample_rotation_angles": [0], "result_layout": "i_only"},
])
def test_pose_options_reject_ambiguous_exposures(options):
    with pytest.raises(BackendOptionError):
        normalize_backend_options("cupy-rsoxs", options)


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("interpolation", ["nearest", "linear_intensity", "linear_amplitude"])
def test_pose_frames_equal_separately_rotated_apparatus(interpolation):
    pytest.importorskip("cupy")
    angles = [31., -9., 0., 31., -45.]
    options = dict(
        sample_rotation_axis=(1., 2., -1.), sample_rotation_angles=angles,
        k_in=(.1, 0., 1.), polarization=(0., 1., 0.), interpolation=interpolation,
        detector=dict(kind="physical", distance_mm=110., pitch_mm=(.8, .9), shape_yx=(3, 7),
                      center_px=(3.1, .9), roll_deg=17., tilt_deg=(8., 1.), pixel_counts=True),
    )
    result = solve(options)
    assert result.dims == ("energy", "pose", "detector_y", "detector_x")
    np.testing.assert_array_equal(result.angle_deg, angles)
    np.testing.assert_array_equal(result.values[:, 0], result.values[:, 3])
    geometry = json.loads(result.attrs["ray_geometry"])
    cal, beam = geometry["detector"], geometry["beam"]
    axis = np.array([1., 2., -1.]) / np.sqrt(6.)
    np.testing.assert_allclose(geometry["sample_rotation_axis_lab"], axis, atol=1e-15)
    for i in (0, 1, 2, 4):
        rotation = Rotation.from_rotvec(axis * np.deg2rad(angles[i])).as_matrix()
        lab_geometry = dict(kind="physical", center_mm=np.array(cal["center_mm_lab"]) @ rotation,
                            u_lab=np.array(cal["u_lab"]) @ rotation, v_lab=np.array(cal["v_lab"]) @ rotation,
                            shape_yx=(3, 7), pitch_mm=(.8, .9), center_px=(3.1, .9), pixel_counts=True)
        expected = solve(dict(k_in=np.array(beam["k_in"]) @ rotation,
                              polarization=np.array(beam["electric_field_lab"]) @ rotation,
                              interpolation=interpolation, detector=lab_geometry))
        np.testing.assert_array_equal(np.isfinite(result.isel(pose=i)), np.isfinite(expected))
        np.testing.assert_allclose(result.isel(pose=i), expected, rtol=8e-6, atol=0)
        point = np.array(cal["center_mm_lab"]) + result.u_mm[4].item() * np.array(cal["u_lab"])
        point += result.v_mm[2].item() * np.array(cal["v_lab"])
        q = 2*np.pi*289./1239.84197 * (point/np.linalg.norm(point) - np.array(beam["k_in"]))
        np.testing.assert_allclose(pose_q(result, energy_index=1, pose_index=i, rows=2, columns=4),
                                   (q @ rotation).reshape(1, 1, 3), rtol=0, atol=2e-14)


@pytest.mark.gpu
def test_pose_chunk_and_single_exposure_lifecycle(monkeypatch):
    cp = pytest.importorskip("cupy")
    from NRSS.backends import _cupy_observations

    options = {"interpolation": "linear_amplitude", "sample_rotation_axis": [0., 2., 1.],
               "sample_rotation_angles": [3., 7., -4., 360., 7.]}
    expected = solve(options)
    original = _cupy_observations.build_energy_basis

    def force_split(*args, **kwargs):
        if len(args[4]) > 1 or len(kwargs["ray_plan"].angles) > 2:
            raise cp.cuda.memory.OutOfMemoryError(1, 1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_cupy_observations, "build_energy_basis", force_split)
    result = solve(options)
    np.testing.assert_array_equal(result, expected)
    assert result.dims == ("energy", "pose", "qy", "qx")
    single = sample({**options, "sample_rotation_angles": [7.], "result_residency": "device"})
    try:
        wrapped = single.run(stdout=False, stderr=False, return_xarray=False)
        assert isinstance(wrapped.to_backend_array(), cp.ndarray)
        converted = single.scattering_to_xarray()
    finally:
        single.release_runtime()
    assert converted.sizes["pose"] == 1
    np.testing.assert_array_equal(converted.isel(pose=0), expected.isel(pose=1))
