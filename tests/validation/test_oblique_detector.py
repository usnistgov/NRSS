"""Independent unit-ray and Fourier-lattice controls for the oblique Born solver."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NRSS import QField
from NRSS._beam import BeamFrame
from NRSS._detector_geometry import DetectorGeometry, normalize_detector
from NRSS.backends.contracts import BackendOptionError, normalize_backend_options
from NRSS.morphology import Material, Morphology


ENERGIES = (283., 310.)
X, Y, Z = np.eye(3)


@pytest.mark.parametrize("degrees", (23., -23., 77., -77.))
def test_lab_frame_signed_tilts(degrees):
    for axis, expected_x in ((X, X), (Y, Rotation.from_rotvec(np.deg2rad(degrees) * Y).apply(X))):
        s = Rotation.from_rotvec(np.deg2rad(degrees) * axis).apply(Z)
        frame = BeamFrame.build(9 * s)
        np.testing.assert_allclose(frame.u, expected_x, atol=2e-15)
        np.testing.assert_allclose(frame.electric_field, expected_x, atol=2e-15)
        np.testing.assert_allclose(np.cross(frame.u, frame.v), s, atol=2e-15)


def test_compound_frame_and_grazing_cases():
    s = Rotation.from_euler("xy", [37., -31.], degrees=True).apply(Z)
    e = np.array([s[2], 0., -s[0]])
    e /= np.linalg.norm(e)
    beam = BeamFrame.build(s, np.cross(s, e), 30.)
    np.testing.assert_allclose(beam.u, e, atol=2e-15)
    np.testing.assert_allclose(beam.electric_field, np.sqrt(3)/2 * np.cross(s, e) - e/2, atol=2e-15)
    assert np.dot(s, beam.electric_field) == pytest.approx(0., abs=2e-15)
    np.testing.assert_allclose(BeamFrame.build([1, 0, 1e-200]).u, [1e-200, 0., -1.], atol=0)
    np.testing.assert_array_equal(BeamFrame.build(-Y).u, X)
    np.testing.assert_array_equal(BeamFrame.build(X, Z).electric_field, Z)
    for direction in (X, [0, 0, 0], [1, np.inf, 0]):
        with pytest.raises(BackendOptionError):
            normalize_backend_options("cupy-rsoxs", {"k_in": direction})
    with pytest.raises(BackendOptionError, match="transverse"):
        normalize_backend_options("cupy-rsoxs", {"k_in": Z, "polarization": Z})


def test_arm_calibration_and_nonuniform_reciprocal_matches():
    s = Rotation.from_euler("x", -23, degrees=True).apply(Z)
    beam = BeamFrame.build(s)
    mount = Rotation.from_euler("y", 19, degrees=True)
    local_u, local_v, normal = mount.apply([beam.u, beam.v, s])
    tilt_u = Rotation.from_rotvec(np.deg2rad(3.) * local_u)
    local_v = tilt_u.apply(local_v)
    tilt_v = Rotation.from_rotvec(np.deg2rad(-9.) * local_v)
    local_u = tilt_v.apply(local_u)
    n = np.cross(local_u, local_v)
    roll = Rotation.from_rotvec(np.deg2rad(17.) * n)
    u, v = roll.apply((local_u, local_v))
    center = 130 * normal + [3., -5., 2.]
    settings = dict(kind="physical", shape_yx=(6, 7), distance_mm=130, pitch_mm=(2., 3.),
                    center_px=(9.25, 3.5), arm_axis_lab=Y, arm_angle_deg=19, tilt_deg=(3, -9),
                    roll_deg=17, offset_mm=(3, -5, 2), pixel_counts=True)
    panel = DetectorGeometry.build(beam, (19, 6, 7), 2.2, normalize_detector(settings))
    y, x = np.indices(panel.shape).reshape(2, -1)
    pos = center + ((x - 9.25) * 2.)[:, None] * u + ((y - 3.5) * 3.)[:, None] * v
    dist = np.linalg.norm(pos, axis=1)
    ray = pos / dist[:, None]
    for energy in ENERGIES:
        k = 2*np.pi*energy/1239.84197
        q, out, valid, omega = panel.rays(energy, np.arange(x.size), np)
        np.testing.assert_allclose(q, k * (ray - s), atol=2e-15)
        np.testing.assert_allclose(np.linalg.norm(k*s+q, axis=1), k, atol=2e-15)
        np.testing.assert_allclose(omega, 6 * (ray @ n) / dist**2, rtol=2e-15)
        assert valid.all()
        a, b = q @ beam.u, q @ beam.v
        w = np.sqrt(k*k - a*a - b*b) - k
        np.testing.assert_allclose(q, a[:, None]*beam.u + b[:, None]*beam.v + w[:, None]*s, atol=2e-15)
    with pytest.raises(ValueError, match="point away"):
        DetectorGeometry.build(beam, (11, 6, 7), 2., normalize_detector(
            {"kind": "physical", "center_mm": [0, 0, -2], "pitch_mm": 2, "pointing": "fixed"},
        ))


def rank_one(shape, director, q_field, contrast_scale=1):
    phi = np.zeros(shape, dtype=np.float32)
    phi[tuple((np.asarray(shape)-1)//2)] = 1
    chi = contrast_scale * (0.09 + 0.027j) * np.array([1., .73])
    ne = np.sqrt(1 + chi)
    optics = {energy: [1-index.real, index.imag, 0., 0.] for energy, index in zip(ENERGIES, ne)}
    if q_field:
        directions = np.broadcast_to(director, (*shape, 3))
        fields = {"Q": QField.from_directors([directions], optical_convention="population")}
    else:
        fields = {"S": np.ones_like(phi), "theta": np.full_like(phi, np.arccos(director[2])),
                  "psi": np.full_like(phi, np.arctan2(director[1], director[0]))}
    materials = {1: Material(1, phi, opt_constants=optics, **fields),
                 2: Material(2, 1-phi, name="vacuum", energies=ENERGIES)}
    return materials, chi


def test_geometry_config_round_trip(tmp_path):
    materials, _ = rank_one((3, 5, 7), Z, False)
    detector = dict(kind="physical", shape_yx=(5, 7), distance_mm=150., pitch_mm=(1.6, 1.3),
                    center_px=(2.25, 3.75), arm_axis_lab=(0., 2., 0.), arm_angle_deg=-7., roll_deg=5.)
    options = dict(k_in=(1., 1., 5.), detector=detector, polarization_angle_deg=28.)
    morph = Morphology(2, materials, PhysSize=2, create_cy_object=False, backend_options=options)
    file = tmp_path / "panel.h5"
    morph.write_to_file(str(file))
    restored = Morphology.load_morph_hdf5(file)
    assert restored.backend_options["detector"] == morph.backend_options["detector"]
    np.testing.assert_allclose(restored.backend_options["k_in"], [1/np.sqrt(27), 1/np.sqrt(27), 5/np.sqrt(27)])
    assert restored.backend_options["polarization_angle_deg"] == 28.


def _run(materials, spacing, options, angles=(0, 0, 0)):
    config = {"Energies": ENERGIES, "EAngleRotation": angles, "WindowingType": 0, "RotMask": 0}
    morph = Morphology(len(materials), materials, PhysSize=spacing, config=config,
                       create_cy_object=False, backend_options=options)
    try:
        return morph.run(stdout=False, stderr=False)
    finally:
        morph.release_runtime()


@pytest.mark.gpu
@pytest.mark.parametrize("q_field", (False, True))
@pytest.mark.parametrize("shape", ((9, 13, 17), (1, 33, 35)))
def test_rank_one_field_rotation_and_susceptibility(q_field, shape):
    pitch = (3., 4.)
    C = np.array([24., 18., 85.])
    settings = dict(kind="physical", shape_yx=(2, 3), center_mm=C, pitch_mm=pitch, pointing="fixed",
                    center_px=(.4, .3))
    y, x = np.indices(settings["shape_yx"])
    pos = C + ((x-.4)*pitch[0])[..., None]*X + ((y-.3)*pitch[1])[..., None]*Y
    outgoing = pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    z_peak = []
    for axis, degrees in ((X, 23.), (Y, -23.), (Y, 23.)):
        rot = Rotation.from_rotvec(np.deg2rad(degrees)*axis)
        s, e = rot.apply([Z, X])
        for director in (Z, X, Y, np.ones(3)/np.sqrt(3)):
            scale = 2 if degrees < 0 else 1
            materials, chi = rank_one(shape, director, q_field, scale)
            panel = _run(materials, 2., dict(k_in=s, detector=settings, interpolation="linear_amplitude"))
            # A single point at the odd-grid origin has unit centered Fourier amplitude.
            # The chosen panel avoids unsupported bins and the solver's repaired DC.
            k = 2*np.pi*np.asarray(ENERGIES)/1239.84197
            peak = ((k*k/(4*np.pi))**2 * abs(chi)**2)[:, None, None]
            expected = peak * (director @ e)**2 * (1 - (outgoing @ director)**2)
            assert np.isfinite(panel.values).all()
            geometry = json.loads(panel.attrs["ray_geometry"])
            assert geometry["thin_axes_ZYX"] == (["Z"] if shape[0] == 1 else [])
            np.testing.assert_allclose(panel.values/peak, expected/peak, rtol=5e-5, atol=2e-8)
            if np.array_equal(director, Z):
                z_peak.append(np.max(panel.values))
                channels = geometry["tensor_components"]
                assert ("zz" in channels) == bool(degrees and np.array_equal(axis, Y))
    assert z_peak[0] < 1e-14 < min(z_peak[1:])


@pytest.mark.gpu
def test_matched_physical_pixel_cutoff_and_single_field():
    shape, spacing, energy = (9, 13, 17), 2., ENERGIES[0]
    s, u, v = Rotation.from_euler("y", 23, degrees=True).apply([Z, X, Y])
    a, b = 3*(2*np.pi/(shape[2]*spacing)), 2*(2*np.pi/(shape[1]*spacing))
    k = energy*2*np.pi/1239.84197
    distance = 120.
    C = distance * (s + (a*u + b*v)/np.sqrt(k*k-a*a-b*b))
    detector = dict(kind="physical", center_mm=C, u_lab=u, v_lab=v, pitch_mm=(2., 3.), shape_yx=(1, 1))
    options = dict(k_in=s, interpolation="linear_intensity")
    materials, _ = rank_one(shape, X, True)
    reciprocal = _run(materials, spacing, options, angles=(27, 0, 27))
    with pytest.warns(UserWarning, match="suppressed"):
        physical = _run(materials, spacing, {**options, "detector": detector, "polarization_angle_deg": 27.},
                        angles=(0, 30, 60))
    assert physical.dims == ("energy", "detector_y", "detector_x")
    expected = reciprocal.values[0, shape[1]//2+2, shape[2]//2+3]
    np.testing.assert_allclose(physical.values[0, 0, 0], expected, rtol=5e-5)
    counts = _run(materials, spacing, {**options, "detector": {**detector, "pixel_counts": True}},
                  angles=(27, 0, 27))
    omega = 6 * (C @ s) / np.linalg.norm(C)**3
    np.testing.assert_allclose(counts.values[0, 0, 0], expected*omega, rtol=5e-5)
    masked = _run(materials, spacing, {**options, "detector": detector, "q_max": .02})
    assert np.isnan(masked).all()
    far = _run(materials, spacing, {**options, "detector": {**detector, "center_mm": -100*u + s}})
    assert np.isnan(far.values).all()


@pytest.mark.parametrize("energy", (284.8, 310.))
def test_grating_order_and_detector_coordinate(energy):
    """Resolve grating orders in the sample frame, including loss of support."""
    shape, spacing = (32, 80, 200), 1.
    k = 2*np.pi*energy/1239.84197
    ny, nx = shape[1:]
    for tilt in (-45., -30., 0., 30., 45.):
        a = np.deg2rad(tilt)
        beam = BeamFrame.build((np.sin(a), 0., np.cos(a)))

        def panel(kind, pointing, **opts):
            settings = normalize_detector(dict(kind=kind, pointing=pointing, **opts))
            return DetectorGeometry.build(beam, shape, spacing, settings)

        fixed = panel("reciprocal", "fixed")
        following = panel("reciprocal", "following")
        for order in (-3, -1, 1, 3):
            g = order*2*np.pi/40.
            pixel = np.array([(ny//2)*nx + nx//2 + 5*order])
            u_q, _, u_ok, _ = following.rays(energy, pixel, np)
            w = np.sqrt(k*k-g*g)-k
            expected_u = [g*np.cos(a)+w*np.sin(a), 0., -g*np.sin(a)+w*np.cos(a)]
            assert u_ok[0]
            np.testing.assert_allclose(u_q[0], expected_u, rtol=0, atol=2e-12)

            q, _, ok, _ = fixed.rays(energy, pixel, np)
            x_out = np.sin(a)+g/k
            assert ok[0] == (abs(x_out) <= 1.)
            if not ok[0]:
                continue
            beta = np.arcsin(x_out)
            expected = [g, 0., k*(np.cos(beta)-np.cos(a))]
            np.testing.assert_allclose(q[0], expected, rtol=0, atol=2e-12)
            arm = panel("physical", "following", shape_yx=(1, 1), pitch_mm=.1,
                        distance_mm=150., arm_axis_lab=Y, arm_angle_deg=np.rad2deg(beta-a))
            hit, _, supported, _ = arm.rays(energy, np.array([0]), np)
            assert supported[0]
            np.testing.assert_allclose(hit[0], expected, rtol=0, atol=2e-12)
            if tilt == 30. and order == 1:
                centers = 40.*np.arange(-2, 3)
                np.testing.assert_allclose(abs(np.exp(-1j*hit[0, 0]*centers).sum())**2, 25.)
                assert abs(np.exp(-1j*u_q[0, 0]*centers).sum())**2 < 2.
