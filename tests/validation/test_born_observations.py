"""Independent controls for pose scans and intrinsic Born observations."""
import json

import h5py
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


@pytest.mark.gpu
def test_observation_reuses_only_the_current_spatial_rows():
    options = dict(sample_rotation_axis=(0., 1., 0.), sample_rotation_angles=[-21., 9., -21.],
                   interpolation="linear_amplitude")
    model = sample(options)
    original = model.run(stdout=False, stderr=False)
    saved = original.values.copy()
    model.release_runtime()
    update = np.full(model.NumZYX, .81, dtype=np.float32)
    model.update_S(1, update)
    fresh = sample(options)
    fresh.update_S(1, update)
    try:
        changed = model.run(stdout=False, stderr=False)
        expected = fresh.run(stdout=False, stderr=False)
    finally:
        model.release_runtime()
        fresh.release_runtime()
    np.testing.assert_array_equal(changed, expected)
    np.testing.assert_array_equal(original, saved)
    assert np.nanmax(abs(changed.values-saved)) > 1e-3*np.nanmax(saved)


@pytest.mark.cpu
@pytest.mark.parametrize("extra", [
    {"interpolation": "linear_intensity"},
    {"k_in": (0, 0, 1)},
    {"powder": "3d"},
    {"virtual_z_pad_to": 8, "virtual_pad_material": 1},
])
def test_intrinsic_section_rejects_ray_and_fill_options(extra):
    options = dict(detector=dict(kind="fourier_section", plane="xz", qx=[0.], qz=[0.], quantity="tensor"))
    with pytest.raises(BackendOptionError):
        normalize_backend_options("cupy-rsoxs", {**options, **extra})


@pytest.mark.cpu
@pytest.mark.parametrize("kind", ["pose", "section"])
def test_hdf5_observation_coordinates_round_trip(kind, tmp_path):
    from NRSS._morphology_hdf5 import OBSERVATIONS_GROUP, read_metadata

    axis = np.array([0., 3., 0.])
    angles = np.resize(np.array([31., -9., 0., 360., -9.]), 9000)
    qx = np.linspace(.5, -.4, angles.size)
    if kind == "pose":
        options = dict(sample_rotation_axis=axis, sample_rotation_angles=angles,
                       detector=dict(kind="physical", shape_yx=(3, 7), distance_mm=100., pitch_mm=.2))
        key, reference = "sample_rotation_angles", angles.copy()
    else:
        options = dict(detector=dict(kind="fourier_section", plane="xz", quantity="tensor",
                                     qx=qx, qz=[-.1, .2], qy=-.07))
        key, reference = "qx", qx.copy()
    model = sample(options)
    axis[:] = 0.
    angles[:] = 0.
    qx[:] = 0.
    path = tmp_path / "observations.h5"
    model.write_to_file(path)
    with h5py.File(path) as f:
        dataset = f[f"{OBSERVATIONS_GROUP}/backend_options_effective/{key}"]
        np.testing.assert_array_equal(dataset[()], reference)
        requested = read_metadata(f)["backend_options_requested"]
        requested = requested if kind == "pose" else requested["detector"]
        np.testing.assert_array_equal(requested[key], reference)
    restored = Morphology.load_morph_hdf5(path)
    assert restored.backend_options == model.backend_options
    effective = restored.backend_options
    effective = effective if kind == "pose" else effective["detector"]
    np.testing.assert_array_equal(effective[key], reference)


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("rot_mask", [0, 1])
def test_ordered_poses_reconstruct_sample_normal_powder(rot_mask):
    count = 24
    axis = [0., 0., 1.]
    panel = dict(kind="physical", shape_yx=(21, 31), distance_mm=20., pitch_mm=(6., 6.),
                 center_px=(14.25, 8.9))
    options = dict(detector=panel, k_in=(.17, 0., 1.), polarization_angle_deg=31.,
                   interpolation="linear_amplitude")
    stack = solve(dict(**options, sample_rotation_axis=axis,
                       sample_rotation_angles=np.arange(count) * (360. / count)), shape=(5, 3, 9))
    powder = sample(dict(**options, powder="2d", powder_axis="sample_normal",
                         powder_normal=axis, powder_azimuth_samples=count), shape=(5, 3, 9))
    powder.RotMask = rot_mask
    try:
        result = powder.run(stdout=False, stderr=False)
    finally:
        powder.release_runtime()
    valid = np.isfinite(stack.values).sum(axis=1)
    assert np.any(valid == count) and np.any((valid > 0) & (valid < count))
    cutoff = 1 if rot_mask else count
    expected = np.full(result.shape, np.nan, dtype=np.float64)
    np.divide(np.nansum(stack.values, axis=1, dtype=np.float64), valid,
              where=valid >= cutoff, out=expected)
    np.testing.assert_array_equal(np.isfinite(result), np.isfinite(expected))
    np.testing.assert_allclose(result, expected, rtol=8e-6)


def direct_scalar_section(model, points, *, logical_shape=None, origin_index=None):
    """Explicit sums at each signed interpolation donor, including raw DC."""
    occupied = np.asarray(model.NumZYX)
    shape = occupied if logical_shape is None else np.asarray(logical_shape)
    pitch = model.PhysSize
    offset = (shape - occupied) // 2
    center = offset + (occupied - 1) / 2 if origin_index is None else origin_index
    positions = np.indices(occupied).reshape(3, -1).T + offset - center
    xyz = (positions * pitch)[:, ::-1]
    material = model.materials[1]
    logical = points[:, ::-1]*shape*pitch/(2*np.pi) + shape//2
    legal = ((logical >= 0) & (logical <= shape - 1)).all(axis=-1)
    result = np.full((len(model.Energies), len(points)), complex(np.nan, np.nan))
    from itertools import product

    for i, loc in enumerate(logical):
        if not legal[i]:
            continue
        lower = np.floor(loc).astype(int)
        frac = loc - lower
        raw = 0j
        for corner in product((0, 1), repeat=3):
            choose = np.asarray(corner, dtype=bool)
            weight = np.where(choose, frac, 1-frac).prod()
            if weight == 0:
                continue
            donor = ((lower + corner - shape//2) * (2*np.pi/(shape*pitch)))[::-1]
            raw += weight * np.sum(material.Vfrac.ravel() * np.exp(-1j * (xyz @ donor))) * pitch**3
        for eidx, energy in enumerate(model.Energies):
            delta, beta = material.opt_constants[energy][:2]
            result[eidx, i] = raw * (complex(1-delta, beta)**2 - 1)
    return result


@pytest.mark.gpu
@pytest.mark.physics_validation
def test_intrinsic_affine_section_registered_tensor_and_quantities():
    u = np.array([1, 2, -1]) / np.sqrt(6.)
    v = np.array([1, 0, 1]) / np.sqrt(2.)
    origin = np.array([.07, .01, -.12])
    qu, qv = np.array([.38, .12, -.24]), np.array([-.2, .13])
    detector = dict(kind="fourier_section", plane="affine", quantity="tensor",
                    origin_q=origin, u=u, v=v, qu=qu, qv=qv)
    model = sample({"detector": detector}, scalar=True)
    points = origin + qv[:, None, None]*v + qu[None, :, None]*u
    ref = direct_scalar_section(model, points.reshape(-1, 3)).reshape(2, 2, 3)
    try:
        tensor = model.run(stdout=False, stderr=False)
    finally:
        model.release_runtime()
    assert tensor.dims == ("energy", "qv", "qu", "component")
    assert tensor.attrs["units"] == "nm^3"
    meta = json.loads(tensor.attrs["fourier_section"])
    assert meta["origin"] == "occupied_voxel_center"
    assert meta["origin_index_zyx"] == [2., 3., 4.]
    assert meta["pad_offsets_zyx"] == [0, 0, 0]
    np.testing.assert_array_equal(tensor.qu, qu)
    np.testing.assert_array_equal(tensor.qv, qv)
    for key in ("xx", "yy", "zz"):
        np.testing.assert_allclose(tensor.sel(component=key), ref, rtol=4e-6, atol=2e-7)
    np.testing.assert_array_equal(tensor.sel(component=["xy", "xz", "yz"]), 0)
    det = dict(kind="fourier_section", plane="xz", qx=[0., .18], qz=[0., .15])
    scalar = solve({"detector": {**det, "quantity": "scalar_power"}}, scalar=True)
    field = solve({"detector": {**det, "quantity": "field_power", "field_xyz": [3, 0, 4]}}, scalar=True)
    tensor_power = solve({"detector": {**det, "quantity": "tensor_power"}}, scalar=True)
    np.testing.assert_allclose(field, scalar, rtol=2e-6)
    np.testing.assert_allclose(tensor_power, 3*scalar, rtol=2e-6)
    with pytest.raises(ValueError, match="requires a scalar response"):
        solve({"detector": {**det, "quantity": "scalar_power"}})


@pytest.mark.gpu
@pytest.mark.physics_validation
def test_intrinsic_origin_q_cap_and_vacuum_padding():

    det = dict(kind="fourier_section", plane="xz", qx=[0., .2, .4, 10.], qz=[0.], quantity="tensor")
    opt = {"detector": det}
    model = sample(opt, scalar=True)
    ref = direct_scalar_section(model, np.array([[qx, 0., 0.] for qx in det["qx"]]))
    try:
        native = model.run(stdout=False, stderr=False)
    finally:
        model.release_runtime()
    np.testing.assert_allclose(native.sel(component="xx")[:, 0], ref, rtol=5e-6, atol=2e-7)
    assert np.isnan(native.values[:, 0, -1].real).all() and np.isnan(native.values[:, 0, -1].imag).all()
    cutoff = solve({**opt, "q_max": np.nextafter(.2, 0.)}, scalar=True)
    np.testing.assert_array_equal(cutoff.values[:, :, :1], native.values[:, :, :1])
    assert np.isnan(cutoff.values[:, 0, 1:]).all()
    for pad in ({"virtual_z_pad_to": 12}, {"virtual_z_pad_to": 10, "virtual_z_method": "residues"},
                {"virtual_3d_pad_to": (10, 14, 18)}):
        padded = solve({**opt, **pad}, scalar=True)
        np.testing.assert_allclose(padded.values[:, 0, 0], native.values[:, 0, 0], rtol=2e-6, atol=2e-7)
        assert padded.attrs["forward_origin"] == "raw"


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("shape,singleton", [((5, 1, 9), "y"), ((5, 7, 1), "x")])
def test_virtual_singleton_sections_match_literal_padding(shape, singleton):
    lateral = "x" if singleton == "y" else "y"
    detector = dict(kind="fourier_section", plane=lateral + "z", quantity="tensor",
                    **{"q" + lateral: [-.3, 0., .3], "qz": [-.2, 0., .2]})
    options = {"detector": detector}
    occupied = sample(options, scalar=True, shape=shape)
    for target, virtual in (
        ((15, *shape[1:]), {"virtual_z_pad_to": 15}),
        ((15, *shape[1:]), {"virtual_z_pad_to": 15, "virtual_z_method": "residues"}),
        ((10, 1, 14) if singleton == "y" else (10, 12, 1),
         {"virtual_3d_pad_to": (10, 1, 14) if singleton == "y" else (10, 12, 1)}),
    ):
        before = [(m-n)//2 for n, m in zip(shape, target)]
        widths = tuple((b, m-n-b) for n, m, b in zip(shape, target, before))
        material = occupied.materials[1]
        phi = np.pad(material.Vfrac, widths)
        energies = occupied.Energies
        literal = Morphology(
            2, {1: Material(1, phi, SFieldMode.ISOTROPIC, energies=energies,
                           opt_constants=material.opt_constants),
                2: Material(2, 1-phi, name="vacuum", energies=energies)},
            PhysSize=occupied.PhysSize, config=dict(Energies=energies, WindowingType=0),
            backend_options=options,
        )
        try:
            expected = literal.run(stdout=False, stderr=False)
        finally:
            literal.release_runtime()
        actual = solve({**options, **virtual}, scalar=True, shape=shape)
        if all((m - n) % 2 == 0 for m, n in zip(target, shape)):
            np.testing.assert_allclose(actual, expected, rtol=6e-6, atol=2e-7)
        else:
            lateral_q, qz = np.meshgrid(detector["q" + lateral], detector["qz"])
            zero = np.zeros_like(lateral_q)
            qx, qy = (lateral_q, zero) if lateral == "x" else (zero, lateral_q)
            points = np.stack((qx, qy, qz), axis=-1).reshape(-1, 3)
            anchor = np.asarray(before) + (np.asarray(shape) - 1) / 2
            for output, ref in (
                (expected, direct_scalar_section(literal, points)),
                (actual, direct_scalar_section(occupied, points, logical_shape=target)),
                (actual, direct_scalar_section(literal, points, origin_index=anchor)),
            ):
                np.testing.assert_allclose(output.sel(component="xx").values.reshape(ref.shape),
                                           ref, rtol=6e-6, atol=2e-7)
            meta = json.loads(actual.attrs["fourier_section"])
            assert meta["origin"] == "occupied_voxel_center"
            assert meta["origin_index_zyx"] == anchor.tolist()
            assert meta["pad_offsets_zyx"] == before
        displaced = solve({"detector": {**detector, "q" + singleton: .01}, **virtual}, scalar=True, shape=shape)
        assert np.isnan(displaced.values).all()


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("occupied,logical", [(5, 8), (6, 9)])
def test_intrinsic_centered_voxels_keep_phase_on_odd_padding(occupied, logical):
    pitch = 1.5
    shape = (3, 3, occupied)
    phi = np.zeros(shape, dtype=np.float32)
    phi[1, 1, (occupied-1)//2 : occupied//2+1] = 1
    energy = 285.
    step = 2*np.pi/(logical*pitch)
    bins = np.array([-1.5, -1., 0., 1., 1.5])
    section = dict(kind="fourier_section", plane="xy", qx=bins*step, qy=[0.], quantity="tensor")
    mats = {
        1: Material(1, phi, SFieldMode.ISOTROPIC, energies=[energy],
                    opt_constants={energy: [.003, .002]*2}),
        2: Material(2, 1-phi, name="vacuum", energies=[energy]),
    }
    model = Morphology(2, mats, PhysSize=pitch, config=dict(Energies=[energy], WindowingType=0),
                       backend_options=dict(detector=section, virtual_3d_pad_to=(3, 3, logical)))
    try:
        values = model.run(stdout=False, stderr=False).sel(component="xx").values.ravel()
    finally:
        model.release_runtime()
    distances = (np.flatnonzero(phi[1, 1]) - (occupied-1)/2)*pitch
    nodes = np.arange(-2, 3)
    donors = np.mean(np.exp(-1j*step*nodes[:, None]*distances), axis=1)
    normalized = values / values[2]
    np.testing.assert_allclose(normalized, np.interp(bins, nodes, donors.real), atol=3e-6, rtol=0)
    if occupied == 5:
        assert abs(normalized[3] - 1)**2/4 <= 1e-10
        np.testing.assert_allclose(abs(normalized[3] + 1)**2/4, 1, rtol=3e-6)


@pytest.mark.gpu
@pytest.mark.physics_validation
def test_intrinsic_rotated_and_shifted_tensor_preserves_coherent_field():
    model = sample({}, shape=(5, 5, 5))
    mat = model.materials[1]
    pitch = model.PhysSize
    turn = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    shift = np.array([1.3, -.5, 2.0])*pitch
    q = (2*np.pi/(8*pitch))*np.array([1., 0., -1.])
    incident = np.array([1., 0., 0.])
    xyz = ((np.indices((5, 5, 5)).reshape(3, -1).T - 2) * pitch)[:, ::-1]
    direction = np.stack((np.sin(mat.theta)*np.cos(mat.psi), np.sin(mat.theta)*np.sin(mat.psi),
                          np.cos(mat.theta)), axis=-1)
    pair = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))

    def field_solve(point):
        det = dict(kind="fourier_section", plane="xz", qx=[point[0]], qz=[point[2]],
                   quantity="tensor")
        vals = solve(dict(detector=det, virtual_3d_pad_to=(8, 8, 8)), shape=(5, 5, 5)).values
        tensor = np.empty((len(model.Energies), 3, 3), dtype=vals.dtype)
        for component, (i, j) in enumerate(pair):
            tensor[:, i, j] = tensor[:, j, i] = vals[:, 0, 0, component]
        return tensor

    a = field_solve(q)
    b = field_solve(turn.T @ q)
    phased = np.exp(-1j*q@shift)
    observed = (a + phased*(turn @ b @ turn.T)) @ incident
    direct, incoherent = [], []
    for energy in model.Energies:
        dp, bp, ds, bs = mat.opt_constants[energy]
        ne, no = complex(1-dp, bp), complex(1-ds, bs)
        avg = (ne+2*no)/3
        order = mat.S.astype(float)
        isotropic = (avg**2 - 1 + order*(no**2 - avg**2))[..., None, None] * np.eye(3)
        axis_product = direction[..., :, None]*direction[..., None, :]
        chi = (isotropic + (ne**2-no**2)*order[..., None, None]*axis_product)
        chi = (chi*mat.Vfrac[..., None, None]).reshape(-1, 3, 3)
        first = np.exp(-1j*(xyz@q)) @ (chi @ incident)
        second = np.exp(-1j*((xyz@turn.T + shift)@q)) @ (turn @ chi @ turn.T @ incident)
        direct.append((first+second)*pitch**3)
        incoherent.append((np.linalg.norm(first)**2 + np.linalg.norm(second)**2)*pitch**6)
    truth = np.asarray(direct)
    np.testing.assert_allclose(observed, truth, atol=2e-7, rtol=7e-6)
    np.testing.assert_allclose(np.abs(observed)**2, np.abs(truth)**2, atol=2e-7, rtol=1e-5)
    assert np.max(abs(observed[:, 1])) > 1e-3
    assert np.max(abs(((a + phased*b)@incident) - truth)) > .01*np.max(abs(truth))
    assert np.max(abs(((a + phased*(turn @ b))@incident) - truth)) > .01*np.max(abs(truth))
    coherent = np.sum(abs(truth)**2, axis=1)
    assert np.max(abs(coherent - incoherent)) > .01*np.max(coherent)


@pytest.mark.cpu
@pytest.mark.parametrize("options", [
    {"powder": "3d"},
    {"interpolation": "linear_amplitude"},
    {"fourier_order": "legacy_igor"},
    {"virtual_z_pad_to": 8},
    {"q_max": 0.8},
    {"k_in": (0.1, 0., 1.)},
    {"polarization": (0., 1., 0.)},
    {"result_layout": "i_only"},
    {"sample_rotation_axis": (0, 1, 0), "sample_rotation_angles": [0]},
    {"detector": {"kind": "fourier_section", "plane": "xy", "qx": [0.], "qy": [0.],
                  "quantity": "tensor"}},
])
def test_continuous_depth_rejects_incompatible_options(options):
    with pytest.raises(BackendOptionError, match="Continuous depth"):
        normalize_backend_options("cupy-rsoxs", {"depth_sampling": "continuous", **options})


@pytest.mark.gpu
@pytest.mark.physics_validation
@pytest.mark.parametrize("depth", [1, 5])
def test_continuous_depth_matches_voxel_sums_and_omits_only_forward(depth):
    from NRSS._detector_geometry import HC_EV_NM

    shape = (depth, 7, 9)
    model = sample({"depth_sampling": "continuous"}, shape=shape)
    material = model.materials[1]
    pitch = model.PhysSize
    xyz = ((np.indices(shape).reshape(3, -1).T - (np.asarray(shape)-1)/2)*pitch)[:, ::-1]
    model._set_private_backend_timing_segments(("basis_build", "energy"))
    try:
        observed = model.run(stdout=False, stderr=False)
        geometry = json.loads(observed.attrs["ray_geometry"])
        raw_dc = model.backend_timings["raw_forward_power"]
        trace = model.backend_timings["execution"]
        assert trace["basis_builds"] == 1
    finally:
        model.release_runtime()
    assert observed.dims == ("energy", "qy", "qx")
    assert observed.dtype == np.float32
    assert geometry["forward_origin"] == "omitted_exact_forward"
    np.testing.assert_allclose(observed.qx, (np.arange(shape[2])-shape[2]//2)*2*np.pi/(shape[2]*pitch))
    np.testing.assert_allclose(observed.qy, (np.arange(shape[1])-shape[1]//2)*2*np.pi/(shape[1]*pitch))
    x, y = np.meshgrid(observed.qx, observed.qy)
    r2 = x*x+y*y
    direction = np.stack((np.sin(material.theta)*np.cos(material.psi),
                          np.sin(material.theta)*np.sin(material.psi), np.cos(material.theta)), axis=-1)
    for i, e in enumerate(model.Energies):
        npar, nperp = (complex(1-a, b) for a, b in np.asarray(material.opt_constants[e]).reshape(2, 2))
        navg = (npar+2*nperp)/3
        scalar = navg**2 - 1 + material.S*(nperp**2-navg**2)
        response = scalar[..., None]*[1, 0, 0]
        response += ((npar**2-nperp**2)*material.S*direction[..., 0])[..., None]*direction
        response *= material.Vfrac[..., None]
        k = 2*np.pi*e/HC_EV_NM
        valid = r2 <= k*k
        qz = np.sqrt(k*k-r2[valid])-k
        q = np.stack((x[valid], y[valid], qz), axis=1)
        field = np.exp(-1j*(q@xyz.T)) @ response.reshape(-1, 3)
        h = q/k + [0, 0, 1]
        transverse = field - h*np.sum(field*h, axis=-1, keepdims=True)
        powers = np.sum(abs(transverse)**2, axis=-1)*(k*k/(4*np.pi))**2
        np.testing.assert_allclose(raw_dc[i], powers[r2[valid] == 0][0], rtol=3e-6)
        expected = np.full(r2.shape, np.nan)
        expected[valid] = powers
        expected[r2 == 0] = np.nan
        np.testing.assert_array_equal(np.isfinite(observed[i]), np.isfinite(expected))
        np.testing.assert_allclose(observed[i], expected, rtol=1e-5, atol=2e-7)


@pytest.mark.gpu
def test_continuous_depth_replay_and_single_energy_tile_retry(monkeypatch, tmp_path):
    from NRSS.backends import _cupy_continuous_depth as depth

    cp = pytest.importorskip("cupy")
    options = {"depth_sampling": "continuous"}
    model = sample(options)
    path = tmp_path / "depth.h5"
    model.write_to_file(path)
    restored = Morphology.load_morph_hdf5(path)
    assert restored.backend_options == model.backend_options
    expected = model.run(stdout=False, stderr=False)
    saved = expected.copy(deep=True)
    model.release_runtime()
    original = depth._try_basis
    attempts = []

    def fail_double_tile(fn, argument, xp):
        if fn.__name__ == "allocate_tile":
            attempts.append(argument)
            if argument == 2:
                return None
        return original(fn, argument, xp)

    monkeypatch.setattr(depth, "_try_basis", fail_double_tile)
    try:
        actual = restored.run(stdout=False, stderr=False)
        np.testing.assert_array_equal(actual, saved)
    finally:
        restored.release_runtime()
    assert attempts == [2, 1]
    device = sample({**options, "result_residency": "device"})
    result = device.run(stdout=False, stderr=False, return_xarray=False).to_backend_array()
    device.release_runtime()
    np.testing.assert_array_equal(cp.asnumpy(result), saved)
    np.testing.assert_array_equal(expected, saved)
