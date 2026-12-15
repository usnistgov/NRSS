"""Preserve orientation fields, optical tables and settings across HDF5."""

import json

import h5py
import numpy as np
import pytest

from NRSS import QField, SFieldMode
from NRSS.checkH5 import readH5_euler
from NRSS.morphology import Material, Morphology
from NRSS.writer import write_hdf5


def _mixed(mode, *, resident_mode="host"):
    shape = (5, 12, 14)
    coordinates = np.indices(shape, dtype=np.float32)
    phi = (coordinates[1] / 14 + coordinates[2] / 16) / 2
    entries = [280., 284.8, 285.2]
    constants = {e: [0.006 + i/1000, 0.012, 0.003, 0.01] for i, e in enumerate(entries)}
    f = {"ensemble": None, "scalar": 0.4, "field": phi.copy()}[mode]
    scale = 0.25 if f is None else f
    q = QField.from_tensor(
        np.ones_like(phi) * scale, -np.ones_like(phi) * scale / 2,
        *(np.zeros_like(phi) for _ in range(3)), f_A=f,
        optical_convention="ensemble" if f is None else "population",
    )
    morph = Morphology(
        2, {1: Material(1, phi, Q=q, opt_constants=constants, name="PS"),
            2: Material(2, 1-phi, name="vacuum", energies=entries)},
        PhysSize=1.1, resident_mode=resident_mode,
        backend_options={"fourier_order": "legacy_igor", "rotation_convention": "reciprocal",
                         "chi_convention": "centered", "energy_progress_bar": False},
    )
    morph.Energies = [285.2, 280., 285.2]
    morph.EAngleRotation = [0, 23, 46]
    morph.WindowingType = 1
    return morph


def test_old_euler_and_annotated_euler_hdf5(tmp_path):
    phi = np.ones((2, 6, 8), np.float32)
    zero = np.zeros_like(phi)
    old = tmp_path / "old.h5"
    write_hdf5([[phi, zero, zero, zero]], 2.0, old)
    legacy = Morphology.load_morph_hdf5(old)
    np.testing.assert_array_equal(legacy.materials[1].Vfrac, phi)
    np.testing.assert_array_equal(legacy.materials[1].theta, zero)
    assert legacy.materials[1].opt_constants is None

    euler = Morphology(1, {1: Material(1, phi, SFieldMode.ISOTROPIC, name="vacuum", energies=[280.0])},
                       PhysSize=2.0, create_cy_object=False)
    current = tmp_path / "current.h5"
    euler.write_to_file(current)
    np.testing.assert_array_equal(readH5_euler(current)[0][0], phi)
    restored = Morphology.load_morph_hdf5(current)
    assert restored.materials[1].S is SFieldMode.ISOTROPIC
    assert restored.materials[1].opt_constants == euler.materials[1].opt_constants


@pytest.mark.parametrize("mode", ["ensemble", "scalar", "field"])
def test_mixed_q_file_values_and_inspection(tmp_path, mode):
    morph = _mixed(mode)
    path = tmp_path / "mixed.h5"
    morph.write_to_file(path)
    with h5py.File(path) as f:
        assert list(f) == ["Euler_Angles", "Morphology_Parameters"]
        assert set(f["Euler_Angles"]) == {f"Mat_2_{name}" for name in ("Vfrac", "S", "Theta", "Psi")}
        metadata = json.loads(f["Morphology_Parameters"].attrs["nrss_metadata"])
        assert metadata["config"]["Energies"] == morph.Energies
        assert len(json.dumps(metadata)) < 4096
        q_group = f["Morphology_Parameters/NRSS_Q"]
        assert q_group.attrs["version"] == 1
        assert q_group["Mat_1/qxx"].dims[0].label == "Z"
        assert ("f_A" in q_group["Mat_1"]) == (mode != "ensemble")
    with pytest.raises(ValueError, match="lossless"):
        readH5_euler(path)

    restored = Morphology.load_morph_hdf5(path, create_cy_object=True, ownership_policy="copy")
    assert restored.config == morph.config
    assert restored.backend_options["rotation_convention"] == "reciprocal"
    assert restored.backend_options["fourier_order"] == "legacy_igor"
    assert restored.backend_options["chi_convention"] == "centered"
    for material_id in (1, 2):
        before, after = morph.materials[material_id], restored.materials[material_id]
        assert before.opt_constants == after.opt_constants
        assert before.name == after.name
        np.testing.assert_array_equal(before.Vfrac, after.Vfrac)
        if before.Q is not None:
            np.testing.assert_array_equal(before.Q.components, after.Q.components)
            np.testing.assert_array_equal(before.Q.f_A, after.Q.f_A)
            assert before.Q.optical_convention == after.Q.optical_convention
    images = restored.visualize_materials(
        outputmat=[1], outputplot=["qxx", "qzz", "f_A"], runquiet=True, subsample=5, dpi=90,
    )
    assert len(images) == (2 if mode == "ensemble" else 3)
    assert all(image.size > 0 for image in images)


@pytest.mark.gpu
def test_q_hdf5_round_trip_solve_and_device_output(tmp_path, nrss_path):
    cp = pytest.importorskip("cupy")
    original = _mixed("field", resident_mode="device")
    path = tmp_path / "device.h5"
    original.write_to_file(path)
    host = Morphology.load_morph_hdf5(path)
    device = Morphology.load_morph_hdf5(path, backend=nrss_path.backend, resident_mode="device")
    assert isinstance(host.materials[1].Q.components[0], np.ndarray)
    assert isinstance(device.materials[1].Q.components[0], cp.ndarray)
    np.testing.assert_array_equal(host.materials[1].Q.f_A, original.materials[1].Q.f_A.get())
    reference = original.run(stdout=False, validate=True)
    for restored in (host, device):
        res = restored.run(stdout=False, validate=True)
        np.testing.assert_array_equal(res.values, reference.values)
        np.testing.assert_array_equal(res.energy, original.Energies)
        meta = json.loads(res.attrs["nrss_metadata"])
        assert meta["materials"]["1"]["orientation"] == "population"
        assert len(res.attrs["nrss_metadata"]) < 4096

    with h5py.File(path, "r+") as f:
        f["Morphology_Parameters/NRSS_Optics/Mat_1"][0, 1] *= 2
    with pytest.raises(ValueError, match="checksum mismatch"):
        Morphology.load_morph_hdf5(path)
