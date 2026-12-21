"""Focused validation for the explicit physical compact powder trial."""
import numpy as np
import pytest

from NRSS import structure as sf
from NRSS.backends import _cupy_structure as kernel
from NRSS.backends._cupy_structure_compact import _Compact, use_compact
from NRSS.morphology import Material
from test_structure_factor import _model, ENERGIES


@pytest.mark.gpu
def test_compact_powder_keeps_signed_channels_and_filters_launches(monkeypatch, tmp_path):
    field = np.zeros((6, 7, 9), dtype=np.float32)
    field[1, 2:5, 3] = 0.71
    field[4, 1, 5:8] = 0.42
    detector = dict(kind="physical", distance_mm=100., shape_yx=(7, 9), pitch_mm=(48., 42.))
    morph = _model(dict(detector=detector, powder="2d", powder_azimuth_samples=24,
                        polarization_angle_deg=22.), field=field, pitch=2.8)
    optics = {energy: (.009, .001, .005, .002) for energy in ENERGIES}
    morph.materials[1] = Material(1, field, energies=ENERGIES, opt_constants=optics,
                                  S=np.full_like(field, .7), theta=np.full_like(field, .81),
                                  psi=np.full_like(field, .92))
    factor = sf.from_coordinates(xyz_nm=[[0., 0., 0.], [7., 2., 1.], [-1., 6., -.4]])
    monkeypatch.setattr(kernel, "_TILE", 13)
    samples = []
    tensor_tile = _Compact.tensor_tile

    def sample(self, q, span, live):
        samples.append(len(q))
        assert len(q) > 0
        assert live is None or len(live) == len(q)
        return tensor_tile(self, q, span, live)

    monkeypatch.setattr(_Compact, "tensor_tile", sample)
    with use_compact("auto"), sf.prepare(morph, host=2) as exact:
        ref = exact.apply(factor)
        assert exact.describe()["sampling"]["method"] == "exact_signed_voxel_sum"
        assert not samples
        with use_compact("band"), sf.prepare(morph, host=2) as compact:
            value = compact.apply(factor)
            assert compact.describe()["sampling"]["ring_nodes"]
            for expected, observed in zip(exact._payloads, compact._payloads, strict=True):
                for key in ("q", "chi", "target_map", "target_live"):
                    np.testing.assert_array_equal(expected[key], observed[key])
                for a, b in zip(expected["power"], observed["power"], strict=True):
                    mask = np.isfinite(a)
                    np.testing.assert_array_equal(mask, np.isfinite(b))
                    assert mask.any()
                    error = np.abs(a[mask]-b[mask])
                    assert error.max() <= 1e-4*np.abs(a[mask]).max()
                    assert np.linalg.norm(error) <= 1e-4*np.linalg.norm(a[mask])
            np.testing.assert_array_equal(np.isfinite(ref), np.isfinite(value))
            assert np.isfinite(ref).any() and np.isnan(ref).any()
            assert samples and min(samples) < 13
            saved=tmp_path/"powder.h5"
            compact.save(saved)
            with sf.load(saved) as reload:
                assert reload.describe()["sampling"]["method"] == compact.describe()["sampling"]["method"]
                assert reload.describe()["sampling"]["ring_nodes"]
                np.testing.assert_array_equal(value, reload.apply(factor))
    morph.release_runtime()
