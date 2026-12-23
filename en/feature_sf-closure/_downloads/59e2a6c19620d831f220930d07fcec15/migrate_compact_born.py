"""Run the compact Born migration examples on one CUDA device."""

import json
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from NRSS import QField, SFieldMode
from NRSS.ensemble import reweight_particle_sectors, stack_particle_sectors
from NRSS.morphology import Material, Morphology

ENERGIES = [280., 285., 290.]
VOXEL_NM = 2.5
SHAPE = (9, 19, 23)


def specimen(*, order=.55, representation="euler", x_radius_vox=8, options=None, **kwargs):
    z, y, x = np.indices(SHAPE)
    phase = np.where(
        ((x - 10 - .25 * z) / x_radius_vox) ** 2
        + ((y - 9) / 6) ** 2 + ((z - 4) / 3.5) ** 2 < 1,
        .75, 0.,
    ).astype(np.float32)
    s = np.full(SHAPE, order, dtype=np.float32)
    theta = (.44 + .05 * z + .014 * y).astype(np.float32)
    psi = (.28 + .062 * x + .031 * z).astype(np.float32)
    orientation = dict(S=s, theta=theta, psi=psi)
    if representation == "Q":
        u = np.stack([np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi),
                      np.cos(theta)], axis=-1)
        tensor = s[..., None, None] * (3 * u[..., :, None] * u[..., None, :] - np.eye(3)) / 2
        orientation = {"Q": QField.from_tensor(tensor.astype(np.float32), f_A=s,
                                               optical_convention="population")}
    materials = {
        1: Material(1, phase, energies=ENERGIES,
                    opt_constants={e: [.006 + .0002 * (e - 285), .003, .002, .001]
                                   for e in ENERGIES}, **orientation),
        2: Material(2, 1 - phase, S=SFieldMode.ISOTROPIC, energies=ENERGIES,
                    opt_constants={e: [0.] * 4 for e in ENERGIES}),
    }
    config = {"Energies": ENERGIES, "EAngleRotation": [0., 1., 0.]}
    return Morphology(2, materials, PhysSize=VOXEL_NM, config=config,
                      backend_options=options, **kwargs)


def solve(morph):
    try:
        return morph.run(stdout=False, stderr=False)
    finally:
        morph.release_runtime()


def ordinary_and_historical():
    """Run the original call, reproduce an old alias, then select its conventions."""
    morph = specimen()
    ordinary = solve(morph)
    np.testing.assert_array_equal(ordinary.energy, ENERGIES)
    assert ordinary.dims == ("energy", "qy", "qx")
    for coord, n in zip(("qy", "qx"), SHAPE[1:]):
        np.testing.assert_array_equal(
            ordinary[coord], 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, VOXEL_NM)),
        )
    assert np.nanmax(ordinary) > 0

    old = {"fourier_order": "legacy_igor", "chi_convention": "legacy_igor",
           "rotation_convention": "legacy_pixel"}
    with warnings.catch_warnings(record=True) as redirected:
        warnings.simplefilter("always", FutureWarning)
        previous = solve(specimen(backend="cyrsoxs", options=old))
    explicit = solve(specimen(backend="cupy-rsoxs", options=old))
    np.testing.assert_array_equal(previous, explicit)
    assert any("backend='cyrsoxs' is deprecated" in str(item.message) for item in redirected)
    return {"backend": morph.backend, "default_options": morph.backend_options,
            "dimensions": dict(ordinary.sizes), "historical_options": old,
            "warnings": [str(item.message) for item in redirected]}


def orientation_and_updates():
    """Match Euler to equivalent population Q, then replace S and the optical table."""
    morph = specimen()
    initial = solve(morph)
    equivalent = specimen(representation="Q")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "population.h5"
        with redirect_stdout(sys.stderr):
            equivalent.write_to_file(path)
        q_model = Morphology.load_morph_hdf5(path)
        got = solve(q_model)
    np.testing.assert_allclose(initial, got, rtol=3e-5, atol=2e-8, equal_nan=True)

    s = np.full(SHAPE, .8, dtype=np.float32)
    morph.update_S(1, s)
    ordered = solve(morph)
    expected = solve(specimen(order=.8))
    np.testing.assert_array_equal(ordered, expected)
    assert np.nanmax(abs(ordered - initial)) > .01 * np.nanmax(initial)

    table = {e: [1.15 * row[0], *row[1:]] for e, row in morph.materials[1].opt_constants.items()}
    morph.materials[1].opt_constants = table
    changed = solve(morph)
    fresh = specimen(order=.8)
    fresh.materials[1].opt_constants = table
    np.testing.assert_array_equal(changed, solve(fresh))
    assert np.nanmax(abs(changed - ordered)) > .01 * np.nanmax(ordered)

    # Enable diagnostic timing only to verify one spatial basis spans the energy list.
    traced = specimen()
    try:
        traced._set_private_backend_timing_segments(("energy",))
        traced.run(stdout=False, stderr=False)
        execution = traced.backend_timings["execution"]
        assert execution["routes"] == ["compact_r2c"]
        assert execution["basis_builds"] == 1 and execution["distinct_energies"] == 3
    finally:
        traced.release_runtime()
    return {"Q_max_abs_difference": float(np.nanmax(abs(initial - got))),
            "S_edit_max_abs_difference": float(np.nanmax(abs(ordered - initial))),
            "optical_edit_max_abs_difference": float(np.nanmax(abs(changed - ordered))),
            "execution": execution}


def calibrated_panels():
    """Tilt incidence about X and Y with separately calibrated detector arms."""
    angle = np.deg2rad(20.)
    records = {}
    for axis, incoming, arm in (
        ("X", (0., -np.sin(angle), np.cos(angle)), (1., 0., 0.)),
        ("Y", (np.sin(angle), 0., np.cos(angle)), (0., 1., 0.)),
    ):
        panel = {
            "kind": "physical", "shape_yx": (25, 29), "pointing": "following",
            "distance_mm": 75., "pitch_mm": (.4, .5), "center_px": (13.7, 12.4),
            "arm_axis_lab": arm, "arm_angle_deg": 5., "tilt_deg": (.4, -.3),
            "offset_mm": (.12, -.18, 0.),
        }
        options = {"k_in": incoming, "detector": panel, "q_max": .2}
        result = solve(specimen(options=options))
        metadata = json.loads(result.attrs["ray_geometry"])
        assert result.dims == ("energy", "detector_y", "detector_x")
        assert np.isfinite(result).any() and result.isnull().any()
        np.testing.assert_allclose(metadata["beam"]["k_in"], incoming, atol=1e-13)
        records[axis] = {"size": dict(result.sizes), "finite": int(np.isfinite(result).sum()),
                         "masked": int(result.isnull().sum()), "ray_geometry": metadata}
    return records


def direct_sectors_and_mixtures():
    """Form sectors and anisotropy from matched reductions on the same physical q grid."""
    output = {}
    for mode in ("2d", "3d"):
        options = {"powder": mode, "result_layout": "i_para_i_perp",
                   "result_q_grid_mode": "intersection", "q_max": .65,
                   "total_chi_wedge_deg": 73.}
        particle = solve(specimen(options=options))
        ia = solve(specimen(options={**options, "result_layout": "i_a"}))
        np.testing.assert_array_equal(particle.q, ia.q)
        p, s = particle.I_para, particle.I_perp
        manual_a = ((p - s) / (p + s)).where(np.isfinite(p) & np.isfinite(s) & ((p + s) > 0))
        np.testing.assert_allclose(ia.A, manual_a, atol=2e-7, rtol=0, equal_nan=True)
        assert np.isfinite(ia.I).any()
        record = {"dimensions": dict(particle.sizes),
                  "q_first_last_nm_inverse": [float(particle.q[0]), float(particle.q[-1])],
                  "finite_sector_bins": int(np.isfinite(p).sum()),
                  "ray_geometry": json.loads(particle.attrs["ray_geometry"])}
        if mode == "3d":
            assert record["ray_geometry"]["powder_3d_directions"] == 512
            second = solve(specimen(x_radius_vox=5, options=options))
            stack = stack_particle_sectors([particle, second], [40., 25.], intensity_units="a.u.")
            mix = reweight_particle_sectors(stack, [3., 1.])
            expected = .75 * p + .25 * second.I_para
            np.testing.assert_allclose(mix.I_para, expected, rtol=2e-7, equal_nan=True)

            supported = (p.q.values > 0) & np.isfinite(p.values[0]) & np.isfinite(second.I_para.values[0])
            index = int(np.flatnonzero(supported)[0])
            missing = second.copy(deep=True)
            missing.I_para.values[0, index] = np.nan
            stack = stack_particle_sectors([particle, missing], [40., 25.], intensity_units="a.u.")
            mixed = reweight_particle_sectors(stack, [3., 1.])
            assert float(mixed.unsupported_number_fraction[0, 0]) == 1.
            assert float(mixed.unsupported_number_fraction[0, index]) == .25
            assert np.isnan(mixed.I_para[0, index]) and np.isnan(mixed.I_perp[0, index])
            excluded = reweight_particle_sectors(stack, [1., 0.])
            np.testing.assert_array_equal(excluded.I_para, p)
            record["number_fractions"] = [.75, .25]
        output[mode] = record
    return output


if __name__ == "__main__":
    print(json.dumps({"ordinary_historical": ordinary_and_historical(),
                      "orientation_and_updates": orientation_and_updates(),
                      "calibrated_panels": calibrated_panels(),
                      "powder_and_mixtures": direct_sectors_and_mixtures()},
                     indent=2, default=str))
