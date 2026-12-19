"""Compare direct GPU reductions with independent integration of public detector images."""

import json
import math

import numpy as np
import pytest

from tests.smoke.test_cupy_q_window import _morphology


LAYOUTS = ("integrated", "i_only", "i_para_i_perp", "i_a")
CHI = np.arange(-179.5, 180)
WEDGE = 64.3


def _calibrated_pixels(geometry, angles, chi, k):
    """Intersect lab directions with the surveyed plane or reciprocal axes."""
    beam, panel = geometry["beam"], geometry["detector"]
    s, u, v = (np.asarray(beam[key]) for key in ("k_in", "u_lab", "v_lab"))
    rotation = np.stack((u, v, s))
    theta, phi = np.meshgrid(angles, np.deg2rad(chi))
    rays = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1)
    lab = rays @ rotation
    n = np.asarray(panel["normal_lab"])
    facing = lab @ n
    if panel["kind"] == "physical":
        center = np.asarray(panel["center_mm_lab"])
        distance = float(center @ n) / np.where(facing > 0, facing, 1)
        delta = lab * distance[..., None] - center
    else:
        delta = k * (lab - s)
    pixels = (delta @ np.array([panel["u_lab"], panel["v_lab"]]).T
              / panel["pitch_xy"] + panel["center_px_xy"])
    pixels = np.where(np.abs(pixels - np.rint(pixels)) < 2e-10, np.rint(pixels), pixels)
    y, x = pixels[..., 1], pixels[..., 0]
    ny, nx = panel["shape_yx"]
    supported = (facing > 0) & (y >= 0) & (x >= 0) & (y <= ny - 1) & (x <= nx - 1)
    return np.clip(y, 0, ny - 1), np.clip(x, 0, nx - 1), supported


def _bilinear(image, y, x, *, origin=None):
    ny, nx = image.shape
    y, x = (np.where(np.abs(a - np.rint(a)) < 2e-10, np.rint(a), a) for a in (y, x))
    row, col = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - row, x - col
    value = np.zeros_like(y)
    remaining = np.zeros_like(y)
    touched = np.zeros_like(y, dtype=bool)
    for dy, wy in enumerate((1 - fy, fy)):
        for dx, wx in enumerate((1 - fx, fx)):
            iy, ix = row + dy, col + dx
            inside = (iy >= 0) & (ix >= 0) & (iy < ny) & (ix < nx)
            samples = np.where(inside, image[iy.clip(0, ny - 1), ix.clip(0, nx - 1)], np.nan)
            weighted = samples * wy * wx
            if origin is not None:
                weight = wy * wx
                excluded = (iy == origin[0]) & (ix == origin[1]) & (weight > 0.)
                touched |= excluded
                remaining += np.where(excluded, 0., weight)
                value += np.where(excluded | (weight == 0.), 0., weighted)
            else:
                value += np.where((wy == 0) | (wx == 0), 0., weighted)
    if origin is not None:
        denominator = np.where(touched, remaining, 1.)
        value = np.divide(value, denominator, out=np.full_like(value, np.nan), where=denominator > 0.)
    return value


def _materialized_reference(detector, attrs, grid_mode, cutoff, width=WEDGE):
    energy = detector.energy.values
    k = 2 * np.pi * energy / 1239.84197
    flags = attrs.get("radial_grid_convention") == "scattering_angle_sampled_v1"
    geometry = json.loads(detector.attrs["ray_geometry"]) if "ray_geometry" in detector.attrs else None
    ny, nx = detector.shape[-2:]
    suppressed = detector.attrs.get("forward_origin") == "suppressed"
    sampling = np.arange(360) if attrs.get("chi_convention") == "legacy_igor" else CHI
    if flags:
        angle = np.linspace(*np.deg2rad(attrs["scattering_angle_range_deg"]), attrs["scattering_angle_bin_count"])
        native_q = 2 * k[:, None] * np.sin(angle / 2)
        plane = []
        for image, wave in zip(detector.values, k):
            y, x, supported = _calibrated_pixels(geometry, angle, sampling, wave)
            origin = None
            if suppressed:
                fy, fx, forward_supported = _calibrated_pixels(geometry, [0.], [0.], wave)
                fy, fx = fy.item(), fx.item()
                if forward_supported.item() and fy.is_integer() and fx.is_integer():
                    origin = (int(fy), int(fx))
                supported &= angle[None, :] != 0.
            plane.append(np.where(supported, _bilinear(image, y, x, origin=origin), np.nan))
        plane = np.asarray(plane)
        u, v = (np.asarray(geometry["beam"][key]) for key in ("u_lab", "v_lab"))
        electric = np.asarray(geometry["beam"]["electric_field_lab"])
    else:
        if geometry is None:
            u, v, electric = np.eye(3)[[0, 1, 0]]
        else:
            u, v = (np.asarray(geometry["detector"][key]) for key in ("u_lab", "v_lab"))
            electric = np.asarray(geometry["beam"]["electric_field_lab"])
        cy, cx = ny // 2, nx // 2
        count = math.ceil(math.hypot(ny - cy, nx - cx))
        pitch = detector.attrs["phys_size_nm"]
        dy, dx = 2 * np.pi / (ny * pitch), 2 * np.pi / (nx * pitch)
        step = math.hypot((ny - cy) * dy, (nx - cx) * dx) / count
        q_perp = np.arange(count) * step
        y = cy + np.sin(np.deg2rad(sampling))[:, None] * (np.arange(count) * (step / dy))
        x = cx + np.cos(np.deg2rad(sampling))[:, None] * (np.arange(count) * (step / dx))
        origin = (cy, cx) if suppressed else None
        plane = np.array([_bilinear(image, y, x, origin=origin) for image in detector.values])
        if detector.attrs["z_dim"] == 1:
            native_q = None
        else:
            with np.errstate(invalid="ignore"):
                depth = np.sqrt(k[:, None] ** 2 - q_perp**2) - k[:, None]
            native_q = np.sqrt(q_perp**2 + depth**2)
    allowed = None
    if native_q is None:
        q = q_perp
    elif energy.size == 1:
        q = native_q[0]
    else:
        axes = [axis[np.isfinite(axis)] for axis in native_q]
        start = (max if grid_mode == "intersection" else min)(axis[0] for axis in axes if axis.size)
        stop = (min if grid_mode == "intersection" else max)(axis[-1] for axis in axes if axis.size)
        if stop <= start or min(map(len, axes)) < 2:
            q = np.arange(native_q.shape[-1])
            if cutoff is not None:
                allowed = np.isfinite(native_q) & (native_q <= cutoff)
        else:
            q = np.linspace(start, stop, native_q.shape[-1])
            remapped = []
            for image, axis in zip(plane, native_q):
                finite = np.isfinite(axis)
                values = np.array([
                    np.interp(q, axis[finite], row[finite], left=np.nan, right=np.nan) for row in image
                ])
                if suppressed and axis[0] == 0. and np.isfinite(axis[1]):
                    positive = (q > 0.) & (q < axis[1])
                    values[:, positive] = image[:, [1]]
                remapped.append(values)
            plane = np.array(remapped)
    if cutoff is not None:
        keep = np.isfinite(q) & (q <= cutoff) if allowed is None else allowed.any(axis=0)
        q, plane = q[keep], plane[..., keep]
        if allowed is not None:
            plane = np.where(allowed[:, None, keep], plane, np.nan)
    offset = np.rad2deg(np.arctan2(electric @ v, electric @ u))
    sector_width = width / 2
    sector_weights = [
        sum(np.maximum(0., np.minimum(CHI + .5, offset + angle + sector_width)
                       - np.maximum(CHI - .5, offset + angle - sector_width))
            for angle in range(central - 540, central + 541, 180))
        for central in (0, 90)
    ]
    finite = np.isfinite(plane)

    def mean(weights):
        weights = np.broadcast_to(weights, (1, 360, 1))
        weighted = (np.where(finite, plane, 0) * weights).sum(axis=1)
        denominator = (finite * weights).sum(axis=1)
        return np.divide(weighted, denominator, out=np.full_like(weighted, np.nan), where=denominator > 0)

    intensity = mean(1.)
    sectors = [mean(w[None, :, None]) for w in sector_weights]
    total = sectors[0] + sectors[1]
    anisotropy = np.divide(sectors[0] - sectors[1], total, out=np.full_like(total, np.nan), where=total != 0)
    return q, (plane, intensity, np.stack(sectors, axis=1), np.stack((intensity, anisotropy), axis=1)), total


@pytest.mark.gpu
@pytest.mark.parametrize(("shape", "angles", "options", "mask", "grid", "cutoff", "residency"), [
    ((1, 273, 327), (37, 0, 37), {}, 0, "intersection", None, "host"),
    ((3, 23, 33), (0, 15, 165), {}, 1, "union", .5, "device"),
    ((3, 27, 35), (0, 15, 165), {}, 0, "intersection", None, "host"),
    ((3, 27, 35), (0, 0, 0), {"k_in": (.12, .05, 1), "polarization_angle_deg": 37.}, 0, "union", None, "host"),
    ((3, 27, 35), (0, 0, 0), {"k_in": (.12, .05, 1), "detector": {"pointing": "fixed"}},
     0, "intersection", .6, "device"),
    ((3, 27, 35), (0, 0, 0),
     {"k_in": (.12, .05, 1), "polarization_angle_deg": 37.,
      "detector": {"kind": "physical", "shape_yx": (29, 37), "distance_mm": 90., "pitch_mm": (3., 2.),
                   "center_px": (15.7, 18.5), "tilt_deg": (8., -5.), "roll_deg": 11., "pixel_counts": True}},
     0, "union", .55, "device"),
], ids=("thin-37", "masked-crop", "explicit", "following", "fixed", "physical"))
def test_direct_layouts_against_detector(
    shape, angles, options, mask, grid, cutoff, residency, monkeypatch, record_property,
):
    import cupy as cp

    from NRSS.backends import _cupy_direct_reduction

    if options.get("detector", {}).get("kind") == "physical":
        # Exercise multiple bounded ray rectangles on the calibrated panel.
        monkeypatch.setattr(_cupy_direct_reduction, "_TILE_SIDE", 8)
    energies = (285.,) if shape[0] == 1 else (303., 285., 340.)
    detector = _morphology(shape, angles, energies, **options)
    detector.RotMask = mask
    try:
        materialized = detector.run(stdout=False, stderr=False)
    finally:
        detector.release_runtime()
    for n, layout in enumerate(LAYOUTS):
        direct = _morphology(
            shape, angles, energies, **options, result_layout=layout, result_q_grid_mode=grid,
            q_max=cutoff, total_chi_wedge_deg=WEDGE, result_residency=residency, result_chunk_size=2,
        )
        direct.RotMask = mask
        try:
            result = direct.run(stdout=False, stderr=False, return_xarray=False)
            assert isinstance(result.to_backend_array(), cp.ndarray) == (residency == "device")
            actual = result.to_xarray()
            q, expected, total = _materialized_reference(materialized, actual.attrs, grid, cutoff)
            np.testing.assert_allclose(actual.q.values, q, rtol=1e-13, atol=1e-14, equal_nan=True)
            data = np.asarray(cp.asnumpy(result.to_backend_array()) if residency == "device" else result.to_backend_array())
            reference = expected[n]
            np.testing.assert_array_equal(np.isfinite(data), np.isfinite(reference))
            assert np.isfinite(data).any()
            record_property(f"{layout}_finite_per_energy", str(np.isfinite(data).reshape(len(energies), -1).sum(axis=1)))
            if layout == "i_a":
                bright = np.abs(total) > np.nanmax(np.abs(total), axis=1, keepdims=True) * 1e-4
                np.testing.assert_allclose(data[:, 1][bright], reference[:, 1][bright], rtol=0, atol=1e-4)
                error = np.max(np.abs(data[:, 1][bright] - reference[:, 1][bright]), initial=0.)
                record_property("bright_anisotropy_max_abs_error", float(error))
                data, reference = data[:, 0], reference[:, 0]
            scores = []
            for computed, desired in zip(data, reference):
                finite = np.isfinite(desired)
                difference = computed[finite] - desired[finite]
                peak = np.max(np.abs(desired[finite]), initial=0.)
                norm = np.linalg.norm(desired[finite])
                l2 = np.linalg.norm(difference)
                absolute = np.max(np.abs(difference), initial=0.)
                scores.append((float(l2 / norm if norm else l2), float(absolute / peak if peak else absolute)))
                assert l2 <= 5e-5 * norm
                assert absolute <= 3e-4 * peak
            record_property(f"{layout}_L2_and_peak_relative_per_energy", json.dumps(scores))
            if "detector" in options and options["detector"].get("kind") == "physical":
                # Averages of two finite wedges are sensitive to both coverage and anisotropy.
                sector_average = (expected[2][:, 0] + expected[2][:, 1]) / 2
                valid = np.isfinite(sector_average) & np.isfinite(expected[1])
                assert np.linalg.norm((sector_average - expected[1])[valid]) > 1e-3 * np.linalg.norm(expected[1][valid])
        finally:
            direct.release_runtime()


@pytest.mark.gpu
def test_direct_zero_signal_leaves_anisotropy_undefined():
    morph = _morphology((1, 13, 16), (0, 0, 0), result_layout="i_a")
    for material in morph.materials.values():
        for energy in morph.Energies:
            material.opt_constants[energy] = (0., 0., 0., 0.)
    try:
        result = morph.run(stdout=False, stderr=False)
        finite = np.isfinite(result.I)
        assert finite.any()
        assert (result.I.where(finite, 0) == 0).all()
        assert result.A.isnull().all()
    finally:
        morph.release_runtime()


@pytest.mark.parametrize("offset", (0., 37., 45., 90., 179.7))
def test_anisotropy_uses_the_recorded_polarization(offset):
    import xarray as xr

    from NRSS.reduction import anisotropy

    brightness = 1. + .5 * np.cos(np.deg2rad(2 * (CHI - offset)))
    polar = xr.DataArray(brightness, dims="chi", coords={"chi": CHI},
                         attrs={"sector_polarization_offset_deg": offset})
    fixed = float(anisotropy(polar, frame="detector"))
    np.testing.assert_allclose(fixed, 0.318326046740492 * np.cos(np.deg2rad(2 * offset)), atol=2e-10)
    np.testing.assert_allclose(anisotropy(polar), 0.318326046740492, atol=7e-5)
    fraction = 21.37
    weights = [
        sum(np.clip(np.minimum(CHI + .5, c + offset + fraction)
                    - np.maximum(CHI - .5, c + offset - fraction), 0., None)
            for c in range(phase - 720, phase + 721, 180))
        for phase in (0, 90)
    ]
    p, s = [np.average(brightness, weights=w) for w in weights]
    np.testing.assert_allclose(anisotropy(polar, half_width_deg=fraction), (p - s) / (p + s), atol=2e-15)


@pytest.mark.gpu
@pytest.mark.parametrize("options", (
    {"k_in": (.12, .05, 1), "detector": {"pointing": "fixed"}},
    {"k_in": (.12, .05, 1),
     "detector": {"kind": "physical", "shape_yx": (29, 37), "distance_mm": 90., "pitch_mm": (3., 2.),
                  "center_px": (15.7, 18.5), "tilt_deg": (8., -5.), "roll_deg": 11., "pixel_counts": True}},
    {"detector": {"kind": "reciprocal"}, "chi_convention": "legacy_igor"},
))
def test_saved_ray_detector_preserves_effective_sectors(options, tmp_path):
    import xarray as xr

    from NRSS.reduction import anisotropy, integrate_detector

    opts = {**options, "polarization_angle_deg": 37., "projection_convention": "legacy_endpoint"}
    detector = _morphology((3, 27, 35), (0., 1., 0.), (285.,), **opts)
    try:
        panel = detector.run(stdout=False, stderr=False)
    finally:
        detector.release_runtime()
    requested = json.loads(panel.attrs["backend_options_requested"])
    effective = json.loads(panel.attrs["backend_options_effective"])
    info = json.loads(panel.attrs["nrss_metadata"])
    assert requested["projection_convention"] == "legacy_endpoint"
    assert effective["projection_convention"] == info["conventions"]["projection_convention"] == "physical"
    assert info["averaging"]["rule"] == "single"
    path = tmp_path / "detector.nc"
    panel.to_netcdf(path, engine="scipy")
    with xr.open_dataarray(path, engine="scipy") as saved:
        polar = integrate_detector(saved)
        mask = np.zeros(panel.shape[1:], bool)
        mask[:, :mask.shape[1] // 2] = True
        masked = integrate_detector(saved, mask=mask)
        assert int(masked.count()) < int(polar.count())
        saved.attrs["sector_polarization_offset_deg"] = 80.
        with pytest.raises(ValueError, match="conflicts"):
            integrate_detector(saved)
    for layout in ("integrated", "i_para_i_perp", "i_a"):
        model = _morphology((3, 27, 35), (0., 1., 0.), (285.,), result_layout=layout, **opts)
        try:
            direct = model.run(stdout=False, stderr=False)
        finally:
            model.release_runtime()
        np.testing.assert_array_equal(direct.q, polar.q)
        if layout == "integrated":
            np.testing.assert_allclose(direct, polar, rtol=2e-6, atol=2e-14)
        elif layout == "i_a":
            np.testing.assert_allclose(direct.A, anisotropy(polar), atol=4e-6, rtol=0.)
        else:
            p, s = direct.I_para, direct.I_perp
            np.testing.assert_allclose((p - s) / (p + s), anisotropy(polar), atol=4e-6, rtol=0.)
            expected = _materialized_reference(panel, direct.attrs, "intersection", None, 90.)[1][2]
            np.testing.assert_allclose(np.stack([p, s], axis=1), expected, rtol=2e-6, atol=2e-14)


@pytest.mark.gpu
@pytest.mark.parametrize(("side", "cutoff", "rings"), ((65, 0.8, 2), (97, 0.72, 1)))
def test_ray_q_cutoff_retains_terminal_donors(side, cutoff, rings):
    products = []
    for limit in (None, cutoff):
        model = _morphology(
            (side,) * 3, (0., 1., 0.), (285.,), detector={"kind": "reciprocal"},
            result_layout="integrated", q_max=limit,
        )
        model.PhysSize = 1.5
        try:
            products.append(model.run(stdout=False, stderr=False))
        finally:
            model.release_runtime()
    full, capped = products
    expected = full.isel(q=np.flatnonzero(np.isfinite(full.q) & (full.q <= cutoff)))
    np.testing.assert_array_equal(capped.q, expected.q)
    np.testing.assert_array_equal(np.isfinite(capped), np.isfinite(expected))
    np.testing.assert_allclose(capped, expected, rtol=2e-6, atol=0.)
    assert np.isfinite(capped.values[..., -rings:]).all()
