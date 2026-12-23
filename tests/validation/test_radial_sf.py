"""Retain a real radial -> prepared NRSS -> SF test on the maintained GPU lane.
Use the live public API plus the independent reference. Adapt bindings to final names.
"""
import json

import numpy as np
import pytest
from NRSS import structure as sf
from NRSS.radial import RadialMorphology
if __package__:
    from . import _radial_truth as ref
else:
    import _radial_truth as ref


@pytest.mark.gpu
@pytest.mark.parametrize("spin", [False, True])
def test_radial_matrix_to_nonplanar_structure_factor_and_saved_bank(tmp_path,spin):
    import cupy as cp
    payload = {k: cp.asarray(v) if isinstance(v,np.ndarray) else v
               for k,v in ref.profile(order=-.25).items()}
    options = dict(detector=dict(ref.PANEL), result_layout="detector")
    if spin:
        options.update(powder="2d",powder_azimuth_samples=256)
    energies = [284.8,290.,284.8]
    r = RadialMorphology.from_radial_v1(payload, optics=ref.optics(), copy=False,
                config=dict(Energies=energies), backend_options=options)
    pack = sf.from_coordinates(xyz_nm=ref.XYZ)
    single = sf.from_coordinates(xyz_nm=[[0.,0.,0.]])
    expected = np.stack([ref.panel(e,spin=spin,order=-.25) for e in energies])
    one = np.stack([ref.panel(e,xyz=np.zeros((1,3)),spin=spin,order=-.25) for e in energies])
    # No voxel-volume correction. No fitted intensity scale.
    def check(da,expected):
        np.testing.assert_array_equal(da.coords["energy"].values,energies)
        got = np.asarray(da.values)
        assert got.shape == expected.shape
        np.testing.assert_array_equal(np.isfinite(got),np.isfinite(expected))
        np.testing.assert_allclose(got,expected,rtol=1e-8,atol=2e-9,equal_nan=True)
    path = tmp_path/"radial_response.h5"
    with sf.prepare(r,host="exterior",for_factors=(single,pack)) as bank:
        check(bank.apply(single),one)
        check(bank.apply(pack),expected)
        bank.save(path)
    r.release_runtime()
    with sf.load(path) as saved:
        check(saved.apply(pack),expected)
        check(saved.apply(single),one)
        if spin:
            for replay in ("cpu", "cupy"):
                split = saved.apply(pack, positional_samples=512, replay=replay, resolution="strict")
                check(split, expected)
                report = json.loads(split.attrs["spin_replay"])["resolution"]
                assert report["positional"] == report["optical"] == "passed"
                assert len({p["positional_order"] for p in report["probes"]}) >= 2
                assert all(p["origin_fraction"] not in (0., .5) for p in report["probes"])
                assert report["reference_relative_I_drift"] <= .001
    assert np.nanmax(abs(expected-one)) > .02*np.nanmax(one)


def test_radial_annuli_power_and_physical_integral(tmp_path):
    from scipy.integrate import quad

    energy = 284.8
    order = -.25
    low, high = .06, .08
    specification = sf.annuli([low, high])
    morph = RadialMorphology.from_radial_v1(ref.profile(order=order), optics=ref.optics(),
                                          config={"Energies": [energy, energy]})
    history = []
    with sf.prepare(morph, host="exterior", annuli=specification) as bank:
        data = bank.apply(sf.unity())
        assert data.attrs["power_units"] == "nm^2"
        path = tmp_path / "radial-annuli.h5"
        bank.save(path)
    with sf.load(path) as bank:
        assert bank.apply(sf.unity()).identical(data)
    sf.stream(morph, host="exterior", factors=(sf.unity(),), annuli=specification,
              sink=lambda _, result: history.append(result))
    np.testing.assert_allclose(history[0]["integral"], data["integral"], rtol=1e-12)
    k = 2*np.pi*energy/ref.HC

    def independent(rho, sector):
        qz = -rho*rho/(k+np.sqrt(k*k-rho*rho))
        p, s = ref.amplitude(energy, np.hypot(rho, qz), order=order)
        mean = (abs(p)**2+abs(s)**2)/2
        return 2*np.pi*rho*(mean if not sector else (mean+sector*(abs(p)**2-abs(s)**2)/np.pi)/2)

    reference = [quad(independent, low, high, args=(s,))[0] for s in (0,1,-1)]
    np.testing.assert_allclose(data["integral"].values[0, 0], reference, rtol=1e-8)


@pytest.mark.parametrize("physical", [True, False])
def test_radial_ordered_poses_weighted_regrid_and_moving_sites(physical):
    from scipy.spatial.transform import Rotation
    from NRSS.observations import pose_q, regrid_pose_qxz

    energy = 284.8
    angles = [-27., 8., 34., -27.]
    axis = (0., 1., 0.)
    weights = (1., 2.5, 0., .5)
    phi = .37
    detector = dict(ref.PANEL) if physical else dict(kind="reciprocal", shape_yx=(7, 9),
                                                    step_nm_inv=(.085, .063))
    radial = RadialMorphology.from_radial_v1(ref.profile(order=-.25), optics=ref.optics(),
        config={"Energies": [energy]}, backend_options=dict(detector=detector, polarization_angle_deg=np.rad2deg(phi),
            sample_rotation_axis=axis, sample_rotation_angles=angles, q_max=.37))
    factor = sf.from_coordinates(xyz_nm=ref.XYZ)
    scan = radial.run(factor=factor)
    np.testing.assert_array_equal(scan.angle_deg, angles)
    np.testing.assert_array_equal(scan.isel(pose=0), scan.isel(pose=-1))
    if physical:
        qlab, outgoing = ref.panel_rays(energy)
    else:
        x, y = np.meshgrid(.085*(np.arange(9)-4), .063*(np.arange(7)-3))
        k = 2*np.pi*energy/ref.HC
        qz = -(x*x+y*y)/(k+np.sqrt(k*k-x*x-y*y))
        qlab = np.stack((x, y, qz), axis=-1)
        outgoing = qlab/k + [0, 0, 1]
    k = 2*np.pi*energy/ref.HC
    field = [np.cos(phi), np.sin(phi), 0.]
    tx = ref.tensor(energy, qlab, order=-.25) @ field
    f = tx - outgoing*(tx*outgoing).sum(axis=-1, keepdims=True)
    optical = (k*k/(4*np.pi))**2 * (abs(f)**2).sum(axis=-1)
    live = (np.linalg.norm(qlab, axis=-1) <= .37) & np.any(qlab != 0., axis=-1)
    assert live.any() and (~live).any()
    x_edges = np.array([-.45, -.24, -.105, -.001, .105, .24, .48])
    z_edges = np.array([-.39, -.18, -.075, -.008, .073, .17, .39])
    num, den, counts = (np.zeros((len(z_edges)-1, len(x_edges)-1)) for _ in range(3))
    for pose, (angle, weight) in enumerate(zip(angles, weights, strict=True)):
        turn = Rotation.from_euler("y", angle, degrees=True).as_matrix()
        qs = qlab @ turn
        np.testing.assert_allclose(pose_q(scan, pose_index=pose), qs, rtol=0., atol=5e-15)
        phase = abs(np.exp(-1j * (qs @ ref.XYZ.T)).sum(axis=-1))**2 / len(ref.XYZ)
        expected = optical * phase
        np.testing.assert_array_equal(np.isfinite(scan.values[0, pose]), live)
        np.testing.assert_allclose(scan.values[0, pose, live], expected[live], rtol=2e-10, atol=1e-11)
        if weight:
            both = qs[live]
            points = (both[:, 2], both[:, 0])
            mass = np.histogram2d(*points, bins=(z_edges, x_edges), weights=expected[live])[0]
            hit = np.histogram2d(*points, bins=(z_edges, x_edges))[0]
            num += weight*mass
            den += weight*hit
            counts += hit
    restored = regrid_pose_qxz(scan, qx_edges_nm_inv=x_edges, qz_edges_nm_inv=z_edges, exposure_weights=weights)
    np.testing.assert_allclose(restored.numerator[0], num, rtol=2e-10, atol=1e-11)
    np.testing.assert_array_equal(restored.valid_weight[0], den)
    np.testing.assert_array_equal(restored.sample_count[0], counts)
    np.testing.assert_allclose(restored.I[0], np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0.),
                               rtol=2e-10, atol=1e-11)
    fixed = abs(np.exp(-1j * (qlab @ ref.XYZ.T)).sum(axis=-1))**2 / len(ref.XYZ)
    assert np.max(abs(scan.values[0, 0, live] - (optical*fixed)[live])) > .02*np.max(optical[live])


@pytest.mark.parametrize("layout", ["detector", "integrated", "i_only", "i_para_i_perp", "i_a"])
@pytest.mark.parametrize("spin", [False, True])
def test_radial_scalar_tables_match_direct_stream_and_reload(layout, spin, tmp_path):
    import xarray as xr

    energy = 284.8
    options = dict(detector=dict(ref.PANEL), result_layout=layout, q_max=.30)
    if spin:
        options.update(powder="2d", powder_azimuth_samples=24)
    radial = RadialMorphology.from_radial_v1(ref.profile(order=-.25), optics=ref.optics(),
                                           config=dict(Energies=[energy, energy]), backend_options=options)
    tables = [sf.table(q_nm_inv=[0., .1, .1799, .18, .1801, .4, 2.],
                       values=[1.4, .9, .5, 2.1, .5, 1.8, 1.7], radial=coordinate)
              for coordinate in ("q", "rho")]
    path = tmp_path/"radial-tables.h5"
    outputs = []
    with sf.prepare(radial, host="exterior", for_factors=tables) as prepared:
        baseline = prepared.apply(sf.unity())
        for table in tables:
            value = prepared.apply(table)
            xr.testing.assert_allclose(value, radial.run(factor=table), rtol=2e-11, atol=2e-11)
            v = value.to_dataarray() if isinstance(value, xr.Dataset) else value
            b = baseline.to_dataarray() if isinstance(baseline, xr.Dataset) else baseline
            np.testing.assert_array_equal(np.isfinite(v), np.isfinite(b))
            assert np.isfinite(v).any()
            assert np.any(np.abs(v-b) > 0.)
            outputs.append(value)
        prepared.save(path)
    with sf.load(path) as reloaded:
        for ref_data, table in zip(outputs, tables, strict=True):
            xr.testing.assert_identical(reloaded.apply(table), ref_data)
    delivered = []
    sf.stream(radial, host="exterior", factors=tables, sink=lambda _, result: delivered.append(result))
    for actual, expected in zip(delivered, outputs, strict=True):
        xr.testing.assert_identical(actual, expected)


def test_radial_fcc_lattice_against_explicit_signed_sites():
    if __package__:
        from . import _sf_sphere as sphere
    else:
        import _sf_sphere as sphere

    energy = 284.8
    order = 1.
    model = RadialMorphology.from_radial_v1(ref.profile(order=order), optics=ref.optics(),
        config={"Energies": [energy]}, backend_options={"detector": dict(ref.PANEL)})
    lattice = sf.lattice(vectors_nm=sphere.VECTORS, repeats=sphere.REPEATS)
    sites = sphere.sites()
    explicit = sf.from_coordinates(xyz_nm=sites)
    q, h = ref.panel_rays(energy)
    f = ref.tensor(energy, q, order=order)[..., 0]
    f -= h*np.sum(f*h, axis=-1, keepdims=True)
    k = 2*np.pi*energy/ref.HC
    optical = (k*k/(4*np.pi))**2 * np.sum(abs(f)**2, axis=-1)
    shift = abs(np.exp(-1j * (q @ sites.T)).sum(axis=-1))**2/len(sites)
    truth = np.where(np.any(q != 0., axis=-1), optical*shift, np.nan)
    with sf.prepare(model, host="exterior", for_factors=(lattice, explicit)) as point:
        for packed in (lattice, explicit):
            np.testing.assert_allclose(point.apply(packed).values[0], truth, rtol=2e-10, atol=2e-10)
    for rho in (.031, np.sqrt(3)*2*np.pi/40):
        spacing = 100*rho/np.sqrt(k*k-rho*rho)
        detector = dict(kind="physical", shape_yx=(3,3), distance_mm=100.,
                        pitch_mm=(spacing,spacing), center_px=(1.,1.), pixel_counts=False)
        ring = RadialMorphology.from_radial_v1(ref.profile(order=order), optics=ref.optics(),
            config={"Energies": [energy]}, backend_options=dict(detector=detector, powder="2d",
                                                                powder_azimuth_samples=1024))
        qz = -rho**2/(k+np.sqrt(k*k-rho*rho))
        p, s = ref.amplitude(energy, np.hypot(rho,qz), order=order)
        position = sphere.sf_moments(np.array([rho]), max_order=0)[0,0].real
        result = ring.run(factor=lattice).values[0]
        np.testing.assert_allclose([result[1,2], result[2,1]], position*np.abs([p,s])**2,
                                   rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_local_order_identity_and_shared_edit_recovery(tmp_path, gpu):
    xp = np
    if gpu:
        import cupy as xp

    energy = 284.8
    optics = ref.optics()
    mean = (ref.EXTRA + 2*ref.ORD) / 3
    for label in ("matrix", "core"):
        optics[label].update(n_e=mean, n_o=mean)
    payload = ref.profile(order=0.)
    payload["case_ids"] = ("first", "second")
    for name in ("phi", "Qrr", "core_phi", "exterior_phi"):
        payload[name] = np.repeat(payload[name], 2, axis=0)
    payload = {k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in payload.items()}
    angle = np.arccos(1 / np.sqrt(3))
    config = {"Energies": [energy]}
    options = dict(detector=ref.PANEL)
    local = dict(theta_r=angle, S=1., material_ids=("shell",))
    root = RadialMorphology.from_radial_v1(payload, optics=optics, radial_order=local,
                                          config=config, backend_options=options)
    first = root.case("first")
    args = dict(energy_eV=[energy], q_xyz_nm_inv=[[0., 0., 0.], [.3, .4, -.2]])
    assert type(first.form_tensor(**args)) is xp.ndarray
    assert first.to_radial_profile()["schema"] == "radial-morph/2"
    with pytest.raises(ValueError, match="lossless"):
        first.to_radial_v1()
    clone = RadialMorphology.from_radial_v1(first.to_radial_profile(), copy=True, optics=optics,
                                           config=config, backend_options=options)
    frail = (ref.EXTRA[0]**2 + 2*ref.ORD[0]**2)/3 - mean[0]**2
    magnitude = 4*np.pi*(ref.RS**3-ref.RC**3)/3 * frail
    assert abs(magnitude) > 1e-3
    np.testing.assert_allclose(first.form_tensor(**args)[0, 0, 0].tolist(),
                               magnitude*np.eye(3), rtol=0, atol=2e-10)
    factor = sf.from_coordinates(xyz_nm=ref.XYZ)
    path = tmp_path / "validated-profile.h5"
    with sf.prepare(first, host="exterior") as bank:
        snapshot = bank.apply(factor).copy(deep=True)
        original_id = bank.describe()["source_sha256"]
        if gpu:
            producer = xp.cuda.Stream(non_blocking=True)
            consumer = xp.cuda.Stream(non_blocking=True)
            first.wait_on(producer)
        else:
            from contextlib import nullcontext

            producer = consumer = nullcontext()
        with producer:
            payload["Qrr"][1, 2] = 1.
            with pytest.raises(ValueError, match="occupied Qrr"):
                root.mark_modified()
        for source in (first, root):
            with pytest.raises(ValueError, match="call mark_modified"):
                source.form_tensor(**args)
        with pytest.raises(ValueError, match="occupied Qrr"):
            first.mark_modified()
        with pytest.raises(ValueError, match="call mark_modified"):
            first.bind_optics(optics)
        assert bool(xp.isfinite(clone.form_tensor(**args)).all())
        first.release_runtime()
        bank.save(path)
        np.testing.assert_array_equal(bank.apply(factor), snapshot)
        with producer:
            payload["Qrr"][1, 2] = 0.
            first.mark_modified()
        with consumer:
            with sf.prepare(first, host="exterior") as recovered:
                assert recovered.describe()["source_sha256"] == original_id
                np.testing.assert_array_equal(recovered.apply(factor), snapshot)

    with sf.load(path) as saved:
        np.testing.assert_array_equal(saved.apply(factor), snapshot)
    altered = first.to_radial_profile()
    altered["radial_order"]["S"] = .5
    smaller = RadialMorphology.from_radial_v1(altered, optics=optics, config=config,
                                              backend_options=options)
    with sf.prepare(smaller, host="exterior") as fresh:
        assert fresh.describe()["source_sha256"] != original_id
        np.testing.assert_allclose(fresh.apply(factor), .25*snapshot, rtol=1e-10, atol=1e-13)
    shifted_optics = ref.optics()
    first.bind_optics(shifted_optics)
    with sf.prepare(first, host="exterior") as fresh:
        assert fresh.describe()["source_sha256"] != original_id
    with pytest.raises(ValueError, match="occupied Qrr"):
        RadialMorphology.from_radial_v1(ref.profile(), radial_order=dict(local, S=0.))
    with pytest.raises(ValueError, match="disjoint materials"):
        RadialMorphology.from_radial_v1(ref.profile(order=0.), radial_order=local,
                                      euler_order=dict(theta=.3, S=0., material_ids=("shell",)))


@pytest.mark.parametrize(("angle", "center", "pointing", "masked"), [
    (0., (2., 2.), "following", (2, 2)),
    (-10., (2., 2.), "following", (2, 2)),
    (10., (2., 2.), "following", (2, 2)),
    (10., (1., 2.), "fixed", (2, 3)),
    (10., (2.5, 2.5), "following", None),
])
def test_calibrated_forward_pixel_archive(tmp_path, angle, center, pointing, masked):
    theta = np.deg2rad(angle)
    pitch = 100*np.tan(np.deg2rad(10.))/2
    opts = dict(detector=dict(kind="physical", shape_yx=(5, 5), distance_mm=100.,
                              center_px=center, pitch_mm=(pitch, pitch),
                              pointing=pointing, pixel_counts=True),
                k_in=(np.sin(theta), 0., np.cos(theta)))
    m = RadialMorphology.from_radial_v1(ref.profile(), optics=ref.optics(),
                                       config={"Energies": [284.8]}, backend_options=opts)
    expected = np.ones((5, 5), dtype=bool)
    if masked is not None:
        expected[masked] = False
    data = m.run()
    np.testing.assert_array_equal(np.isfinite(data.values[0]), expected)
    assert abs(m.form_tensor(q_xyz_nm_inv=[[0., 0., 0.]], energy_eV=[284.8])[0, 0, 0, 0, 0]) > 0
    path = tmp_path / "beam.h5"
    with sf.prepare(m, host="exterior") as bank:
        bank.save(path)
    with sf.load(path) as bank:
        np.testing.assert_array_equal(bank.apply(sf.unity()), data)


@pytest.mark.parametrize(("layout", "physical", "mode", "cap", "powder", "gpu"), [
    ("integrated", True, "union", .31, False, False),
    ("i_only", False, "intersection", .31, False, False),
    ("i_para_i_perp", True, "intersection", .31, True, False),
    ("i_a", False, "union", .44, True, False),
    pytest.param("i_only", True, "intersection", .31, True, True, marks=pytest.mark.gpu),
])
def test_active_reduction_uses_native_capped_donors(tmp_path, layout, physical, mode, cap, powder, gpu):
    panel = (dict(kind="physical", shape_yx=(15, 15), center_px=(7., 7.),
                  distance_mm=100., pitch_mm=(5., 5.)) if physical
             else dict(kind="reciprocal", shape_yx=(15, 15), step_nm_inv=(.084, .084)))
    opts = dict(detector=panel, result_layout=layout, result_q_grid_mode=mode)
    if powder:
        opts.update(powder="2d", powder_azimuth_samples=24)
    energies = (284.8, 530., 284.8)
    optics = {key: dict(energy_eV=energies[:2], n_e=[row["n_e"][0]]*2, n_o=[row["n_o"][0]]*2)
              for key, row in ref.optics().items()}
    line = sf.line(spacing_nm=41., repeats=3)
    model_args = dict(optics=optics, config={"Energies": energies})
    payload = ref.profile()
    if gpu:
        import cupy as cp

        payload = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in payload.items()}
    full_model = RadialMorphology.from_radial_v1(payload, backend_options=opts, **model_args)
    full = full_model.run(factor=line)
    m = RadialMorphology.from_radial_v1(payload, backend_options=dict(opts, q_max=cap), **model_args)
    actual = m.run(factor=line)
    want = full.sel(q=full.q <= cap)
    np.testing.assert_array_equal(actual.q, want.q)
    path = tmp_path / "cropped.h5"
    with sf.prepare(m, host="exterior") as bank:
        bank.save(path)
    with sf.load(path) as bank:
        replay = bank.apply(line)
        for got in (actual, replay):
            if layout in ("i_a", "i_para_i_perp"):
                assert set(got.data_vars) == set(want.data_vars)
                np.testing.assert_allclose(got.to_dataarray(), want.to_dataarray(), rtol=1e-10, atol=1e-11)
            else:
                np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-11)
        if physical and mode == "intersection":
            # The upper native donor at 530 eV is above the requested cap.
            angles = np.linspace(0., np.arctan(np.sqrt(2)*35/100), 12)
            native_q = 4*np.pi*530/ref.HC * np.sin(angles/2)
            center = float(want.q[-1])
            upper = np.searchsorted(native_q, center)
            assert .32 < native_q[upper] < .35
            with pytest.raises(ValueError, match="support"):
                bank.apply(sf.table(q_nm_inv=[0., .32], values=[2., 2.]))
            covered = sf.table(q_nm_inv=[0., .35], values=[2., 2.])
            unity = bank.apply(sf.unity())
            weighted = bank.apply(covered)
            if layout == "i_only":
                np.testing.assert_allclose(weighted, 2*unity, rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(weighted, m.run(factor=covered), rtol=1e-10, atol=1e-11)
                solo = RadialMorphology.from_radial_v1(payload, optics=optics, config={"Energies": [530.]},
                                                      backend_options=opts)
                native = solo.run().values[0]
                np.testing.assert_allclose(solo.run().q, native_q, rtol=1e-13, atol=1e-15)
                ramp = sf.table(q_nm_inv=[0., .35], values=[1., 1.7])
                donors = slice(upper-1, upper+1)
                expected = np.interp(center, native_q[donors], native[donors]*(1+2*native_q[donors]))
                np.testing.assert_allclose(bank.apply(ramp).values[1, -1], expected, rtol=1e-10)
                full_coverage = sf.table(q_nm_inv=[0., .8], values=[1., 1.])
                with sf.prepare(full_model, host="exterior", for_factors=(full_coverage,)) as full_bank:
                    np.testing.assert_allclose(full_bank.apply(full_coverage), full_bank.apply(sf.unity()),
                                               rtol=1e-10, atol=1e-11)
                    np.testing.assert_allclose(full_model.run(factor=full_coverage), full_bank.apply(sf.unity()),
                                               rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("replay", ["cpu", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_spin_resolution_uses_independent_grids_and_signed_sine(replay):
    from scipy.special import j0
    from NRSS._structure_spin_trial import _harmonic_drift

    reference = np.array([[1., 2.], [.15, -.2], [.07, -.13]])
    perturbed = reference.copy()
    perturbed[2] *= -1
    di, da, resolved = _harmonic_drift(np, perturbed, reference)
    assert resolved and di > .005 and da > .002

    rho = .38
    phase = 48.
    angle = np.pi/48
    k = 2*np.pi*284.8/ref.HC
    pitch = 100*rho/np.sqrt(k*k-rho*rho)
    panel = dict(kind="physical", shape_yx=(3, 3), distance_mm=100., pitch_mm=(pitch, pitch))
    m = RadialMorphology.from_radial_v1(ref.profile(), optics=ref.optics(), config={"Energies": [284.8]},
                                       backend_options=dict(detector=panel, powder="2d", powder_azimuth_samples=24))
    positions = [[0., 0., 0.], [phase/rho*np.cos(angle), phase/rho*np.sin(angle), 0.]]
    pack = sf.from_coordinates(xyz_nm=positions)
    with sf.prepare(m, host="exterior") as bank:
        with pytest.raises(ValueError, match="resolution remains unresolved"):
            bank.apply(pack, positional_samples=24, resolution="strict", replay=replay)
        with pytest.raises(ValueError, match="workspace cap|unresolved"):
            bank.apply(pack, positional_samples=24, resolution="strict", max_bytes=1024, replay=replay)
        got = bank.apply(pack, positional_samples=1025, resolution="strict", replay=replay)
        single = bank.apply(sf.unity())
        np.testing.assert_allclose(got.values[0, 1, 2]/single.values[0, 1, 2], 1+j0(phase), rtol=1e-10)


def test_local_endpoint_annuli_orders_and_fixed_support_refusal():
    config = {"Energies": [284.8, 284.8]}
    common = dict(optics=ref.optics(), config=config)
    raw = RadialMorphology.from_radial_v1(ref.profile(order=-.5), **common)
    local = RadialMorphology.from_radial_v1(ref.profile(order=0.),
        radial_order=dict(theta_r=np.pi/2, S=1., material_ids=("shell",)), **common)
    annuli = sf.annuli([.06, .08])
    with sf.prepare(raw, host="exterior", annuli=annuli) as one:
        with sf.prepare(local, host="exterior", annuli=annuli) as two:
            np.testing.assert_allclose(one.apply(sf.unity()).integral, two.apply(sf.unity()).integral,
                                       rtol=1e-10, atol=1e-11)
    cell = sf.triangular(spacing_nm=12., ideal=True)
    one = sf.orders(raw, cell, host="exterior", q_max_nm_inv=1.)
    two = sf.orders(local, cell, host="exterior", q_max_nm_inv=1.)
    for name in one.data_vars:
        np.testing.assert_allclose(one[name], two[name], rtol=1e-10, atol=1e-11)

    axis = dict(theta=.6, S=1., material_ids=("shell",))
    fixed = RadialMorphology.from_radial_v1(ref.profile(order=0.), euler_order=axis, **common,
        backend_options=dict(detector=ref.PANEL, powder="3d"))
    with pytest.raises(ValueError, match="spherical covariance"):
        fixed.run()
    fixed_annuli = RadialMorphology.from_radial_v1(ref.profile(order=0.), euler_order=axis, **common)
    with pytest.raises(ValueError, match="spherical|fixed"):
        sf.prepare(fixed_annuli, host="exterior", annuli=annuli)


@pytest.mark.gpu
def test_finite_cartesian_calibrated_support_in_exact_and_compact():
    from NRSS import SFieldMode
    from NRSS.morphology import Material, Morphology

    field = np.zeros((5, 7, 9), dtype=np.float32)
    field[1:4, 2:5, 3:6] = 1.
    energies = [284.8, 530., 284.8]
    materials = {
        i: Material(i, f, S=SFieldMode.ISOTROPIC, energies=energies,
                    opt_constants={e: row for e in set(energies)})
        for i, f, row in ((1, field, (.009, .003)*2), (2, 1-field, (.003, .001)*2))
    }
    panel = dict(kind="physical", shape_yx=(7, 9), distance_mm=100., pitch_mm=(7., 7.))
    config = {"Energies": energies}
    line = sf.line(spacing_nm=41., repeats=3)
    opts = dict(detector=panel, q_max=.3)
    m = Morphology(2, materials, PhysSize=1., config=config, backend="cupy-rsoxs", backend_options=opts)
    with sf.prepare(m, host=2, sampling="exact") as exact, sf.prepare(m, host=2, sampling="compact") as compact:
        a, b = exact.apply(line), compact.apply(line)
        assert compact.describe()["sampling"]["method"].startswith("compact_")
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        assert np.isfinite(a).any()
        np.testing.assert_allclose(np.nanmax(abs(a-b))/np.nanmax(abs(a)), 0, atol=1e-4)
    results = []
    for cutoff in ({}, {"q_max": .3}):
        options = dict(detector=panel, result_layout="i_only", result_q_grid_mode="intersection", **cutoff)
        m = Morphology(2, materials, PhysSize=1., config=config, backend="cupy-rsoxs", backend_options=options)
        with sf.prepare(m, host=2) as bank:
            results.append(bank.apply(line))
    full, capped = results
    np.testing.assert_allclose(capped, full.sel(q=full.q <= .3), rtol=1e-10, atol=1e-12)
    t = np.deg2rad(10.)
    m = Morphology(2, materials, PhysSize=1., config=config, backend="cupy-rsoxs",
                   backend_options=dict(detector=panel, k_in=(np.sin(t), 0., np.cos(t))))
    with sf.prepare(m, host=2) as bank:
        data = bank.apply(line)
        assert np.isnan(data[:, 3, 4]).all()
        assert int(np.isfinite(data[0]).sum()) == 62
