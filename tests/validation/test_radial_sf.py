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
                assert len(report["probes"]) == 2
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
