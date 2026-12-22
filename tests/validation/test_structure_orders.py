"""Independent signed reciprocal geometry and translated cell checks."""

import numpy as np
import pytest

from NRSS import SFieldMode, structure as sf
from NRSS._detector_geometry import HC_EV_NM
from NRSS.morphology import Material, Morphology


ENERGY = 285.
PITCH = .4
OPTICS = ((.015, .005, .015, .005), (.007, .012, .007, .012))


def _cell():
    shape = (7, 90, 52)
    material_fields = np.zeros((3, *shape), dtype=np.float32)
    for i, (z, y, x) in enumerate(((2, 17, 11), (4, 14, 13))):
        material_fields[i, z, y, x] = material_fields[i, z, y+45, x+26] = 1
    material_fields[2] = 1-material_fields[:2].sum(axis=0)
    mats = {
        i: Material(i, field, S=SFieldMode.ISOTROPIC, energies=[ENERGY],
                    opt_constants={ENERGY: row})
        for i, (field, row) in enumerate(zip(material_fields, (*OPTICS, (0.,)*4), strict=True), 1)
    }
    return Morphology(3, materials=mats, PhysSize=PITCH, backend="cupy-rsoxs",
                      config={"Energies": [ENERGY], "EAngleRotation": [0., 1., 0.]},
                      backend_options={"energy_progress_bar": False}), material_fields


def test_reciprocal_triangular_first_three_families():
    from NRSS._structure_orders import reciprocal_orders

    mesh = sf.triangular(spacing_nm=20.93, azimuth_deg=23., ideal=True)
    h, g, rho, area = reciprocal_orders(mesh.vectors_nm, .72)
    first = 4*np.pi/(np.sqrt(3)*20.93)
    np.testing.assert_allclose(np.sort(rho), np.repeat(first*np.sqrt([1, 3, 4]), 6))
    np.testing.assert_allclose(area, np.sqrt(3)/2*20.93**2)
    np.testing.assert_allclose(np.asarray(mesh.vectors_nm) @ g.T, 2*np.pi*h.T, atol=2e-14)
    assert {tuple(row) for row in h} == {tuple(row) for row in -h}


@pytest.mark.gpu
def test_complete_cell_signed_depth_masses_and_sectors():
    morph, fields = _cell()
    table = sf.orders(morph, sf.repeat_cell(sites_per_cell=2), host="vacuum",
                      q_max_nm_inv=.72)
    assert table.attrs["native_order_count"] == len(table.order)
    assert table.attrs["direct_order_count"] == 0
    np.testing.assert_allclose(table.attrs["cell_area_nm2"], 20.8*36.)
    active = table.supported.values[0]
    q = np.column_stack((table.Gx, table.Gy, table.qz[0]))[active]
    k = 2*np.pi*ENERGY/HC_EV_NM
    np.testing.assert_allclose(np.linalg.norm(q+[0., 0., k], axis=1), k)
    delta = [(1-row[0]+1j*row[1])**2-1 for row in OPTICS]
    center = (np.array(fields.shape[1:])-1)/2
    truth = sum(d * np.exp(-1j*q @ ((np.argwhere(field)-center)[:, ::-1]*PITCH).T).sum(axis=1)
                for d, field in zip(delta, fields[:2], strict=True))*PITCH**3
    tensor = table.tensor.values[0, active]
    np.testing.assert_allclose(tensor[:, (0, 3, 5)], np.repeat(truth[:, None], 3, axis=1),
                               atol=1e-7*abs(truth).max(), rtol=5e-6)
    np.testing.assert_array_equal(tensor[:, (1, 2, 4)], 0.)
    odd = ((table.h.values+table.k.values) % 2 != 0)[active]
    assert (abs(tensor[odd, 0]) < 1e-7*abs(truth).max()).all()
    radial = table.rho.values
    indices = list(zip(table.h.values, table.k.values, strict=True))
    split = sorted([radial[indices.index((0, 2))], radial[indices.index((1, 1))]])
    np.testing.assert_allclose(split, [2*np.pi*np.hypot(1/20.8, 1/36.), 4*np.pi/36.], rtol=2e-14)
    plus = indices.index((1, 1))
    minus = indices.index((-1, -1))
    assert abs(float(table.mass[0, plus])-float(table.mass[0, minus])) > 1e-11
    limit = np.max(radial[active])
    reduced = sf.order_powder(table, q_edges_nm_inv=[0, np.mean(split), limit])
    np.testing.assert_allclose(reduced.I.sum(), table.H0.sum())
    np.testing.assert_allclose(reduced.I_para+reduced.I_perp, reduced.I)
    assert reduced.lost_mass.item() == 0.


@pytest.mark.gpu
def test_external_lattice_continuous_targeted_sums():
    morph, _ = _cell()
    lattice = sf.triangular(spacing_nm=20.93, azimuth_deg=7., ideal=True)
    table = sf.orders(morph, lattice, host="vacuum", q_max_nm_inv=.72)
    assert table.attrs["native_order_count"] == 0
    assert table.attrs["direct_order_count"] == len(table.order)
    assert np.unique(np.around(table.rho, 12)).size == 3
    assert np.count_nonzero(table.supported) == 18



def _coverage_table(cap=.8):
    import xarray as xr

    energy = np.array([284.8,285.4,290.])
    k = 2*np.pi*energy/HC_EV_NM
    rho = np.array([.34,.69,.78])
    depth = -rho**2/(k[:,None]+np.sqrt(k[:,None]**2-rho**2))
    q = np.hypot(rho,depth)
    dims = ("energy","order")
    h = np.broadcast_to([8.,3.,2.],q.shape)
    return xr.Dataset(dict(q_abs=(dims,q), q_abs_cap=("energy",np.full(3,cap)),
                           supported=(dims,q<=cap), H0=(dims,h), Hc=(dims,h*.1), Hs=(dims,h*.35)),
                      coords=dict(energy=energy,order=np.arange(len(rho)),rho=("order",rho)),
                      attrs=dict(normalization="per_site",lateral_nyquist_nm_inv=2.))


def test_coverage_empty_partial_outside_and_serialization(tmp_path):
    import xarray as xr

    table = _coverage_table()
    edges = [0.,.1,.3,.4,.9,1.1]
    result = sf.order_powder(table,q_edges_nm_inv=edges,wedge_deg=70.,wedge_azimuth_deg=23.)
    np.testing.assert_array_equal(result.I[:,0],0.)
    np.testing.assert_array_equal(result.coverage[:,0],1.)
    assert np.isnan(result.I[:,3:]).all()
    np.testing.assert_array_equal(result.coverage[:,4],0.)
    np.testing.assert_allclose(result.coverage[:,3],[.66283407045,.66315172135,.66552191203],rtol=5e-8)
    np.testing.assert_array_equal(result.observed_I[:,3],3.)
    np.testing.assert_array_equal(result.observed_I[:,4],0.)
    alpha,u = np.deg2rad([23.,70.])
    para = 8*(u+(.1*np.cos(2*alpha)+.35*np.sin(2*alpha))*np.sin(u))/np.pi
    np.testing.assert_allclose(result.I_para[:,2],para)
    assert np.all(sf.order_powder(table,q_edges_nm_inv=[0.,.2]).lost_mass == 11.)
    path = tmp_path/"orders.nc"
    table.to_netcdf(path)
    with xr.open_dataset(path) as restored:
        xr.testing.assert_identical(sf.order_powder(restored,q_edges_nm_inv=edges,wedge_deg=70.,
                                                    wedge_azimuth_deg=23.),result)
    legacy = sf.order_powder(table.drop_vars("q_abs_cap"),q_edges_nm_inv=edges)
    assert np.isnan(legacy.coverage).all() and np.isnan(legacy.I).all()
    np.testing.assert_array_equal(legacy.observed_I,result.observed_I)


def test_moving_order_crosses_full_q_bin_and_shifted_detector():
    table = _coverage_table()
    boundary = (table.q_abs.values[0,1]+table.q_abs.values[-1,1])/2
    moving = sf.order_powder(table,q_edges_nm_inv=[.6,boundary,.75],radial="q_abs")
    np.testing.assert_array_equal(moving.observed_I[[0,-1]],[[0.,3.],[3.,0.]])
    assert moving.valid.all()

    detector = dict(kind="physical",shape_yx=(10,14),distance_mm=95.,
                    center_px=(2.5,8.5),pitch_mm=(5.,5.))
    clipped = sf.order_powder(table,q_edges_nm_inv=[.1,.6],wedge_deg=64.,wedge_azimuth_deg=31.,detector=detector)
    assert clipped.valid.all()
    beta = (np.arange(32768)+.5)*2*np.pi/32768
    k = 2*np.pi*float(table.energy[0])/HC_EV_NM
    radius = float(table.rho[0])
    x = 95*radius/np.sqrt(k*k-radius*radius)*np.cos(beta)/5+2.5
    y = 95*radius/np.sqrt(k*k-radius*radius)*np.sin(beta)/5+8.5
    accepted = (x>=-.5)&(x<=13.5)&(y>=-.5)&(y<=9.5)
    harmonic = 8*(1+.1*np.cos(2*beta)+.35*np.sin(2*beta))
    fields = [accepted]
    for alpha in np.deg2rad([31.,121.]):
        fields.append(accepted & (abs((beta-alpha+np.pi/2)%np.pi-np.pi/2)<=np.deg2rad(32.)))
    for name,mask in zip(("I","I_para","I_perp"),fields,strict=True):
        np.testing.assert_allclose(clipped[name][0,0],(harmonic*mask).mean(),atol=8e-4)
    np.testing.assert_allclose(clipped.known_outside_aperture_mass[0],8.-clipped.I[0,0])


def test_square_nyquist_area_is_not_a_circular_cap():
    table = _coverage_table()
    table.attrs["lateral_nyquist_nm_inv"] = .4
    result = sf.order_powder(table,q_edges_nm_inv=[0.,.6])
    np.testing.assert_allclose(result.coverage, .8**2/(np.pi*.6**2), rtol=1e-7)
    assert np.isnan(result.I).all()


@pytest.mark.gpu
def test_specimen_nyquist_rotates_with_generated_orders():
    length = 2*np.pi/.45
    field = np.zeros((3,3,3),dtype=np.float32)
    field[1,1,1] = 1.
    material = Material(1,field,S=SFieldMode.ISOTROPIC,energies=[ENERGY],
                        opt_constants={ENERGY:OPTICS[0]})
    fine_pitch,coarse_pitch = np.pi/.90,np.pi/.40

    def measure(angle,pitch):
        a = np.radians(angle)
        v = length*np.array(((np.cos(a),np.sin(a),0.),(-np.sin(a),np.cos(a),0.)))
        morph = Morphology(1,materials={1:material},PhysSize=pitch,backend="cupy-rsoxs",
                           config={"Energies":[ENERGY],"EAngleRotation":[0.,1.,0.]},
                           backend_options={"energy_progress_bar":False})
        order = sf.orders(morph,sf.periodic_lattice(vectors_nm=v),host="vacuum",q_max_nm_inv=.7)
        return sf.order_powder(order,q_edges_nm_inv=[.44,.46],wedge_deg=22.5,wedge_azimuth_deg=45.)

    axial = measure(0.,coarse_pitch)
    diagonal = measure(45.,coarse_pitch)
    reference = measure(45.,fine_pitch)
    for name in ("valid","valid_para","valid_perp"):
        assert not axial[name].item()
        assert not diagonal[name].item()
        assert reference[name].item()
    assert axial.coverage_para.item() == 1.
    assert not axial.guaranteed_coverage.any()
    for key in ("observed_I","observed_I_para","observed_I_perp"):
        assert axial[key].item() == 0.
        assert diagonal[key].item() > 0.
        np.testing.assert_allclose(diagonal[key]/coarse_pitch**6,reference[key]/fine_pitch**6,rtol=1e-12)


def test_radial_signed_orders_absolute_tensor_and_optical_mass():
    from NRSS.radial import RadialMorphology
    if __package__:
        from . import _radial_truth as radial
    else:
        import _radial_truth as radial

    energies = (285., 530., 285.)
    optics = radial.optics()
    for record in optics.values():
        for key in ('n_e', 'n_o'):
            record[key] = np.repeat(record[key][0], 2)
        record['energy_eV'] = np.array([285., 530.])
    order = -.25
    morphology = RadialMorphology.from_radial_v1(radial.profile(order=order), optics=optics,
                                                 config=dict(Energies=energies),
                                                 backend_options=dict(polarization_angle_deg=17.))
    with pytest.raises(ValueError, match="explicit external lattice"):
        sf.orders(morphology, sf.repeat_cell(), host="exterior", q_max_nm_inv=.31)
    d = 34.
    p = sf.triangular(spacing_nm=d, ideal=True)
    r = sf.periodic_lattice(vectors_nm=[[d, 0., 0.], [0., np.sqrt(3)*d, 0.]],
                            fractional_basis=[[0., 0.], [.5, .5]])
    result = sf.orders(morphology, p, host="exterior", q_max_nm_inv=.61)
    rect = sf.orders(morphology, r, host="exterior", q_max_nm_inv=.61)
    assert result.attrs["Fourier_origin"] == "radial_profile_center"
    assert "lateral_nyquist_nm_inv" not in result.attrs
    np.testing.assert_array_equal(result.energy, energies)
    np.testing.assert_array_equal(result.tensor[0], result.tensor[2])
    np.testing.assert_array_equal(result.supported[0], result.supported[2])
    electric = np.array([np.cos(np.deg2rad(17)), np.sin(np.deg2rad(17)), 0.])
    for i, energy in enumerate(energies):
        mask = result.supported.values[i]
        q = np.column_stack((result.Gx, result.Gy, result.qz[i]))
        k = 2*np.pi*energy/HC_EV_NM
        outgoing = q[mask]/k + [0, 0, 1]
        np.testing.assert_allclose(np.linalg.norm(outgoing, axis=-1), 1, atol=2e-15)
        tensor = radial.tensor(radial.CAL[0], q[mask], order=order)
        j,k_index = np.triu_indices(3)
        np.testing.assert_allclose(tensor[..., j, k_index], result.tensor.values[i, mask], rtol=1e-10, atol=2e-10)
        induced = tensor @ electric
        transverse = induced - outgoing*(induced*outgoing).sum(axis=-1, keepdims=True)
        area = np.sqrt(3)*d*d/2
        expected = (k*k/(4*np.pi))**2*(2*np.pi)**2/area*(abs(transverse)**2).sum(axis=-1)
        np.testing.assert_allclose(expected, result.mass.values[i, mask], rtol=1e-10, atol=2e-12)
    odd = (rect.h.values + rect.k.values) % 2 == 1
    assert rect.supported.values[:, odd].any()
    np.testing.assert_allclose(rect.mass.values[:,odd][rect.supported.values[:,odd]], 0., atol=5e-26)
    for aperture in (None, dict(kind="physical", shape_yx=(17, 17), distance_mm=100.,
                                pitch_mm=(6., 6.), center_px=(5.5, 7.5))):
        a = sf.order_powder(result, q_edges_nm_inv=[0., .19, .3, .56, .7], detector=aperture,
                            wedge_deg=76., wedge_azimuth_deg=21.)
        b = sf.order_powder(rect, q_edges_nm_inv=[0., .19, .3, .56, .7], detector=aperture,
                            wedge_deg=76., wedge_azimuth_deg=21.)
        for channel in ("I", "I_para", "I_perp", "A", "coverage"):
            np.testing.assert_allclose(a[channel], b[channel], rtol=1e-10, atol=3e-12)
        assert np.all(a.valid.values[:,0])
        np.testing.assert_array_equal(a.I[:,0], 0.)
        if aperture is None:
            assert np.isnan(a.I[:,-1]).all()
    moved = sf.orders(morphology, sf.triangular(spacing_nm=37., ideal=True), host="exterior", q_max_nm_inv=.61)
    assert float(moved.rho.min()) < float(result.rho.min())
