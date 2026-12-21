"""Independent angular, aperture and signed annulus controls."""

import numpy as np
import pytest
import xarray as xr

from NRSS import structure as sf
from NRSS._annular_aperture import aperture_moments, detector_planes
from NRSS._beam import BeamFrame
from NRSS._detector_geometry import DetectorGeometry, HC_EV_NM
from NRSS._structure_annuli import _periodic_interpolation
from test_structure_factor import HOST, OPTICS, _model


def test_angular_resampling_includes_split_even_nyquist():
    rng = np.random.default_rng(118)
    for size in (15, 16):
        sample = rng.normal(size=(3, size))
        for shift in (0., .5):
            angle = (np.arange(67)+shift)*2*np.pi/67
            oracle = (np.fft.fft(sample) @ np.exp(1j*np.outer(np.fft.fftfreq(size)*size,angle))).real/size
            np.testing.assert_allclose(_periodic_interpolation(np,sample,67,shift),oracle,rtol=0,atol=2e-14)


def test_calibrated_aperture_and_rotated_sector_moments():
    beam = BeamFrame.build(angle_deg=17.)
    options = dict(kind="physical",shape_yx=(11,13),distance_mm=93.,
                   center_px=(4.7,6.6),pitch_mm=(4.,3.),arm_axis_lab=(0.,1.,0.),
                   arm_angle_deg=13.,tilt_deg=(4.,-7.),roll_deg=12.,offset_mm=(3.,-2.,4.))
    detector = DetectorGeometry.build(beam,(1,1,1),1.,options)
    field = np.asarray(beam.electric_field)
    e1 = np.cross((0.,0.,1.),field)
    radii = np.array([.15,.24,.42,.58])
    k = 2*np.pi*285./HC_EV_NM
    wedge,alpha = 71.,31.
    moments = aperture_moments(radii,k,field,detector_planes(beam,options),wedge,alpha)
    beta = (np.arange(131072)+.5)*2*np.pi/131072
    c,s = np.cos(beta),np.sin(beta)
    rows = np.column_stack((np.ones_like(c),np.cos(2*beta),np.sin(2*beta)))
    ref = []
    for r in radii:
        h = r/k*(c[:,None]*field+s[:,None]*e1) + [0.,0.,np.sqrt(1-(r/k)**2)]
        pixels,live,_ = detector.inverse_intersection(h,None,np)
        for x,width in zip(pixels,detector.shape[::-1],strict=True):
            live &= (x>=-.5)&(x<=width-.5)
        tests = [live]
        for center in (alpha,alpha+90.):
            chi = (beta-np.deg2rad(center)+np.pi/2)%np.pi-np.pi/2
            tests.append(live & (abs(chi)<=np.deg2rad(wedge/2)))
        ref.append([rows[mask].sum(0)/len(beta) for mask in tests])
    np.testing.assert_allclose(moments,ref,rtol=0,atol=4e-5)
    assert np.max(abs(moments[:,:,2])) > .02


@pytest.mark.gpu
def test_annulus_normal_incidence_public_replay_and_units(tmp_path):
    spec = sf.annuli([[.13,.22],[.27,.37]],wedge_deg=70.,wedge_azimuth_deg=25.)
    factor = sf.from_coordinates(xyz_nm=[(0.,0.,3.)])
    active = _model(dict(structure_host=2,structure_factor=factor,structure_annuli=spec),pitch=.8)
    result = active.run(stdout=False,stderr=False)
    xr.testing.assert_equal(active.scattering_to_xarray(),result)
    base = _model({},pitch=.8)
    path = tmp_path/"annuli.h5"
    with sf.prepare(base,host=2,annuli=spec) as bank:
        replay = bank.apply(factor)
        bank.describe()["annuli"].clear()
        bank.save(path)
        assert bank.describe()["replay_optical_projections"] == 0
    with sf.load(path) as bank:
        saved = bank.apply(factor)
        xr.testing.assert_identical(saved,replay)
        xr.testing.assert_allclose(saved,result,rtol=1e-12)
        xr.testing.assert_allclose(bank.apply(factor,replay="cupy"),saved,rtol=1e-12)
        _,device = next(bank.iter_apply((factor,),replay="cupy"))
        xr.testing.assert_allclose(device,saved,rtol=1e-12)
    obtained = []
    sf.stream(base,host=2,factors=(factor,),annuli=spec,sink=lambda _,r: obtained.append(r))
    xr.testing.assert_allclose(obtained[0],result,rtol=1e-12)

    k = 2*np.pi*result.energy.values/HC_EV_NM
    difference = (1-OPTICS[0]+1j*OPTICS[1])**2-(1-HOST[0]+1j*HOST[1])**2
    scale = abs(difference)**2*(k*k/(4*np.pi))**2
    bounds = np.asarray(spec["rho_edges_nm_inv"])
    last = bounds[:,0]**2+bounds[:,1]**2
    ratio = last[None,:]/(4*k[:,None]**2)
    h0,hc = scale[:,None]*(1-ratio),-scale[:,None]*ratio
    u = np.deg2rad(spec["wedge_deg"])
    d = hc*np.sin(u)*np.cos(np.deg2rad(2*spec["wedge_azimuth_deg"]))/u
    np.testing.assert_allclose(result.I,h0,rtol=1e-6)
    np.testing.assert_allclose(result.I_para,h0+d,rtol=1e-6)
    np.testing.assert_allclose(result.I_perp,h0-d,rtol=1e-6)
    np.testing.assert_allclose(result.integral.sel(aperture="all"),
                               h0*np.pi*np.diff(bounds**2,axis=1).ravel()*.8**6,rtol=1e-6)
    assert np.all(result.support_fraction == 1.)


@pytest.mark.gpu
def test_annulus_clipped_q_limit_and_unsupported_pairing():
    spec = sf.annuli([.1,.27,.4,.6])
    factor = sf.line(spacing_nm=14.,repeats=4)
    m = _model(dict(q_max=.36),pitch=.8)
    with sf.prepare(m,host=2,annuli=spec) as bank:
        result = bank.apply(factor)
    cover = result.support_fraction.sel(aperture="all").values
    assert np.all(cover[:,0]==1.) and np.all((cover[:,1]>0.)&(cover[:,1]<1.)) and np.all(cover[:,2]==0.)
    assert np.isnan(result.I[:,2]).all()
    with pytest.raises(ValueError,match="normal-incidence"):
        sf.prepare(_model(dict(sample_rotation_axis=(0.,1.,0.),sample_rotation_angles=(0.,))),host=2,annuli=spec)

    panel = dict(kind="physical",shape_yx=(8,10),distance_mm=97.,center_px=(6.4,2.2),pitch_mm=(5.1,4.6))
    measurement = sf.annuli([.09,.26,.43],wedge_deg=65.,wedge_azimuth_deg=31.)
    source = _model(dict(detector=panel,polarization_angle_deg=23.),pitch=.8)
    with sf.prepare(source,host=2,annuli=measurement) as bank:
        result = bank.apply(sf.line(spacing_nm=13.,repeats=2))
    assert np.any((result.support_fraction>0.) & (result.support_fraction<1.))
    all_chi = result.transverse_area_nm_inv2.sel(aperture="all")
    np.testing.assert_allclose(result.support_fraction.sel(aperture="all"),
                               all_chi/(np.pi*np.diff(np.square([.09,.26,.43]))))


def test_positional_sharing_dispatch_preserves_harmonics_and_retry(monkeypatch):
    from NRSS import _structure_annuli as impl

    monkeypatch.setattr(impl,"_MAX_POSITION_TILE",256)
    lo,hi = .35,.43
    energies = [270.,325.,360.]
    spec = sf.annuli([lo,hi],wedge_deg=67.,wedge_azimuth_deg=31.)
    meta = dict(field=(1.,0.,0.),energies=energies,planes=[],annuli=spec)
    table = dict(q_nm_inv=[0.,.6],values=[1.,11.])
    factors = (
        sf.triangular(spacing_nm=20.93,repeats=(15,17),azimuth_deg=12.),
        sf.from_coordinates(xyz_nm=[(0.,0.,12.),(9.,3.,12.)]),
        sf.table(**table,radial="rho"),
        sf.from_coordinates(xyz_nm=[(0.,0.,0.),(0.,0.,12.)]),
        sf.table(**table,radial="q"),
        sf.lattice(vectors_nm=[[18.,0.,3.],[0.,14.,0.]],repeats=(2,2)),
    )
    rng = np.random.default_rng(24)
    pairs = [(rng.uniform(.2,1.,(6,16,3)),rng.uniform(.2,1.,(5,12,3))) for _ in energies]

    def evaluate():
        stats = impl._replay_stats()
        values = impl._replay_grid(np,meta,factors,[0,1,2],pairs,lo,hi,16,96,.5,stats,check=True)
        return values,stats

    shared,stats = evaluate()
    np.testing.assert_array_equal([impl._planar(f) for f in factors],[True,True,True,False,False,False])
    assert stats["avoided_position_node_evaluations"] == 16*96*3*2
    with monkeypatch.context() as ctx:
        ctx.setattr(impl,"_planar",lambda _:False)
        separate,off = evaluate()
    np.testing.assert_allclose(shared,separate,atol=1e-13,rtol=1e-13)
    assert stats["position_node_evaluations"] + stats["avoided_position_node_evaluations"] == off["position_node_evaluations"]

    original = impl._contract_tile
    calls = 0

    def fail_once_after_progress(*args):
        nonlocal calls
        contribution = original(*args)
        calls += 1
        if calls == 5:
            raise MemoryError("injected after earlier tiles were committed")
        return contribution

    monkeypatch.setattr(impl,"_contract_tile",fail_once_after_progress)
    retried,after = evaluate()
    assert after["positional_retries"] == 1
    for field in ("committed_tiles","position_node_evaluations","avoided_position_node_evaluations"):
        assert after[field] == stats[field]
    np.testing.assert_allclose(retried,shared,atol=1e-13,rtol=1e-13)


def test_radial_table_knots_endpoints_and_saved_mixed_batch(tmp_path):
    from NRSS._structure_response import PreparedResponse

    energy = 285.
    lo,hi = .30,.40
    lower,peak,upper = .34895,.349,.34905
    bank = np.zeros((10,64,3))
    bank[...,0],bank[...,1],bank[...,2] = 3.,.4,.2
    measurement = sf.annuli([lo,hi],wedge_deg=64.,wedge_azimuth_deg=19.)
    areas = np.pi*(hi**2-lo**2)*np.array([1.,64/180,64/180])
    meta = dict(version=1,payload="transverse_annulus_optical_harmonics",origin="occupied_voxel_center",
                energies=[energy],annuli=measurement,stops=[[hi]],area=[[areas.tolist()]],
                requested_area=[[areas.tolist()]],max_bytes=3*2**20,planes=[],field=[1.,0.,0.],
                pitch_nm=.8,host=2,preparation={})
    payload = [dict(fine_0=bank,check_0=bank[::2,::2])]
    packing = sf.from_coordinates(xyz_nm=[(0.,0.,0.)])
    table = sf.table(q_nm_inv=[lo,lower,peak,upper,hi],values=[1.,1.,21.,1.,1.],radial="rho")
    gap_lo = sf.table(q_nm_inv=[lo+1e-5,hi],values=[1.,1.],radial="rho")
    gap_hi = sf.table(q_nm_inv=[lo,hi-1e-5],values=[1.,1.],radial="rho")
    unity_tail = sf.table(q_nm_inv=[.346,.354],values=[2.,2.],tail="unity",radial="rho")
    path = tmp_path/"tables.h5"
    with PreparedResponse(meta,payload,{}) as original:
        original.save(path)
    with sf.load(path) as response:
        for factor in (gap_lo,gap_hi):
            with pytest.raises(ValueError,match="annular support"):
                response.apply(factor)
            with pytest.raises(ValueError,match="annular support"):
                list(response.iter_apply((packing,factor)))
        unit = response.apply(packing)
        for order in ((packing,table,unity_tail),(unity_tail,table,packing)):
            for factor,ds in response.iter_apply(order):
                if factor == table:
                    scale = 1.+20*(upper-lower)*peak/(hi**2-lo**2)
                elif factor == unity_tail:
                    scale = 1.+(.354**2-.346**2)/(hi**2-lo**2)
                else:
                    scale = 1.
                np.testing.assert_allclose(ds.I,unit.I*scale,rtol=1e-12)
                np.testing.assert_allclose(ds.A,unit.A,rtol=1e-12)


@pytest.mark.gpu
def test_narrow_off_axis_detector_resolves_all_nonempty_apertures():
    k0 = 2*np.pi*285./HC_EV_NM
    offset = 100*.35/np.sqrt(k0*k0-.35**2)
    detector = dict(kind="physical",shape_yx=(5,5),distance_mm=100.,center_px=(2.,2.),
                    pitch_mm=(.030,.030),offset_mm=(offset,0.,0.))
    m = _model(dict(detector=detector),pitch=.8)
    spec = sf.annuli([.30,.40])
    site = sf.from_coordinates(xy_nm=[[0.,0.]])
    with sf.prepare(m,host=2,annuli=spec) as bank:
        result = bank.apply(site)
    x,w = np.polynomial.legendre.leggauss(16)
    xx,yy = offset+.075*x[None,:],.075*x[:,None]
    norm2 = 100**2+xx**2+yy**2
    k = 2*np.pi*result.energy.values/HC_EV_NM
    geom = (k[:,None,None]*100*.075/norm2)**2*w[:,None]*w[None,:]
    expected_area = geom.sum(axis=(1,2))
    expected_power = (geom*(1-xx**2/norm2)).sum(axis=(1,2))/expected_area
    delta = (1-OPTICS[0]+1j*OPTICS[1])**2-(1-HOST[0]+1j*HOST[1])**2
    power_scale = abs(delta)**2*(k*k/(4*np.pi))**2
    np.testing.assert_allclose(result.I[:,0]/power_scale,expected_power,rtol=1e-6)
    np.testing.assert_allclose(result.I_para,result.I,rtol=1e-12)
    np.testing.assert_allclose(result.instrument_area_nm_inv2[:,0,0],expected_area,rtol=1e-9)
    assert np.isnan(result.I_perp).all() and np.isnan(result.A).all()

    missing = sf.table(q_nm_inv=[.20,.35],values=[1.,1.],radial="rho")
    with pytest.raises(ValueError,match="annular support"):
        sf.stream(m,host=2,annuli=spec,factors=[missing],sink=lambda *_:None)
