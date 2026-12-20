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
