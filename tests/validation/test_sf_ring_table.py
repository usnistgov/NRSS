"""Promote as public-path regressions. CPU arithmetic endpoint assertions are
also required for both q and rho. Use the actual stored canonical radii for ULP
tests on each device. Geometry in this probe matches the original audit.
"""
import numpy as np
import pytest
from NRSS import SFieldMode, structure as sf
from NRSS.morphology import Material, Morphology


def fixture():
    field=np.zeros((32,32,32),dtype=np.float32)
    field[16,16,15]=1
    energies=[284.8]
    mats={i:Material(i,v,S=SFieldMode.ISOTROPIC,energies=energies,opt_constants={284.8:row})
          for i,v,row in ((1,field,(.013,.002)*2),(2,1-field,(.003,.0005)*2))}
    d=dict(kind="physical",pointing="fixed",shape_yx=(5,5),distance_mm=100.,
           pitch_mm=(7.,7.),center_px=(2.,2.),pixel_counts=False)
    options=dict(powder="2d",powder_azimuth_samples=180,detector=d,q_max=.16,
                 result_layout="detector",energy_progress_bar=False)
    return Morphology(2,mats,PhysSize=1.,backend="cupy-rsoxs",
                      config=dict(Energies=energies,EAngleRotation=[0.,1.,0.],WindowingType=0),
                      backend_options=options)


@pytest.mark.gpu
def test_strict_table_checks_only_contributing_rings(tmp_path):
    f=sf.table(q_nm_inv=[.05,.16],values=[2.,2.])
    gap=sf.table(q_nm_inv=[0.,.12],values=[2.,2.])
    path=tmp_path/"strict.h5"
    m=fixture()
    def check(bank):
        raw=bank.apply(sf.unity()).values
        panel=bank.apply(f).values
        assert np.isfinite(panel).sum()==8
        assert np.nanmax(raw)>0.
        np.testing.assert_allclose(panel,2*raw,rtol=1e-11,atol=0,equal_nan=True)
        with pytest.raises(ValueError):
            bank.apply(gap)
    try:
        with sf.prepare(m,host=2,for_factors=(f,)) as bank:
            check(bank)
            bank.save(path)
        with sf.load(path) as restored:
            check(restored)
        with pytest.raises(ValueError):
            with sf.prepare(m,host=2,for_factors=(gap,)):
                pass
    finally:
        m.release_runtime()


@pytest.mark.gpu
@pytest.mark.parametrize("radial", ["q", "rho"])
def test_powder_table_edges_at_canonical_radii(radial, tmp_path):
    morph = fixture()
    try:
        with sf.prepare(morph, host=2) as bank:
            payload = bank._payloads[0]
            rings = np.unique(payload["target_map"][payload["target_live"]])
            edges = payload["ring_" + radial][rings]
            lo, hi = float(edges.min()), float(edges.max())
            raw = bank.apply(sf.unity()).values
            exact = sf.table(q_nm_inv=[lo, hi], values=[2., 2.], radial=radial)
            tail = sf.table(q_nm_inv=[lo, hi], values=[2., 2.], radial=radial, tail="unity")
            for factor in (exact, tail):
                np.testing.assert_allclose(bank.apply(factor).values, 2 * raw, rtol=1e-13, atol=0, equal_nan=True)
            for bounds in ([np.nextafter(lo, np.inf), hi], [lo, np.nextafter(hi, -np.inf)]):
                factor = sf.table(q_nm_inv=bounds, values=[2., 2.], radial=radial)
                with pytest.raises(ValueError, match="lacks required q support"):
                    bank.apply(factor)
                tail = sf.table(q_nm_inv=bounds, values=[2., 2.], radial=radial, tail="unity")
                outside = (payload["ring_" + radial] < bounds[0]) | (payload["ring_" + radial] > bounds[1])
                weight = np.where(outside[payload["target_map"]], 1., 2.).reshape(raw.shape)
                np.testing.assert_allclose(bank.apply(tail).values, weight * raw, rtol=1e-13, atol=0, equal_nan=True)
            path = tmp_path / "canonical.h5"
            bank.save(path)
        with sf.load(path) as reloaded:
            np.testing.assert_allclose(reloaded.apply(exact).values, 2 * raw, rtol=1e-13, atol=0, equal_nan=True)
    finally:
        morph.release_runtime()
