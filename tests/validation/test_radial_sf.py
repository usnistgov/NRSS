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
