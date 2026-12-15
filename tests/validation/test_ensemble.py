"""Number reweighting must keep support and form anisotropy after mixing."""

import numpy as np
import pytest
import xarray as xr

from NRSS.ensemble import reweight_particle_sectors, stack_particle_sectors


def _sectors():
    def particle(para, perp, all_chi):
        return xr.Dataset(
            {name: (("energy", "q"), np.asarray([values, values], dtype=float))
             for name, values in zip(("I_para", "I_perp", "I"), (para, perp, all_chi))},
            coords={"energy": [284.8, 286.], "q": [0., .174, .5, .75, 1.]},
        )

    return [
        particle([1., 11., 0., np.nan, 8.], [1., 9., 0., 2., 4.], [1., 10., 0., 3., 6.]),
        particle([5., 30., 0., 4., 6.], [5., 40., 0., 6., np.nan], [5., 35., 0., 5., np.nan]),
    ]


@pytest.mark.physics_validation
@pytest.mark.cpu
def test_weight_batches_preserve_strict_support():
    sectors = stack_particle_sectors(_sectors(), [50., 80.], intensity_units="a.u.")
    weights = xr.DataArray([[1., 1.], [0., 1.], [0., 0.]], dims=("distribution", "particle"),
                           coords={"distribution": ["uniform", "large", "empty"], "particle": [0, 1]})
    result = reweight_particle_sectors(sectors, weights)
    uniform = result.sel(distribution="uniform", energy=284.8)
    np.testing.assert_allclose(uniform.I_para, [3., 20.5, 0., np.nan, np.nan])
    np.testing.assert_allclose(uniform.I_perp, [3., 24.5, 0., np.nan, np.nan])
    np.testing.assert_allclose(uniform.A, [0., -4/45, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(uniform.unsupported_number_fraction, [0., 0., 0., .5, .5])
    assert uniform.I.sel(q=.75) == 4.
    assert uniform.I_unsupported_number_fraction.sel(q=.75) == 0.
    assert result.I_para.sel(distribution="large", energy=284.8, q=.75) == 4.
    assert np.isnan(result.A.sel(distribution="empty")).all()
    permuted = reweight_particle_sectors(
        sectors.isel(particle=[1, 0]), weights.isel(particle=[1, 0]),
    )
    xr.testing.assert_allclose(permuted, result)
    with pytest.raises(ValueError, match="same labeled particle axis"):
        reweight_particle_sectors(sectors, weights.isel(particle=[1, 0]))
    bad_grid = [_sectors()[0], _sectors()[1].assign_coords(q=[0., .1, .5, .75, 1.])]
    with pytest.raises(ValueError, match="coordinates"):
        stack_particle_sectors(bad_grid, [50., 80.], intensity_units="a.u.")


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_gpu_ensemble_reuses_resident_stack():
    import cupy as cp

    sectors = stack_particle_sectors(_sectors(), [50, 80], intensity_units="a.u.", device="gpu")
    assert isinstance(sectors.I_para.data, cp.ndarray)
    weights = np.array([[0.0, 1.], [1., 0.], [0.2, 0.8], [2., 0.06]])
    expected = reweight_particle_sectors(sectors, weights)
    actual = reweight_particle_sectors(sectors, cp.asarray(weights), device="gpu")
    assert isinstance(actual.I_para.data, cp.ndarray)
    xr.testing.assert_allclose(actual.as_numpy(), expected)


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("powder", ["2d", "3d"])
def test_mixing_public_powder_sector_results(powder):
    from tests.validation.test_powder import _point_morphology

    def simulate(delta):
        settings = {"powder_azimuth_samples": 128} if powder == "2d" else {"powder_sphere_order": 4}
        model = _point_morphology("i_para_i_perp", powder=powder, q_max=.55, **settings)
        material = model.materials[1]
        material.opt_constants = {energy: [delta, .008, delta, .008] for energy in model.Energies}
        return model.run(stdout=False, stderr=False)

    small, large = simulate(.003), simulate(.016)
    sectors = stack_particle_sectors([small, large], [52., 98.], intensity_units="a.u.")
    result = reweight_particle_sectors(sectors, [2., 5.], device="gpu").as_numpy()
    p = (2 * small.I_para + 5 * large.I_para) / 7
    s = (2 * small.I_perp + 5 * large.I_perp) / 7
    xr.testing.assert_allclose(result.I_para, p)
    xr.testing.assert_allclose(result.I_perp, s)
    xr.testing.assert_allclose(result.A, (p-s)/(p+s))
