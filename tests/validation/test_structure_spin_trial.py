"""The private replay integrates the analytical FCC pair with two angular grids."""

import numpy as np
import pytest

if __package__:
    from . import _sf_sphere as sphere
    from .test_structure_sphere import analytic_bank, factors
else:
    import _sf_sphere as sphere
    from test_structure_sphere import analytic_bank, factors


@pytest.mark.parametrize("locked", [False, True], ids=["radial", "locked"])
def test_split_spin_matches_both_closed_form_sector_powers(locked):
    from NRSS._structure_spin_trial import RingSpin

    rho = np.array([sphere.FOCUS, .08, .17, .30, .49])
    chi = np.array([0., np.pi / 2, np.pi / 4, -.63, 1.83])
    nodes, power = analytic_bank(rho, chi, locked, order=24)
    factor = factors()["fcc"]
    expected = sphere.powder(rho, locked, True)
    h0, hc, hs = expected
    expected_panel = h0[:, None] + hc[:, None] * np.cos(2 * chi) + hs[:, None] * np.sin(2 * chi)
    for shift in (0., .5):
        result = RingSpin(vars(nodes), power, 384, shift, np).panel(factor)
        measured = sphere.axial_sectors(result[:, 0], result[:, 1])
        np.testing.assert_allclose(result, expected_panel, rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(measured, sphere.sectors(expected), rtol=2e-10, atol=2e-11)
