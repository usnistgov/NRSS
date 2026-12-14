"""Check the radial labels against the sampled detector locations."""
from types import SimpleNamespace

import numpy as np
import pytest

from NRSS.backends.cupy_rsoxs import CupyRsoxsBackendRuntime


@pytest.mark.parametrize("shape", [(32, 32), (29, 40)])
@pytest.mark.parametrize("chi_convention", ["centered", "legacy_igor"])
def test_cupy_radial_labels_follow_sampled_q(shape, chi_convention):
    runtime = CupyRsoxsBackendRuntime()
    morphology = SimpleNamespace(
        NumZYX=(1, *shape), PhysSize=2., backend_options={"chi_convention": chi_convention},
    )
    qy, qx = (2. * np.pi * np.fft.fftshift(np.fft.fftfreq(n, d=2.)) for n in shape)
    detector = 10. + qy[:, None] + qx[None, :]
    plan = runtime._reduced_result_plan(
        morphology=morphology, projection_shape=shape, energies=(285.,), cp=np, result_layout="integrated",
    )
    observed = runtime._integrate_projection_chunk(detector[None, ...], energy_start=0, reduction_plan=plan, cp=np)
    assert plan.attrs["radial_grid_convention"] == "sampled_q_v1"
    interior = plan.q < min(np.max(abs(qy)), np.max(abs(qx))) / 2
    q = plan.q[interior]
    assert len(q) > 5
    for index in (0, 45, 90, 180):
        angle = index - 179.5 if chi_convention == "centered" else index
        theta = np.deg2rad(angle)
        expected = 10. + q * (np.sin(theta) + np.cos(theta))
        np.testing.assert_allclose(observed[0, index, interior], expected, rtol=0., atol=2e-13)
