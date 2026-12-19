"""Public tests of the physical and historical forward pixel conventions."""
import numpy as np
import pytest

from tests.validation.lib.ewald_registration import detector_run, intensity


@pytest.mark.path_subset("cupy_tensor_coeff")
@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1,9,10), (2,9,10), (8,9,10)])
@pytest.mark.parametrize("order", ("physical", "legacy_igor"))
def test_forward_pixel_convention(nrss_path, shape, order):
    """A lateral cosine gives a known historical forward amplitude."""
    nz, ny, nx = shape
    fraction = (1+np.cos(2*np.pi*np.arange(nx)/nx))/2
    field = np.broadcast_to(fraction,shape)
    energy = 285.
    panel = detector_run(field, [energy], nrss_path, fourier_order=order)
    center = panel.sel(energy=energy, qy=0., qx=0.).item()
    if order == "physical":
        assert np.isnan(center)
        return
    # Only the two x neighbors contribute, each V/4; stencil has 4 or 6 entries.
    replaced_dc = (field.size/2)/(4 if nz==1 else 6)
    ratio = center / intensity(energy, replaced_dc)
    assert ratio == pytest.approx(1., rel=1e-4)

