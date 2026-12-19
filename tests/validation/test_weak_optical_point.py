"""Absolute spectral power for a centered, partially oriented point in vacuum."""

import json

import numpy as np
import pytest

from NRSS import QField, SFieldMode
from NRSS.morphology import Material, Morphology


def _chi_y(row, aligned, convention):
    """Independent principal susceptibilities for a director along the incident E."""
    dp, bp, do, bo = map(float, row)

    def chi(d, b):
        return complex(d*d - 2*d - b*b, 2*b*(1-d))

    parallel = chi(dp, bp)
    if convention == "ensemble":
        # Isotropically distributed directors average the squared indices.
        random = (parallel + 2*chi(do, bo)) / 3
    else:
        # The Euler and population isotropic component uses the mean index.
        random = chi((dp + 2*do) / 3, (bp + 2*bo) / 3)
    return aligned * parallel + (1-aligned) * random


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("convention", ["euler", "population", "ensemble"])
def test_weak_optical_point_spectrum(convention):
    # All weak real decrements disappear if n is rounded to complex64 first.
    optics = {
        280.: [0., 0.] * 2,
        282.: [2.**-32, 0.] * 2,
        283.: [2.**-28, 0., 2.**-31, 0.],
        284.: [0., 1.e-10, 0., 2.e-10],
        285.: [.034, .018, .006, .011],
    }
    optics = {e: list(map(np.float32, row)) for e, row in optics.items()}
    energies = list(optics)
    vacuum = {e: [0.] * 4 for e in energies}
    aligned, excess = .625, .875
    phi = np.zeros((25, 25, 25), dtype=np.float32)
    phi[12, 12, 12] = excess
    if convention == "euler":
        orientation = dict(S=np.full_like(phi, aligned), theta=np.full_like(phi, np.pi/2),
                           psi=np.full_like(phi, np.pi/2))
    else:
        # Q = aligned * (3 yy^T - I) / 2. Only population optics need f_A.
        q = QField.from_tensor(
            *(np.full_like(phi, v) for v in (-aligned/2, aligned, 0., 0., 0.)),
            optical_convention=convention, f_A=aligned if convention == "population" else None,
        )
        orientation = {"Q": q}
    materials = {
        1: Material(1, phi, energies=energies, opt_constants=optics, **orientation),
        2: Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=energies, opt_constants=vacuum),
    }
    distance, pitch = 100., 8.
    detector = dict(kind="physical", shape_yx=(5, 7), distance_mm=distance,
                    pitch_mm=(pitch, pitch), pixel_counts=False)
    options = dict(interpolation="linear_amplitude", polarization=(0., 1., 0.), detector=detector)
    model = Morphology(2, materials, PhysSize=1., config={"Energies": energies}, backend_options=options)
    # Every phase-aligned Fourier sample of the point has the same amplitude,
    # including the repaired center. The outgoing projector gives 1 - s_y**2.
    y, x = np.mgrid[-2:3, -3:4] * pitch
    projection = 1 - y*y / (distance**2 + x*x + y*y)
    try:
        result = model.run(stdout=False, stderr=False)
        meta = json.loads(result.attrs["ray_geometry"])
        assert meta["forward_fourier_sample"] == "phase_aligned_axial_mean"
        for energy, row in optics.items():
            image = result.sel(energy=energy).values
            if energy == 280.:
                np.testing.assert_array_equal(image, 0.)
                continue
            k = 2*np.pi*energy / 1239.84197
            scale = (k*k/(4*np.pi))**2 * abs(excess * _chi_y(row, aligned, convention))**2
            assert np.all(image > 0.), (convention, energy)
            np.testing.assert_allclose(image, scale * projection, rtol=2e-5, atol=0.,
                                       err_msg=f"{convention} at {energy} eV")
    finally:
        model.release_runtime()
