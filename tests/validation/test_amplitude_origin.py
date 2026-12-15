"""Independent point and tensor controls at and near the suppressed forward bin."""

import json
import math

import numpy as np
import pytest

from NRSS import QField, SFieldMode
from NRSS.morphology import Material, Morphology

HC = 1239.84197
ENERGIES = (280., 284.8, 291.)


def _materials(phi, host_optics, particle_optics):
    return {
        1: Material(1, phi, SFieldMode.ISOTROPIC, energies=ENERGIES, opt_constants=particle_optics),
        2: Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=ENERGIES, opt_constants=host_optics),
    }


def _thin_perpendicular_ring_at_half_bin(k, step, nodes):
    # Piecewise bilinear interpolants of the analytical point responses
    # inside the first native grid cell, followed by the detector's radial
    # interpolation. For q along X and E along Y the result is H0 - Hc.
    angle = np.arange(nodes)*(2*np.pi/nodes)
    cs, sn = np.cos(angle), np.sin(angle)
    span = k/math.ceil(4*k/step)
    half = step/2
    low = np.floor(half/span)*span

    def value(radius):
        xx = 1 - abs(cs)*radius*step/k**2
        yy = 1 - abs(sn)*radius*step/k**2
        xy = -2*cs*sn*(radius/k)**2
        return np.mean((xx+yy - (xx-yy)*np.cos(2*angle) - xy*np.sin(2*angle))/2)

    return np.interp(half, (low, low+span), (value(low), value(low+span)))


@pytest.mark.physics_validation
@pytest.mark.gpu
@pytest.mark.parametrize("powder", ["none", "2d", "3d"])
def test_public_center_and_half_bin_keep_the_point_excess(powder):
    """E along Y gives constant normalized point power along the XZ cut."""
    energy = 284.8
    k = 2*np.pi*energy/HC
    size = 25
    # For the first off-axis pixel set the exact transverse q to half a bin.
    half = np.pi/size
    distance = 100.
    pitch = distance*half/np.sqrt(k*k-half*half)
    shape = (1, size, size) if powder == "2d" else (size,)*3
    options = dict(powder=powder, interpolation="linear_amplitude", polarization=(0., 1., 0.),
                   detector=dict(kind="physical", shape_yx=(5, 7), distance_mm=distance, pitch_mm=(pitch, pitch)))
    if powder == "2d":
        options["powder_azimuth_samples"] = 256
    # Distinct complex optical weights keep the uniform host and the point separate.
    oa = {e: [.009, .005+e/200000]*2 for e in ENERGIES}
    ob = {e: [.002, .008-e/200000]*2 for e in ENERGIES}
    ca, cb = (complex(1-d[energy][0], d[energy][1])**2-1 for d in (oa, ob))
    scale = (k*k/(4*np.pi))**2 * abs(ca-cb)**2 * .875**2
    expected = (1., _thin_perpendicular_ring_at_half_bin(k, 2*half, 256) if powder == "2d" else 1.)
    for host in (0, 1/1024):
        phi = np.full(shape, host, dtype=np.float32)
        phi[tuple(n//2 for n in shape)] += .875
        model = Morphology(2, _materials(phi, ob, oa), PhysSize=1.,
                           config={"Energies": list(ENERGIES)}, backend_options=options)
        result = model.run(stdout=False, stderr=False)
        cut = result.sel(energy=energy).values[2, 3:5] / scale
        # The 2D source panel samples intensities before the final ring and
        # detector interpolants. The shell route also renders onto the panel.
        np.testing.assert_allclose(cut, expected, rtol=2e-4 if powder == "3d" else 2e-5)
        meta = json.loads(result.attrs["ray_geometry"])
        assert meta["forward_fourier_sample"] == "phase_aligned_axial_mean"
        if powder == "3d":
            assert meta["powder_3d_method_counts"] == {"reused_grams": 3}
            from NRSS.backends._cupy_powder_shell import SHELL_METHOD_KEY
            model._backend_runtime_state[SHELL_METHOD_KEY] = "analytic"
            direct = model.run(stdout=False, stderr=False)
            valid = np.isfinite(direct.values)
            np.testing.assert_array_equal(valid, np.isfinite(result.values))
            np.testing.assert_allclose(direct.values[valid], result.values[valid], rtol=2e-5)


@pytest.mark.physics_validation
@pytest.mark.gpu
def test_off_center_anisotropic_amplitude_agrees_for_q_and_euler():
    """A Q population and its oriented Euler material have the same tensor."""
    shape = (3, 11, 14)
    phi = np.full(shape, .001, dtype=np.float32)
    phi[1, 4, 8] = .72
    angles = (.62, 1.03)
    polar, azimuth = angles
    axis = np.array([np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar)])
    population = .7
    tensor = (3*np.outer(axis, axis)-np.eye(3)) * population/2
    q = QField.from_tensor(*(np.full(shape, tensor[i, j], np.float32)
                             for i, j in ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2))),
                           f_A=population, optical_convention="population")
    energies = [284.8]
    optics = {284.8: [.034, .018, .006, .011]}
    host = {284.8: [.008, .005]*2}
    materials = {
        2: Material(2, 1-phi, SFieldMode.ISOTROPIC, energies=energies, opt_constants=host),
    }
    outputs = []
    for orientation in (dict(S=np.full_like(phi, population), theta=np.full_like(phi, polar),
                             psi=np.full_like(phi, azimuth)), {"Q": q}):
        materials[1] = Material(1, phi, energies=energies, opt_constants=optics, **orientation)
        morph = Morphology(2, materials, PhysSize=1.2, config={"Energies": energies},
                           backend_options=dict(interpolation="linear_amplitude", k_in=(.23, -.07, 1),
                                                detector=dict(kind="physical", shape_yx=(7, 9),
                                                              distance_mm=29, pitch_mm=(1.8, 2.3))))
        outputs.append(morph.run(stdout=False, stderr=False))
    np.testing.assert_array_equal(np.isfinite(outputs[0]), np.isfinite(outputs[1]))
    np.testing.assert_allclose(outputs[0].values, outputs[1].values, rtol=2e-5)
