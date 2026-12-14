"""Characterize the public default on a tilted asymmetric morphology."""

import numpy as np
import pytest

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology


@pytest.mark.gpu
@pytest.mark.path_subset("cupy_tensor_coeff")
@pytest.mark.parametrize('energies', ((285.,), (284.7, 285., 285.3)), ids=('one', 'scan'))
def test_public_default_reuses_compact_basis_on_asymmetric_volume(energies, nrss_path):
    """Check native real FFT reuse, detector axes, and host result ownership."""
    pytest.importorskip('cupy')
    shape = (7, 14, 18)
    z, y, x = np.indices(shape)
    fraction = np.zeros(shape, dtype=np.float32)
    fraction[1:3, 4:9, 3:8] = 0.75
    fraction[4:6, 6:11, 9:16] = 0.5
    secondary = np.zeros_like(fraction)
    secondary[2:5, 2:8, 7:12] = 0.125
    materials = {
        1: Material(
            1, Vfrac=fraction, S=0.25 + 0.5 * fraction,
            theta=(0.4 + 0.06 * z + 0.025 * y).astype(np.float32),
            psi=(0.3 + 0.08 * x + 0.03 * z).astype(np.float32),
            energies=energies,
            opt_constants={e: [0.002 + 0.0004 * (e - 285), 0.003, 0.001, 0.0015] for e in energies},
        ),
        2: Material(
            2, Vfrac=secondary, S=SFieldMode.ISOTROPIC, energies=energies,
            opt_constants={e: [0.005, 0.001] * 2 for e in energies},
        ),
        3: Material(
            3, Vfrac=1 - fraction - secondary, S=SFieldMode.ISOTROPIC, energies=energies,
            opt_constants={e: [0.] * 4 for e in energies},
        ),
    }
    voxel_nm = 2.5
    config = {**Morphology.config_default, 'Energies': list(energies), 'RotMask': 1,
              'EAngleRotation': [0., 15., 30.]}
    morphology = Morphology(3, materials=materials, PhysSize=voxel_nm, config=config)

    try:
        morphology._set_private_backend_timing_segments(('energy',))
        array = morphology.run(stdout=False, stderr=False, validate=True)
        assert morphology.backend == 'cupy-rsoxs'
        assert morphology.materials[1].Vfrac is fraction
        assert array.dims == ('energy', 'qy', 'qx')
        assert array.shape == (len(energies), *shape[1:])
        assert array.dtype == np.float32
        np.testing.assert_array_equal(array.energy, energies)
        for name, size in zip(('qy', 'qx'), shape[1:]):
            expected = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(size, d=voxel_nm))
            np.testing.assert_array_equal(array.coords[name], expected)
        assert np.nanmax(array.values) > 0
        execution = morphology.backend_timings['execution']
        assert execution['routes'] == ['compact_r2c']
        assert execution['fallback_reasons'] == []
        assert execution['basis_builds'] == 1
        assert execution['fft_count'] == 9
        assert execution['distinct_energies'] == len(energies)
    finally:
        morphology.release_runtime()
