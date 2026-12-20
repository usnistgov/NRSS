"""Compare the native detector and continuous axial sampling on one thin film."""
from pathlib import Path
import sys

import numpy as np

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology


def run(output):
    z, y, x = np.indices((8, 24, 32), dtype=np.float32)
    fraction = (0.5 + 0.23*np.cos(2*np.pi*x/32 + 0.42*z)
                + 0.16*np.sin(4*np.pi*y/24 - 0.31*z))
    energies = [285., 310.]
    materials = {
        1: Material(1, fraction, SFieldMode.ISOTROPIC, energies=energies,
                    opt_constants={e: [0.006, 0.002]*2 for e in energies}),
        2: Material(2, 1-fraction, name="vacuum", energies=energies),
    }
    config = dict(Energies=energies, WindowingType=0, EAngleRotation=[0., 1., 0.])
    arrays = {}
    for name, options in (("compact", {}), ("continuous", {"depth_sampling": "continuous"})):
        model = Morphology(2, materials, PhysSize=1.5, config=config, backend_options=options)
        try:
            arrays[name] = model.run(stdout=False, stderr=False)
        finally:
            model.release_runtime()
    exact = arrays["continuous"]
    assert np.isnan(exact.sel(qx=0., qy=0.)).all().item()
    np.savez_compressed(output, compact=arrays["compact"].values, continuous=exact.values,
                        qx=exact.qx.values, qy=exact.qy.values, energy=exact.energy.values,
                        geometry=exact.attrs["ray_geometry"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
