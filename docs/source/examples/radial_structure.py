"""Run native radial first-Born examples with synthetic optical constants."""

import argparse
from pathlib import Path

import numpy as np

from NRSS import structure as sf
from NRSS.radial import RadialMorphology


def radial_example(bank_path):
    energy = 285.
    payload = dict(schema="radial-morph/1", radius_units="nm", density_mode="volume_fraction",
                   case_ids=("sphere",), material_ids=("matrix", "particle"),
                   r_nm=np.array([3., 5.]),
                   phi=np.array([[[0., 0.], [1., 1.]]]),
                   Qrr=np.zeros((1, 2, 2)),
                   core_phi=np.array([[0., 1.]]), exterior_phi=np.array([[1., 0.]]))
    optics = {
        "matrix": dict(energy_eV=[energy], n_e=[.997+.0005j], n_o=[.997+.0005j]),
        "particle": dict(energy_eV=[energy], n_e=[.989+.004j], n_o=[.995+.001j]),
    }
    detector = dict(kind="physical", shape_yx=(5, 5), distance_mm=100.,
                    center_px=(2., 2.), pitch_mm=(7., 7.))
    config = dict(Energies=[energy])
    case = RadialMorphology.from_radial_v1(payload, optics=optics, config=config,
                                          euler_order=dict(theta=.6, S=.65, material_ids=("particle",)),
                                          backend_options=dict(detector=detector))
    tensor = case.form_tensor(energy_eV=[energy], q_xyz_nm_inv=[[0., 0., 0.], [.1, -.07, .2]])
    assert tensor.shape == (1, 1, 2, 3, 3)
    assert np.isfinite(case.run()).any()

    packing = sf.from_coordinates(xyz_nm=[[0., 0., 0.], [12., 2., .7]])
    moved = sf.from_coordinates(xyz_nm=[[0., 0., 0.], [15., 2., .7]])
    with sf.prepare(case, host="exterior", for_factors=[packing, moved]) as bank:
        expected = bank.apply(packing)
        bank.save(bank_path)
    with sf.load(bank_path) as bank:
        np.testing.assert_array_equal(bank.apply(packing), expected)
        assert not np.allclose(bank.apply(moved), expected, equal_nan=True)

    radial = RadialMorphology.from_radial_v1(
        payload, optics=optics, config=config,
        radial_order=dict(theta_r=.6, S=.65, material_ids=("particle",)),
        backend_options=dict(detector=detector, powder="2d", powder_azimuth_samples=25),
    )
    with sf.prepare(radial, host="exterior") as bank:
        assert np.isfinite(bank.apply(packing, positional_samples=256, resolution="strict")).any()

    intrinsic = RadialMorphology.from_radial_v1(payload, optics=optics, config=config)
    with sf.prepare(intrinsic, host="exterior", annuli=sf.annuli([0., .18, .43])) as bank:
        print("Finite transverse mass", bank.apply(packing).integral.values)
    cell = sf.triangular(spacing_nm=12., ideal=True)
    signed = sf.orders(intrinsic, cell, host="exterior", q_max_nm_inv=1.)
    print("Ideal powder mass", sf.order_powder(signed, q_edges_nm_inv=[0., .57, .72, .95]).I.values)


def compact_example():
    from NRSS import SFieldMode
    from NRSS.morphology import Material, Morphology

    energy = 285.
    field = np.zeros((5, 7, 9), dtype=np.float32)
    field[1:4, 2:5, 3:6] = 1.
    materials = {i: Material(i, v, S=SFieldMode.ISOTROPIC, energies=[energy],
                             opt_constants={energy: row})
                 for i, v, row in ((1, field, (.009, .003)*2), (2, 1-field, (.003, .001)*2))}
    detector = dict(kind="physical", shape_yx=(7, 9), pitch_mm=(3., 3.), distance_mm=100.)
    model = Morphology(2, materials, PhysSize=1., config=dict(Energies=[energy]),
                       backend="cupy-rsoxs", backend_options=dict(detector=detector))
    line = sf.line(spacing_nm=20., repeats=3)
    with sf.prepare(model, host=2, for_factors=[line], sampling="compact") as bank:
        assert np.isfinite(bank.apply(line)).any()
        print("Cartesian sampler", bank.describe()["sampling"]["method"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_path", type=Path, help="New HDF5 response archive")
    parser.add_argument("--cartesian", action="store_true", help="Also exercise the CuPy compact path")
    args = parser.parse_args()
    radial_example(args.bank_path)
    if args.cartesian:
        compact_example()
