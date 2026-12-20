"""Independent signed reciprocal geometry and translated cell checks."""

import numpy as np
import pytest

from NRSS import SFieldMode, structure as sf
from NRSS._detector_geometry import HC_EV_NM
from NRSS.morphology import Material, Morphology


ENERGY = 285.
PITCH = .4
OPTICS = ((.015, .005, .015, .005), (.007, .012, .007, .012))


def _cell():
    shape = (7, 90, 52)
    material_fields = np.zeros((3, *shape), dtype=np.float32)
    for i, (z, y, x) in enumerate(((2, 17, 11), (4, 14, 13))):
        material_fields[i, z, y, x] = material_fields[i, z, y+45, x+26] = 1
    material_fields[2] = 1-material_fields[:2].sum(axis=0)
    mats = {
        i: Material(i, field, S=SFieldMode.ISOTROPIC, energies=[ENERGY],
                    opt_constants={ENERGY: row})
        for i, (field, row) in enumerate(zip(material_fields, (*OPTICS, (0.,)*4), strict=True), 1)
    }
    return Morphology(3, materials=mats, PhysSize=PITCH, backend="cupy-rsoxs",
                      config={"Energies": [ENERGY], "EAngleRotation": [0., 1., 0.]},
                      backend_options={"energy_progress_bar": False}), material_fields


def test_reciprocal_triangular_first_three_families():
    from NRSS._structure_orders import reciprocal_orders

    mesh = sf.triangular(spacing_nm=20.93, azimuth_deg=23., ideal=True)
    h, g, rho, area = reciprocal_orders(mesh.vectors_nm, .72)
    first = 4*np.pi/(np.sqrt(3)*20.93)
    np.testing.assert_allclose(np.sort(rho), np.repeat(first*np.sqrt([1, 3, 4]), 6))
    np.testing.assert_allclose(area, np.sqrt(3)/2*20.93**2)
    np.testing.assert_allclose(np.asarray(mesh.vectors_nm) @ g.T, 2*np.pi*h.T, atol=2e-14)
    assert {tuple(row) for row in h} == {tuple(row) for row in -h}


@pytest.mark.gpu
def test_complete_cell_signed_depth_masses_and_sectors():
    morph, fields = _cell()
    table = sf.orders(morph, sf.repeat_cell(sites_per_cell=2), host="vacuum",
                      q_max_nm_inv=.72)
    assert table.attrs["native_order_count"] == len(table.order)
    assert table.attrs["direct_order_count"] == 0
    np.testing.assert_allclose(table.attrs["cell_area_nm2"], 20.8*36.)
    active = table.supported.values[0]
    q = np.column_stack((table.Gx, table.Gy, table.qz[0]))[active]
    k = 2*np.pi*ENERGY/HC_EV_NM
    np.testing.assert_allclose(np.linalg.norm(q+[0., 0., k], axis=1), k)
    delta = [(1-row[0]+1j*row[1])**2-1 for row in OPTICS]
    center = (np.array(fields.shape[1:])-1)/2
    truth = sum(d * np.exp(-1j*q @ ((np.argwhere(field)-center)[:, ::-1]*PITCH).T).sum(axis=1)
                for d, field in zip(delta, fields[:2], strict=True))*PITCH**3
    tensor = table.tensor.values[0, active]
    np.testing.assert_allclose(tensor[:, (0, 3, 5)], np.repeat(truth[:, None], 3, axis=1),
                               atol=1e-7*abs(truth).max(), rtol=5e-6)
    np.testing.assert_array_equal(tensor[:, (1, 2, 4)], 0.)
    odd = ((table.h.values+table.k.values) % 2 != 0)[active]
    assert (abs(tensor[odd, 0]) < 1e-7*abs(truth).max()).all()
    radial = table.rho.values
    indices = list(zip(table.h.values, table.k.values, strict=True))
    split = sorted([radial[indices.index((0, 2))], radial[indices.index((1, 1))]])
    np.testing.assert_allclose(split, [2*np.pi*np.hypot(1/20.8, 1/36.), 4*np.pi/36.], rtol=2e-14)
    plus = indices.index((1, 1))
    minus = indices.index((-1, -1))
    assert abs(float(table.mass[0, plus])-float(table.mass[0, minus])) > 1e-11
    limit = np.max(radial[active])
    reduced = sf.order_powder(table, q_edges_nm_inv=[0, np.mean(split), limit])
    np.testing.assert_allclose(reduced.I.sum(), table.H0.sum())
    np.testing.assert_allclose(reduced.I_para+reduced.I_perp, reduced.I)
    assert reduced.lost_mass.item() == 0.


@pytest.mark.gpu
def test_external_lattice_continuous_targeted_sums():
    morph, _ = _cell()
    lattice = sf.triangular(spacing_nm=20.93, azimuth_deg=7., ideal=True)
    table = sf.orders(morph, lattice, host="vacuum", q_max_nm_inv=.72)
    assert table.attrs["native_order_count"] == 0
    assert table.attrs["direct_order_count"] == len(table.order)
    assert np.unique(np.around(table.rho, 12)).size == 3
    assert np.count_nonzero(table.supported) == 18
