"""Small exact signed tensor sums for rays and sparse order controls."""

import math

import numpy as np

from ._cupy_energy_basis import build_energy_basis


def spatial_basis(runtime, morphology, cp, energies, host_column, recorder):
    materials = runtime._runtime_material_views(morphology, cp, required_components=tuple(range(6)))
    return build_energy_basis(runtime, morphology, cp, materials, energies, None, "compact_r2c",
                              recorder.execution, recorder=recorder, raw_dc=True,
                              host_optical=host_column, spatial_rows=True)


def occupied_tensor(cp, basis, index, pitch):
    shape = basis.values.shape[1:]
    rows = basis.values.reshape(basis.values.shape[0], math.prod(shape))
    tensor = basis.coefficients[index].astype(cp.complex128) @ rows
    live = cp.flatnonzero(cp.any(tensor != 0, axis=0))
    zyx = cp.stack(cp.unravel_index(live, shape), axis=1)
    xyz = (zyx - (cp.asarray(shape) - 1)/2)[:, ::-1] * pitch
    return xyz, tensor[:, live]


def signed_tensor(cp, q, xyz, voxel_tensor):
    result = cp.zeros((6, len(q)), dtype=cp.complex128)
    for first in range(0, len(q), 512):
        p = q[first:first+512]
        tile = result[:, first:first+512]
        for start in range(0, len(xyz), 1024):
            donor = xyz[start:start+1024]
            tile += voxel_tensor[:, start:start+1024] @ cp.exp(-1j * (donor @ p.T))
    return result
