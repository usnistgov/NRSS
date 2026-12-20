"""Small exact signed tensor sums for rays and sparse order controls."""

import math

import numpy as np

from ._cupy_energy_basis import build_energy_basis


def spatial_basis(runtime, morphology, cp, energies, host_column, recorder):
    materials = runtime._runtime_material_views(morphology, cp, required_components=tuple(range(6)))
    return build_energy_basis(runtime, morphology, cp, materials, energies, None, "compact_r2c",
                              recorder.execution, recorder=recorder, raw_dc=True,
                              host_optical=host_column, spatial_rows=True)


def tensor_rows(cp, basis, index):
    shape = basis.values.shape[1:]
    rows = basis.values.reshape(basis.values.shape[0], math.prod(shape))
    return (basis.coefficients[index].astype(cp.complex128) @ rows).reshape(6, *shape)


def occupied_tensor(cp, basis, index, pitch):
    tensor = tensor_rows(cp, basis, index).reshape(6, -1)
    shape = basis.values.shape[1:]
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


def signed_ring_tensor(cp, q, tensor, pitch):
    """Evaluate signed q in rings whose rays share an Ewald depth."""
    nz, ny, nx = tensor.shape[1:]
    z, y, x = [(cp.arange(n, dtype=cp.float64) - (n - 1)/2)*pitch for n in (nz, ny, nx)]
    depths = cp.exp(-1j*q[:, 0, 2, None]*z)
    planes = (depths @ tensor.transpose(1, 2, 3, 0).reshape(nz, -1)).reshape(-1, ny*nx, 6)
    result = cp.empty((len(q), q.shape[1], 6), dtype=cp.complex128)
    for ring, (rays, plane) in enumerate(zip(q, planes, strict=True)):
        for start in range(0, len(rays), 512):
            points = rays[start:start+512]
            px = cp.exp(-1j*points[:, 0, None]*x)
            py = cp.exp(-1j*points[:, 1, None]*y)
            phase = (py[:, :, None]*px[:, None, :]).reshape(len(points), ny*nx)
            result[ring, start:start+len(points)] = phase @ plane
    return result.reshape(-1, 6).T
