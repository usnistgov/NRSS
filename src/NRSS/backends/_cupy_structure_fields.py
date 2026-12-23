"""Small exact signed tensor sums for rays and sparse order controls."""

import math

import numpy as np

from ._cupy_energy_basis import build_energy_basis


def spatial_basis(runtime, morphology, cp, energies, host_column, recorder, *, capture=None):
    materials = runtime._runtime_material_views(morphology, cp, required_components=tuple(range(6)))
    return build_energy_basis(runtime, morphology, cp, materials, energies, None, "compact_r2c",
                              recorder.execution, recorder=recorder, raw_dc=True,
                              host_optical=host_column, spatial_rows=True, spatial_capture=capture)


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


def _ray_scratch(shape, components):
    nz, ny, nx = shape
    return 32*(nx+ny+nz) + 16*components*(nx*ny+nx+1)


def _ring_scratch(shape, components):
    nz, ny, nx = shape
    per_ray = 64*(nx+ny+nx*ny)
    per_ring = 32*(components*ny*nx+nz)
    return per_ray, per_ring


def signed_workspace_minimum(route, shape):
    """Minimum transient storage for one contraction at the requested occupied shape."""
    if route == "signed_sum":
        return 1024*32
    if route == "ray_sum":
        return _ray_scratch(shape, 6)
    if route == "ring_sum":
        return sum(_ring_scratch(shape, 6))
    raise ValueError(f"Unknown signed tensor executor {route!r}.")


def signed_tensor(cp, q, xyz, voxel_tensor, *, workspace_bytes=16*2**20):
    result = cp.zeros((6, len(q)), dtype=cp.complex128)
    rays = min(512, max(1, workspace_bytes//(1024*32)))
    for first in range(0, len(q), rays):
        p = q[first:first+rays]
        tile = result[:, first:first+rays]
        for start in range(0, len(xyz), 1024):
            donor = xyz[start:start+1024]
            tile += voxel_tensor[:, start:start+1024] @ cp.exp(-1j * (donor @ p.T))
    return result


def signed_ray_tensor(cp, q, rows, pitch, *, workspace_bytes=16*2**20):
    """Contract centered spatial rows for independent, signed Ewald rays."""
    nz, ny, nx, components = rows.shape
    axes = [(cp.arange(n, dtype=cp.float64) - (n-1)/2)*pitch for n in (nx, ny, nz)]
    per_ray = _ray_scratch((nz,ny,nx), components)
    block = max(1, min(512, workspace_bytes//per_ray))
    result = cp.empty((len(q), components), dtype=cp.complex128)
    for first in range(0, len(q), block):
        points = q[first:first+block]
        px, py, pz = (cp.exp(-1j*points[:, j, None]*axis) for j,axis in enumerate(axes))
        planes = (pz @ rows.reshape(nz, -1)).reshape(len(points), ny, -1)
        strips = (py[:, None, :] @ planes).reshape(-1, nx, components)
        result[first:first+len(points)] = (px[:, None, :] @ strips)[:, 0, :]
    return result.T


def signed_ring_tensor(cp, q, tensor, pitch, *, workspace_bytes=16*2**20):
    """Evaluate signed q in rings whose rays share an Ewald depth."""
    if not len(q):
        return cp.empty((6, 0), dtype=cp.complex128)
    nz, ny, nx = tensor.shape[1:]
    z, y, x = [(cp.arange(n, dtype=cp.float64) - (n - 1)/2)*pitch for n in (nz, ny, nx)]
    rows = cp.ascontiguousarray(tensor.transpose(1, 2, 3, 0)).reshape(nz, -1)
    per_ray, per_ring = _ring_scratch((nz,ny,nx), tensor.shape[0])
    rays_per_tile = min(512, q.shape[1], max(1, (workspace_bytes-per_ring)//per_ray))
    rings_per_tile = min(len(q), max(1, (workspace_bytes-rays_per_tile*per_ray)//per_ring))
    result = cp.empty((len(q), q.shape[1], 6), dtype=cp.complex128)
    for first in range(0, len(q), rings_per_tile):
        ring_q = q[first:first+rings_per_tile]
        depths = cp.exp(-1j*ring_q[:, 0, 2, None]*z)
        planes = (depths @ rows).reshape(-1, ny*nx, 6)
        for i, (rays, plane) in enumerate(zip(ring_q, planes, strict=True)):
            for start in range(0, len(rays), rays_per_tile):
                points = rays[start:start+rays_per_tile]
                px = cp.exp(-1j*points[:, 0, None]*x)
                py = cp.exp(-1j*points[:, 1, None]*y)
                phase = (py[:, :, None]*px[:, None, :]).reshape(len(points), ny*nx)
                result[first+i, start:start+len(points)] = phase @ plane
    return result.reshape(-1, 6).T
