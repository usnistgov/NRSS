"""Full-sphere Born tensor sampling and roll quadrature."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .._detector_geometry import HC_EV_NM
from ._cupy_rays import _indices
from ._cupy_energy_basis import _TENSOR_AXES


_SHELL_TILE = 4
_DIRECTION_TILE = 4096


def sphere_frame(order):
    """Return unit q directions, transverse frames and normalized solid angles."""
    mu, weights = np.polynomial.legendre.leggauss(order)
    phi = (np.pi / order) * np.arange(2 * order)
    z, angle = np.broadcast_arrays(mu[:, None], phi)
    z, angle = z.ravel(), angle.ravel()
    cos, sin = np.cos(angle), np.sin(angle)
    radial = np.sqrt(1 - z*z)
    n = np.stack((radial*cos, radial*sin, z), axis=1)
    b = np.stack((-sin, cos, np.zeros_like(sin)), axis=1)
    t = np.cross(n, b)
    return n, t, b, np.repeat(weights / (4 * order), 2 * order)


def frame_components(tensor, n, t, b, xp):
    """Project six symmetric tensor entries into the local q frame."""
    shape = (3, 3, *tensor.shape[1:])
    matrix = xp.empty(shape, dtype=tensor.dtype)
    for component, (i, j) in zip(tensor, _TENSOR_AXES):
        matrix[i, j] = matrix[j, i] = component

    def component(a, c):
        return xp.einsum("...i,ij...,...j->...", a, matrix, c)

    tt, bb = component(t, t), component(b, b)
    return component(n, n), (tt + bb) / 2, (tt - bb) / 2, component(n, t), component(n, b), component(t, b)


def rolled_powers(components, x, xp, *, rolls=5, phase=0):
    """Return the two central powers after uniform rolls at each shell node."""
    longitudinal, transverse, delta, nt, nb, tb = components
    transverse_q = xp.sqrt(1 - x)
    along_q = xp.sqrt(x)
    p, s = xp.zeros_like(transverse.real), xp.zeros_like(transverse.real)
    for beta in phase + (2 * np.pi / rolls) * np.arange(rolls):
        cos, sin, cos2, sin2 = np.cos(beta), np.sin(beta), np.cos(2*beta), np.sin(2*beta)
        tt_delta = delta*cos2 - tb*sin2
        rolled_tb = delta*sin2 + tb*cos2
        rolled_nb = nb*cos + nt*sin
        a = transverse_q * rolled_nb
        b = along_q * rolled_tb
        p += xp.abs((1-x)*longitudinal - x*(transverse+tt_delta))**2 + xp.abs(a-b)**2
        s += xp.abs(transverse-tt_delta)**2 + xp.abs(a+b)**2
    return xp.stack((p, s)) / rolls


def _supported_radius(shape, voxel):
    """The largest sphere entirely covered by all resolved signed axes."""
    return min(
        (min(n // 2, n - 1 - n // 2) * (2 * np.pi / (n * voxel)) for n in shape if n > 1),
        default=0.,
    )


@dataclass
class ShellPowderPlan:
    rays: object
    output: object
    radii: object
    direct_q: object
    frame: tuple
    max_radius: float
    order: int

    @classmethod
    def build(cls, morphology, cp, ray_plan, output, energies):
        options = morphology.backend_options
        order = options.get("powder_sphere_order", 16)
        max_radius = _supported_radius(ray_plan.fft_shape, ray_plan.voxel_nm)
        step = options.get(
            "powder_shell_step_nm_inv", np.pi / (2 * max(ray_plan.fft_shape) * ray_plan.voxel_nm),
        )
        limit = min(max_radius, 4 * np.pi * max(energies) / HC_EV_NM)
        if output.q_max is not None:
            limit = min(limit, output.q_max)
        plan = output.reduction_plan
        if plan is not None and (plan.q_abs is None or plan.device_q_common is not None):
            q = plan.q[:plan.source_q_count]
            target = q[np.isfinite(q) & (q <= limit)]
            radii = cp.asarray(np.unique(np.r_[0., target]))
            direct_q = cp.asarray(q)
            output.reduction_plan = replace(
                plan, attrs={**plan.attrs, "powder_q_sampling": "direct_physical_shells"},
            )
        else:
            nodes = np.linspace(0, limit, math.ceil(limit / step) + 1, dtype=np.float64)
            endpoints = [4*np.pi*energy/HC_EV_NM for energy in energies if 4*np.pi*energy/HC_EV_NM < limit]
            radii = cp.asarray(np.unique(np.r_[nodes, endpoints]))
            direct_q = None
        state = morphology._backend_runtime_state
        key = ("powder_sphere_frame",)
        signature = (cp.cuda.runtime.getDevice(), order)
        cached = state.get(key)
        if cached is None or cached[0] != signature:
            cached = state[key] = (signature, tuple(cp.asarray(item) for item in sphere_frame(order)))
        rays = replace(ray_plan, q_max=None, components=tuple(range(6)))
        return cls(rays, output, radii, direct_q, cached[1], max_radius, order)

    @property
    def endpoint_plan(self):
        return self

    @property
    def fft_shape(self):
        return self.rays.fft_shape

    @property
    def components(self):
        return self.rays.components

    def _blocks(self, cp):
        n, t, b, weights = self.frame
        for start in range(0, self.radii.size, _SHELL_TILE):
            shells = slice(start, min(start + _SHELL_TILE, self.radii.size))
            radii = self.radii[shells]
            for origin in range(0, len(n), _DIRECTION_TILE):
                span = slice(origin, origin + _DIRECTION_TILE)
                points = (radii[:, None, None] * n[span]).reshape(-1, 3)
                tile = self.rays.tile_for_rays(points, points, cp.ones(points.shape[0], dtype=cp.bool_), None, cp)
                yield shells, tile, n[span], t[span], b[span], weights[span]

    def endpoints(self, energies, cp, *, support_counts=None):
        sentinel = math.prod(self.fft_shape)
        selected = cp.zeros(sentinel + 1, dtype=cp.bool_)
        for _, tile, *_ in self._blocks(cp):
            valid = tile.reason == 0
            for coords, weight in tile.corners(self.fft_shape, cp, self.rays.interpolation):
                endpoint = _indices(coords, self.fft_shape)
                selected[cp.where(valid & (weight != 0), endpoint, sentinel)] = True
        return cp.flatnonzero(selected[:-1])

    def _direct_shells(self, cp, basis, index, k):
        result = cp.zeros((2, self.radii.size), dtype=cp.float64)
        covered = cp.ones(self.radii.size, dtype=cp.bool_)
        for shells, tile, n, t, b, weights in self._blocks(cp):
            x = cp.minimum((self.radii[shells, None] / (2*k))**2, 1)
            shape = (x.size, weights.size)
            amplitude = self.rays.interpolation == "linear_amplitude"
            fields = cp.zeros((6, tile.reason.size), dtype=cp.complex128) if amplitude else None
            values = cp.zeros((2, *shape), dtype=cp.float64)
            for tensor, weight, coords in self.rays._tensor_corners(basis, index, cp, tile):
                if amplitude:
                    fields += tensor * (weight * self.rays._center_phase(coords, cp))
                else:
                    components = frame_components(tensor.astype(cp.complex128).reshape(6, *shape), n, t, b, cp)
                    values += weight.reshape(shape) * rolled_powers(components, x, cp)
            if amplitude:
                components = frame_components(fields.reshape(6, *shape), n, t, b, cp)
                values = rolled_powers(components, x, cp)
            result[:, shells] += values @ weights
            covered[shells] &= (tile.reason.reshape(shape) == 0).all(axis=1)
        return cp.where(covered & (self.radii <= 2*k), result * (k*k/(4*np.pi))**2, cp.nan)

    def _render(self, cp, ps, q, supported, omega, q_abs=None):
        beam = self.output.detector.beam
        e = cp.asarray(beam.electric_field)
        transverse = cp.asarray(np.cross(beam.k_in, beam.electric_field))
        x, y = q @ e, q @ transverse
        mag = cp.linalg.norm(q, axis=-1) if q_abs is None else q_abs
        parallel, perpendicular = (cp.interp(mag, self.radii, row, right=cp.nan) for row in ps)
        angle_fraction = x*x / cp.where(x*x + y*y > 0, x*x + y*y, 1)
        intensity = parallel * angle_fraction + perpendicular * (1 - angle_fraction)
        if self.output.detector.pixel_counts:
            intensity *= omega
        return cp.where(supported, intensity, cp.nan)

    def project(self, runtime, morphology, cp, basis, index, energy, result_index, recorder):
        k = 2 * np.pi * energy / HC_EV_NM
        if recorder.execution is not None:
            recorder.execution.record_tile("powder_3d_five_rolls", (energy,))
        ps = recorder.measure("D", lambda: self._direct_shells(cp, basis, index, k))
        with recorder.range("reduction"):
            if self.output.reduction_plan is None:
                field = cp.empty(math.prod(self.output.detector.shape), dtype=cp.float32)
                for span, (q, _, valid, omega) in self.output.detector_tiles(energy, cp):
                    field[span] = self._render(cp, ps, q, valid, omega)
            else:
                q, _, valid, omega, *_ = self.output.polar_rays(cp, k, self.direct_q)
                if self.direct_q is not None:
                    # Keep the native per-energy range even when evaluating on
                    # a common physical q shell directly.
                    bounds = self.output.reduction_plan.device_q_bounds
                    if bounds is not None:
                        valid &= bounds[result_index, :self.direct_q.size, 0] >= 0
                field = self._render(cp, ps, q, valid, omega, self.direct_q)
            return self.output.finish(runtime, cp, field, result_index, on_common_q=self.direct_q is not None)

    def metadata(self):
        return {**self.output.ray_metadata(),
                "angle_policy": "uniform_proper_rotation_born",
                "powder_axis": "full_sphere",
                "powder_shells": self.radii.size,
                "powder_full_sphere_q_limit_nm_inv": self.max_radius,
                "powder_3d_sphere_order": self.order,
                "powder_3d_directions": self.frame[0].shape[0],
                "powder_3d_rolls": 5,
                "interpolation": self.rays.interpolation}
