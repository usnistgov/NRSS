"""Full-sphere Born tensor sampling and roll quadrature."""

from dataclasses import dataclass, field, replace
import math
import weakref

import numpy as np

from ._cupy_endpoints import collect_endpoints

from .._detector_geometry import HC_EV_NM
from ._cupy_powder_gram import analytic_powers, contract_grams, gram_entry_bound, optical_factors, optical_grams
from ._cupy_reduction import sample_radial_profile
from ._cupy_energy_basis import _TENSOR_AXES


_SHELL_TILE = 4
_DIRECTION_TILE = 4096
_GRAM_BLOCK_MAX_DIRECTIONS = 4608
_GRAM_BLOCK_MAX_SHELLS = 16
_GRAM_BLOCK_SCRATCH_BUDGET = 256 * 2**20
SHELL_METHOD_KEY = "_private_powder_3d_method"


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
    method: str
    _basis_reference: object = None
    _reuse: tuple | None = None
    used: dict = field(default_factory=dict)
    gram_bytes: int = 0

    @classmethod
    def build(cls, morphology, cp, ray_plan, output, energies):
        options = morphology.backend_options
        order = options.get("powder_sphere_order", 16)
        max_radius = _supported_radius(ray_plan.fft_shape, ray_plan.voxel_nm)
        step = options.get(
            "powder_shell_step_nm_inv", np.pi / (2 * max(ray_plan.fft_shape) * ray_plan.voxel_nm),
        )
        limit = min(max_radius, 4 * np.pi * max(energies) / HC_EV_NM)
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
            nodes = np.unique(np.r_[nodes, endpoints])
            if plan is None and output.q_max is not None:
                # Detector images need the first knot at or above the output cap.
                bracket = np.searchsorted(nodes, output.q_max)
                nodes = nodes[:bracket + 1]
            radii = cp.asarray(nodes)
            direct_q = None
        state = morphology._backend_runtime_state
        key = ("powder_sphere_frame",)
        signature = (cp.cuda.runtime.getDevice(), order)
        cached = state.get(key)
        if cached is None or cached[0] != signature:
            cached = state[key] = (signature, tuple(cp.asarray(item) for item in sphere_frame(order)))
        rays = replace(ray_plan, q_max=None, components=tuple(range(6)))
        method = state.get(SHELL_METHOD_KEY, "auto")
        if method not in ("auto", "five_roll", "analytic", "reuse"):
            raise ValueError(f"Unknown internal Born shell method {method!r}.")
        return cls(rays, output, radii, direct_q, cached[1], max_radius, order, method)

    @property
    def endpoint_plan(self):
        return self

    @property
    def fft_shape(self):
        return self.rays.fft_shape

    @property
    def components(self):
        return self.rays.components

    @property
    def gram_antipodes(self):
        # _supported_radius bounds every resolved even axis N=2m to
        # |q_i| <= (m-1) * dq_i. Linear donors with nonzero weight therefore
        # exclude -m (the unpaired Nyquist bin), even on the outer shell.
        # Even order pairs whole mu rows. Nearest ties need the full sphere.
        return (self.order % 2 == 0
                and self.rays.fourier_order == "physical"
                and self.rays.interpolation in ("linear_intensity", "linear_amplitude"))

    def _blocks(self, cp, block_shape=None, *, half=False):
        n, t, b, weights = self.frame
        if half:
            count = len(n) // 2
            n, t, b, weights = n[:count], t[:count], b[:count], weights[:count]
        shell_count, direction_count = block_shape or (_SHELL_TILE, _DIRECTION_TILE)
        for start in range(0, self.radii.size, shell_count):
            shells = slice(start, min(start + shell_count, self.radii.size))
            radii = self.radii[shells]
            for origin in range(0, len(n), direction_count):
                span = slice(origin, origin + direction_count)
                points = (radii[:, None, None] * n[span]).reshape(-1, 3)
                tile = self.rays.tile_for_rays(points, points, cp.ones(points.shape[0], dtype=cp.bool_), None, cp)
                yield shells, tile, n[span], t[span], b[span], weights[span]

    def endpoints(self, energies, cp, *, support_counts=None):
        sentinel = math.prod(self.fft_shape)

        def blocks():
            for _, tile, *_ in self._blocks(cp):
                for indices, _, _ in self.rays._indexed_corners(cp, tile, np.int64(sentinel)):
                    yield indices

        corners = 1 if self.rays.interpolation == "nearest" else 8
        visits = corners * self.radii.size * self.frame[0].shape[0]
        return collect_endpoints(cp, sentinel, blocks(), maximum_visits=visits)

    def _direct_shells(self, cp, basis, index, k, powers, *, precise=False):
        result = cp.zeros((2, self.radii.size), dtype=cp.float64)
        covered = cp.ones(self.radii.size, dtype=cp.bool_)
        for shells, tile, n, t, b, weights in self._blocks(cp):
            x = cp.minimum((self.radii[shells, None] / (2*k))**2, 1)
            shape = (x.size, weights.size)
            amplitude = self.rays.interpolation == "linear_amplitude"
            fields = cp.zeros((6, tile.reason.size), dtype=cp.complex128) if amplitude else None
            values = cp.zeros((2, *shape), dtype=cp.float64)
            for tensor, weight, coords in self.rays._tensor_corners(basis, index, cp, tile, precise=precise):
                if amplitude:
                    fields += tensor * (weight * self.rays._center_phase(coords, cp))
                else:
                    components = frame_components(tensor.astype(cp.complex128).reshape(6, *shape), n, t, b, cp)
                    values += weight.reshape(shape) * powers(components, x, cp)
            if amplitude:
                components = frame_components(fields.reshape(6, *shape), n, t, b, cp)
                values = powers(components, x, cp)
            result[:, shells] += values @ weights
            covered[shells] &= (tile.reason.reshape(shape) == 0).all(axis=1)
        return self._scaled(cp, result, covered, k)

    def _scaled(self, cp, result, covered, k):
        return cp.where(covered & (self.radii <= 2*k), result * (k*k/(4*np.pi))**2, cp.nan)

    def _gram_block_shape(self, cp, rank):
        normal = (_SHELL_TILE, _DIRECTION_TILE)
        nodes = len(self.frame[0])
        if nodes < _DIRECTION_TILE or self.radii.size <= _SHELL_TILE:
            return normal
        maximum_directions = nodes // 2 if self.gram_antipodes else nodes
        directions = min(maximum_directions, _GRAM_BLOCK_MAX_DIRECTIONS)
        free, _ = cp.cuda.runtime.memGetInfo()
        budget = min(_GRAM_BLOCK_SCRATCH_BUDGET, free // 4)
        # Reserve space for both sampled and mapped tensors, frame matrices,
        # geometry and per-corner intermediates. Budget temporary storage per
        # point. CuPy and cuBLAS can allocate additional workspace.
        bytes_per_point = 768 * (rank + 1) + 256
        shells = min(_GRAM_BLOCK_MAX_SHELLS, budget // (directions * bytes_per_point))
        return (shells, directions) if shells > _SHELL_TILE else normal

    def _assemble_grams(self, cp, basis, mapping):
        normal = (_SHELL_TILE, _DIRECTION_TILE)
        block_shape = self._gram_block_shape(cp, mapping.shape[1])
        if block_shape != normal:
            try:
                return self._assemble_gram_blocks(cp, basis, mapping, block_shape)
            except cp.cuda.memory.OutOfMemoryError:
                pass
            # The failed frame has released its scratch arrays by this point.
            cp.cuda.get_current_stream().synchronize()
            cp.get_default_memory_pool().free_all_blocks()
        return self._assemble_gram_blocks(cp, basis, mapping, normal)

    def _assemble_gram_blocks(self, cp, basis, mapping, block_shape):
        rank = mapping.shape[1]
        mapping = cp.asarray(mapping.reshape(6*rank, -1), dtype=cp.complex128)
        grams = cp.zeros((4, self.radii.size, rank, rank), dtype=cp.complex128)
        covered = cp.ones(self.radii.size, dtype=cp.bool_)
        amplitude = self.rays.interpolation == "linear_amplitude"
        paired = self.gram_antipodes
        for shells, tile, n, t, b, directions in self._blocks(cp, block_shape, half=paired):
            points = tile.reason.size
            if amplitude:
                sampled = cp.zeros((6*rank, points), dtype=cp.complex128)
            n, t, b = (axis[:, None, :] for axis in (n, t, b))
            for indices, weight, coords in self.rays._endpoint_corners(basis, cp, tile):
                columns = cp.searchsorted(basis.indices, indices)
                tensor = mapping @ basis.values[:, columns].astype(cp.complex128)
                if self.rays.omit_forward:
                    cp.copyto(tensor, 0., where=weight[None, :] == 0.)
                if amplitude:
                    sampled += tensor * (weight*self.rays._center_phase(coords, cp))
                else:
                    tensor = tensor.reshape(6, rank, -1, directions.size).transpose(0, 2, 3, 1)
                    components = frame_components(tensor, n, t, b, cp)
                    gram = optical_grams(components, weight.reshape(-1, directions.size)*directions, cp)
                    grams[:, shells] += 2 * gram.real if paired else gram
            if amplitude:
                tensor = sampled.reshape(6, rank, -1, directions.size).transpose(0, 2, 3, 1)
                components = frame_components(tensor, n, t, b, cp)
                gram = optical_grams(components, directions, cp)
                grams[:, shells] += 2 * gram.real if paired else gram
            covered[shells] &= (tile.reason.reshape(-1, directions.size) == 0).all(axis=1)
        return grams, covered

    def _reuse_shells(self, cp, basis, index, k):
        if self._basis_reference is None or self._basis_reference() is not basis:
            self._basis_reference = weakref.ref(basis)
            self._reuse = None
            factors, mapping = optical_factors(cp.asnumpy(basis.coefficients))
            energies, rank = factors.shape
            if rank and (self.method == "reuse" or (rank <= 6 and energies >= 3)):
                grams, support = self._assemble_grams(cp, basis, mapping)
                self.gram_bytes = max(self.gram_bytes, grams.nbytes)
                bound = gram_entry_bound(grams, cp)
                coefficient_scale = cp.asarray(np.abs(factors.astype(np.complex128)).max(axis=1)**2)
                self._reuse = cp.asarray(factors, dtype=cp.complex128), grams, support, bound, coefficient_scale
        if self._reuse is None:
            return None, "analytic"
        factors, grams, covered, bound, coefficient_scale = self._reuse
        x = cp.minimum((self.radii / (2*k))**2, 1)
        powers, unstable = contract_grams(grams, factors[index], x, cp,
                                          precontraction_scale=bound*coefficient_scale[index])
        if bool(cp.any(unstable & covered & (self.radii <= 2*k))):
            return self._direct_shells(cp, basis, index, k, analytic_powers, precise=True), "analytic_weak_channel"
        return self._scaled(cp, powers, covered, k), "reused_grams"

    def _shells(self, cp, basis, index, k):
        if not basis.indices.size:
            return cp.full((2, self.radii.size), cp.nan, dtype=cp.float64), "no_support"
        if self.method == "five_roll":
            return self._direct_shells(cp, basis, index, k, rolled_powers), "five_roll"
        if self.method == "reuse" or (self.method == "auto" and basis.coefficients.shape[0] >= 3):
            result, method = self._reuse_shells(cp, basis, index, k)
            if result is not None:
                return result, method
        return self._direct_shells(cp, basis, index, k, analytic_powers), "analytic"

    def _render(self, cp, ps, q, supported, omega, q_abs=None):
        beam = self.output.detector.beam
        e = cp.asarray(beam.electric_field)
        transverse = cp.asarray(np.cross(beam.k_in, beam.electric_field))
        x, y = q @ e, q @ transverse
        mag = cp.linalg.norm(q, axis=-1) if q_abs is None else q_abs
        parallel, perpendicular = (
            sample_radial_profile(mag, self.radii, row, cp, omit_forward=self.rays.omit_forward)
            for row in ps
        )
        angle_fraction = x*x / cp.where(x*x + y*y > 0, x*x + y*y, 1)
        intensity = parallel * angle_fraction + perpendicular * (1 - angle_fraction)
        if self.output.detector.pixel_counts:
            intensity *= omega
        return cp.where(supported, intensity, cp.nan)

    def project(self, runtime, morphology, cp, basis, index, energy, result_index, recorder):
        k = 2 * np.pi * energy / HC_EV_NM
        ps, method = recorder.measure("D", lambda: self._shells(cp, basis, index, k))
        self.used[method] = self.used.get(method, 0) + 1
        if recorder.execution is not None:
            recorder.execution.record_tile(f"powder_3d_{method}", (energy,))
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
                "powder_3d_method_counts": self.used,
                "powder_3d_gram_bytes": self.gram_bytes,
                "powder_3d_rolls": 5 if "five_roll" in self.used else 0,
                "interpolation": self.rays.interpolation}
