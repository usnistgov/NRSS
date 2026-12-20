"""Evaluate explicit, proper rotations about a fixed sample normal."""

from dataclasses import dataclass, replace
import math

import numpy as np

from ._cupy_endpoints import collect_endpoints

from .._detector_geometry import HC_EV_NM
from ..observations import axis_rotations
from ._cupy_rays import _TILE_PIXELS


_OUTPUT_POINTS = 512


def pose_rotations(normal, count):
    return axis_rotations(normal, (2 * np.pi / count) * np.arange(count))


def posed_ray_tiles(rays, rotations, cp, target, *, fields=False):
    """Rotate the same laboratory rays into bounded groups of specimen frames."""
    q, out, live, omega = target
    electric = cp.asarray(rays.detector.beam.electric_field)
    width = max(1, _TILE_PIXELS // live.size)
    for start in range(0, len(rotations), width):
        block = rotations[start:start + width]
        points = (q @ block).reshape(-1, 3)
        exits = (out @ block).reshape(-1, 3)
        valid = cp.tile(live, len(block))
        weights = None if omega is None else cp.tile(omega, len(block))
        tile = rays.tile_for_rays(points, exits, valid, weights, cp)
        body_e = None
        if fields:
            body_e = cp.broadcast_to(
                (electric @ block)[:, None, :], (len(block), live.size, 3),
            ).reshape(-1, 3).T.astype(cp.float32)
        yield slice(start, start + len(block)), tile, body_e


@dataclass
class SampleNormalPowderPlan:
    rays: object
    output: object
    normal: tuple
    rotations: object
    partial: bool

    @classmethod
    def build(cls, morphology, cp, ray_plan, output, normal):
        count = morphology.backend_options.get("powder_azimuth_samples", 360)
        rays = replace(ray_plan, q_max=None, components=tuple(range(6)))
        return cls(rays, output, normal, cp.asarray(pose_rotations(normal, count)), bool(morphology.RotMask))

    @property
    def endpoint_plan(self):
        return self

    @property
    def fft_shape(self):
        return self.rays.fft_shape

    @property
    def components(self):
        return self.rays.components

    def _targets(self, energy, cp):
        if self.output.reduction_plan is None:
            yield from self.output.detector_tiles(energy, cp, _OUTPUT_POINTS)
            return
        q, out, live, omega, *_ = self.output.polar_rays(cp, 2 * np.pi * energy / HC_EV_NM)
        q, out, live = q.reshape(-1, 3), out.reshape(-1, 3), live.ravel()
        if omega is not None:
            omega = omega.ravel()
        for start in range(0, live.size, _OUTPUT_POINTS):
            span = slice(start, min(start + _OUTPUT_POINTS, live.size))
            yield span, (q[span], out[span], live[span], None if omega is None else omega[span])

    def _tiles(self, cp, target, *, fields=False):
        for _, tile, electric in posed_ray_tiles(self.rays, self.rotations, cp, target, fields=fields):
            yield tile, electric

    def endpoints(self, energies, cp, *, support_counts=None):
        sentinel = math.prod(self.fft_shape)

        def blocks():
            for energy in dict.fromkeys(energies):
                for _, target in self._targets(energy, cp):
                    for tile, _ in self._tiles(cp, target):
                        for indices, _, _ in self.rays._indexed_corners(cp, tile, np.int64(sentinel)):
                            yield indices

        corners = 1 if self.rays.interpolation == "nearest" else 8
        plan = self.output.reduction_plan
        positions = math.prod(self.output.detector.shape) if plan is None else plan.chi.size * (
            plan.q.size if plan.source_q_count is None else plan.source_q_count
        )
        visits = corners * len(set(energies)) * len(self.rotations) * positions
        return collect_endpoints(cp, sentinel, blocks(), maximum_visits=visits)

    def project(self, runtime, morphology, cp, basis, index, energy, result_index, recorder):
        if recorder.execution is not None:
            recorder.execution.record_tile("powder_sample_normal", (energy,))
        plan = self.output.reduction_plan
        if plan is None:
            shape = self.output.detector.shape
        else:
            count = plan.q.size if plan.source_q_count is None else plan.source_q_count
            shape = (plan.chi.size, count)
        result = cp.empty(math.prod(shape), dtype=cp.float32 if plan is None else cp.float64)
        with recorder.range("D"):
            for span, target in self._targets(energy, cp):
                live = target[2]
                total = cp.zeros(live.size, dtype=cp.float64)
                counts = cp.zeros(live.size, dtype=cp.int64)
                for tile, electric in self._tiles(cp, target, fields=True):
                    values = self.rays._project_tile(basis, index, energy, cp, tile, electric).reshape(-1, live.size)
                    good = cp.isfinite(values)
                    total += cp.where(good, values, 0).sum(axis=0, dtype=cp.float64)
                    counts += good.sum(axis=0)
                covered = counts > 0 if self.partial else counts == len(self.rotations)
                result[span] = cp.where(covered, total / cp.maximum(counts, 1), cp.nan)
        with recorder.range("reduction"):
            return self.output.finish(runtime, cp, result.reshape(shape), result_index)

    def metadata(self):
        return {**self.output.ray_metadata(),
                "angle_policy": "uniform_sample_normal_powder",
                "powder_axis": "sample_normal",
                "powder_normal_lab": self.normal,
                "powder_azimuth_samples": len(self.rotations),
                "powder_source_coverage": "finite_angles" if self.partial else "complete_ring",
                "interpolation": self.rays.interpolation}
