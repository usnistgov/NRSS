"""Beam-axis powder from the harmonics of the coherent response planes."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .._detector_geometry import DetectorGeometry, HC_EV_NM
from ._cupy_direct_reduction import calibrated_reduction
from ._cupy_forward import pixel_origin, suppressed_origin_attrs
from ._cupy_powder_ring import fused_ring_harmonics, quadrature_directions
from ._cupy_q_window import RadialQWindow
from ._cupy_rays import FourierRayPlan
from ._cupy_reduction import plan_detector_reduction, remap_polar_chunk, sample_radial_profile


_RING_TILE_POINTS = 131072
_DETECTOR_TILE_POINTS = 65536


def _bilinear(planes, y, x, xp):
    ny, nx = planes.shape[1:]
    y0 = xp.clip(xp.floor(y).astype(xp.int64), 0, ny - 1)
    x0 = xp.clip(xp.floor(x).astype(xp.int64), 0, nx - 1)
    fy = xp.clip(y - y0, 0, 1)
    fx = xp.clip(x - x0, 0, 1)
    out = xp.zeros((planes.shape[0], *y.shape), dtype=xp.float64)
    valid = (y >= 0) & (y <= ny - 1) & (x >= 0) & (x <= nx - 1)
    for row, wy in ((y0, 1 - fy), (xp.minimum(y0 + 1, ny - 1), fy)):
        for col, wx in ((x0, 1 - fx), (xp.minimum(x0 + 1, nx - 1), fx)):
            weight = wy * wx
            values = xp.where(weight != 0, planes[:, row, col], 0)
            valid &= xp.isfinite(values).all(axis=0)
            out += weight * values
    return out, valid


def ring_harmonics(planes, radius, step_xy, center_xy, nodes, partial, xp):
    """Return H0, Hc, Hs and the sampled source coverage for each radius."""
    beta = (2 * np.pi / nodes) * xp.arange(nodes, dtype=xp.float64)
    cos, sin = xp.cos(beta), xp.sin(beta)
    cos2, sin2 = xp.cos(2 * beta), xp.sin(2 * beta)
    result = xp.empty((4, radius.size), dtype=xp.float64)
    width = max(1, _RING_TILE_POINTS // nodes)
    for start in range(0, radius.size, width):
        span = slice(start, start + width)
        r = radius[span, None]
        x = r / step_xy[0] * cos + center_xy[0]
        y = r / step_xy[1] * sin + center_xy[1]
        (xx, yy, cross), valid = _bilinear(planes, y, x, xp)
        a, b, c = (xx + yy) / 2, (xx - yy) / 2, cross / 2
        counts = valid.sum(axis=1)
        support = counts > 0 if partial else counts == nodes
        values = xp.stack((a, b * cos2 + c * sin2, b * sin2 - c * cos2))
        sums = xp.where(valid, values, 0).sum(axis=2)
        result[:3, span] = xp.where(support, sums / xp.maximum(counts, 1), xp.nan)
        result[3, span] = counts / nodes
    return result


def _evaluate_harmonics(harmonics, chi, xp):
    a, b, c = harmonics[:3]
    return a + b * xp.cos(2 * chi) + c * xp.sin(2 * chi)


def _coordinates_for_panel(detector, outgoing, q, xp):
    facing = outgoing @ xp.asarray(detector.normal)
    if detector.kind == "physical":
        center = xp.asarray(detector.center_mm)
        distance = (center @ xp.asarray(detector.normal)) / xp.where(facing > 0, facing, 1)
        offsets = outgoing * distance[..., None] - center
        support = facing > 0
        omega = math.prod(detector.step_xy) * facing / distance**2
    else:
        offsets = q
        support = facing >= 0
        omega = None
    for axis, step, center, count in zip(
        (detector.u, detector.v), detector.step_xy, detector.center_px, detector.shape[::-1],
    ):
        pixel = offsets @ xp.asarray(axis) / step + center
        support &= (pixel >= -2e-10) & (pixel <= count - 1 + 2e-10)
    return support, omega


@dataclass
class PowderOutput:
    """Detector and reduced target grids shared by the powder solvers."""

    detector: DetectorGeometry
    reduction_plan: object
    radial_window: object
    native_angles: np.ndarray | None
    q_max: float | None
    omit_forward: bool = False

    @classmethod
    def build(cls, runtime, morphology, cp, shape, energies, layout, padding_attrs, output, *, sphere=False):
        detector = output.detector
        axis_aligned = detector.beam_aligned
        radial_window = plan = angles = None
        if output.omit_forward:
            padding_attrs = suppressed_origin_attrs(padding_attrs)
        if layout != "detector":
            if axis_aligned:
                offset = detector.sector_offset(calibrated=False)
                plan = plan_detector_reduction(
                    runtime, *detector.axes(), energies, cp, layout, shape_zyx=shape,
                    phys_size_nm=output.voxel_nm, q_grid_mode=runtime._result_q_grid_mode(morphology),
                    total_chi_wedge_deg=runtime._total_chi_wedge_deg(morphology),
                    detector_corrected=True if sphere else None,
                    chi_convention=morphology.backend_options["chi_convention"],
                    omit_forward=output.omit_forward,
                    attrs={**(padding_attrs or {}), "detector_grid_convention": "reciprocal_rays_v1",
                           "sector_polarization_offset_deg": offset},
                )
            else:
                plan, angles = calibrated_reduction(
                    runtime, morphology, detector, energies, cp, layout, padding_attrs, shape,
                    omit_forward=output.omit_forward,
                )
            if output.q_max is not None:
                # Direct 3D shells use the shared q grid itself as their source.
                # Keep the native interpolation bounds on the actual plan for
                # per-energy support, but exclude them from the prefix length.
                window_grid = plan
                if sphere and plan.device_q_common is not None:
                    window_grid = replace(plan, device_q_bounds=None)
                radial_window = RadialQWindow.plan(window_grid, output.q_max, cp)
                plan = replace(plan, source_q_count=radial_window.source_q_count)
        return cls(detector, plan, radial_window, angles, output.q_max, output.omit_forward)

    def polar_rays(self, cp, k, q_values=None):
        plan = self.reduction_plan
        count = plan.q.size if plan.source_q_count is None else plan.source_q_count
        if self.native_angles is None:
            radius = cp.arange(count, dtype=cp.float64) * plan.radial_step_pixels[1] * self.detector.step_xy[0]
            theta = cp.arcsin(cp.clip(radius / k, 0, 1))
            u, v = self.detector.u, self.detector.v
        else:
            theta = cp.asarray(self.native_angles[:count])
            radius = k * cp.sin(theta)
            u, v = self.detector.beam.u, self.detector.beam.v
        if q_values is not None:
            theta = 2 * cp.arcsin(cp.clip(q_values / (2*k), 0, 1))
            radius = k * cp.sin(theta)
        chi = cp.deg2rad(cp.asarray(plan.chi) if plan.chi_samples_deg is not None else cp.arange(360))
        beam = cp.asarray(self.detector.beam.k_in)
        azimuth = cp.cos(chi[:, None]) * cp.asarray(u) + cp.sin(chi[:, None]) * cp.asarray(v)
        outgoing = cp.cos(theta)[None, :, None] * beam + cp.sin(theta)[None, :, None] * azimuth[:, None]
        q = k * (outgoing - beam)
        supported, omega = _coordinates_for_panel(self.detector, outgoing, q, cp)
        supported &= radius <= k
        if self.omit_forward:
            supported &= theta != 0.
        if q_values is not None:
            supported &= q_values <= 2*k
        relative = chi - math.radians(plan.attrs["sector_polarization_offset_deg"])
        return q, outgoing, supported, omega, radius, theta, relative

    def detector_tiles(self, energy, cp, tile_size=_DETECTOR_TILE_POINTS):
        size = math.prod(self.detector.shape)
        origin = self.detector.forward_pixel() if self.omit_forward else None
        for start in range(0, size, tile_size):
            span = slice(start, min(size, start + tile_size))
            q, ray, valid, omega = self.detector.rays(energy, cp.arange(span.start, span.stop), cp)
            if self.q_max is not None:
                valid &= cp.linalg.norm(q, axis=1) <= self.q_max
            if origin is not None:
                pixel = origin[0] * self.detector.shape[1] + origin[1]
                if span.start <= pixel < span.stop:
                    valid[pixel - span.start] = False
            yield span, (q, ray, valid, omega)

    def finish(self, runtime, cp, intensities, result_index, *, on_common_q=False):
        plan = self.reduction_plan
        if plan is None:
            return intensities.reshape(self.detector.shape)
        grid = replace(plan, device_q_bounds=None) if on_common_q else plan
        remapped = remap_polar_chunk(runtime, intensities[None], result_index, grid, cp)
        result = runtime._reduce_integrated_chunk_for_layout(remapped, reduction_plan=plan, cp=cp)
        return (self.radial_window.select(result, result_index, cp) if self.radial_window else result)[0]

    def ray_metadata(self):
        attrs = {"beam": self.detector.beam.metadata(), "detector": self.detector.metadata()}
        return suppressed_origin_attrs(attrs) if self.omit_forward else attrs


@dataclass
class BeamPowderPlan:
    endpoint_plan: FourierRayPlan
    output: PowderOutput
    nodes: int
    partial: bool
    directions: tuple
    requested_axis: str
    source_origin: tuple[int, int] | None = None

    @classmethod
    def build(cls, morphology, cp, ray_plan, output, axis):
        beam = ray_plan.detector.beam
        shape = ray_plan.fft_shape
        source = DetectorGeometry.build(beam, shape, ray_plan.voxel_nm)
        compact = (
            shape[0] == 1 and beam.k_in == (0., 0., 1.) and beam.u == (1., 0., 0.)
            and ray_plan.interpolation != "linear_amplitude"
        )
        # This generated reciprocal source has exactly the FFT pitch. For
        # normal double-precision steps and <= 2**16 columns/rows the roundoff
        # of offset * pitch / pitch + center is below the 2e-10 grid snap.
        z_only = (
            ray_plan.omit_forward and ray_plan.fourier_order == "physical"
            and ray_plan.interpolation == "linear_intensity" and min(shape) > 1
            and max(shape[1:]) <= 65536 and source.kind == "reciprocal"
            and beam.k_in == (0., 0., 1.) and source.u == (1., 0., 0.)
            and source.v == (0., 1., 0.)
            and all(np.finfo(float).tiny <= d <= np.finfo(float).max / 65536
                    for d in source.step_xy)
        )
        endpoint_plan = replace(
            ray_plan, detector=source, q_max=None,
            components=tuple(range(5 if compact else 6)), beam_plane=compact, beam_z_only=z_only,
        )
        x_ticks, y_ticks = source.center_px
        farthest_radius = math.hypot(x_ticks * source.step_xy[0], y_ticks * source.step_xy[1])
        nodes = morphology.backend_options.get(
            "powder_azimuth_samples", max(64, math.ceil(4 * math.pi * farthest_radius / min(source.step_xy))),
        )
        state = morphology._backend_runtime_state
        cache_key = ("powder_ring_directions",)
        signature = (cp.cuda.runtime.getDevice(), nodes)
        cached = state.get(cache_key)
        if cached is None or cached[0] != signature:
            cached = state[cache_key] = (signature, quadrature_directions(nodes, cp))
        origin = pixel_origin(*source.axes()) if endpoint_plan.omit_forward else None
        return cls(endpoint_plan, output, nodes, bool(morphology.RotMask), cached[1], axis, origin)

    def _harmonics(self, cp, planes, radius):
        source = self.endpoint_plan.detector
        return fused_ring_harmonics(
            cp, planes, radius, source.step_xy, source.center_px, self.directions, self.partial,
            origin=self.source_origin,
        )

    def _integrated(self, cp, planes, k):
        _, _, supported, omega, radius, theta, relative = self.output.polar_rays(cp, k)
        harmonics = self._harmonics(cp, planes, radius)
        out = _evaluate_harmonics(harmonics, relative[:, None], cp)
        if self.output.detector.pixel_counts:
            out *= omega
        return cp.where(supported & (theta <= np.pi / 2), out, cp.nan)

    def _image(self, cp, planes, energy, k):
        detector = self.output.detector
        source = self.endpoint_plan.detector
        max_y, max_x = ((max(abs(axis[0]), abs(axis[-1]))) for axis in source.axes())
        last = min(k, math.hypot(max_y, max_x))
        pitch = min(source.step_xy) / 4
        intervals = math.ceil(last / pitch)
        radii = cp.linspace(0, last, intervals + 1)
        if self.output.q_max is not None and self.output.q_max < last:
            # Here the sampled transverse radius cannot exceed the |q| cap.
            bracket = math.ceil(self.output.q_max * intervals / last)
            radii = radii[:bracket + 2]
        harmonics = self._harmonics(cp, planes, radii)
        size = math.prod(detector.shape)
        result = cp.empty(size, dtype=cp.float32)
        e = cp.asarray(detector.beam.electric_field)
        normal = cp.asarray(detector.beam.k_in)
        cross_e = cp.cross(normal, e)
        for span, (q, ray, valid, omega) in self.output.detector_tiles(energy, cp):
            x, y = q @ e, q @ cross_e
            radius = cp.hypot(x, y)
            sampled = cp.stack([
                sample_radial_profile(radius, radii, row, cp, omit_forward=self.output.omit_forward)
                for row in harmonics[:3]
            ])
            intensity = _evaluate_harmonics(sampled, cp.arctan2(y, x), cp)
            if detector.pixel_counts:
                intensity *= omega
            result[span] = cp.where(valid & (ray @ normal >= 0), intensity, cp.nan)
        return result.reshape(detector.shape)

    def project(self, runtime, morphology, cp, basis, index, energy, result_index, recorder):
        if recorder.execution is not None:
            recorder.execution.record_tile("powder_2d", (energy,))
        if self.endpoint_plan.beam_plane:
            from ._cupy_energy_basis import project_energy_fused

            planes = recorder.measure(
                "D", lambda: project_energy_fused(
                    runtime, morphology, cp, basis, index, energy, None, recorder, on_shell_plane=True,
                    omit_forward=self.endpoint_plan.omit_forward,
                ),
            )
        else:
            planes = recorder.measure("D", lambda: self.endpoint_plan.response_planes(basis, index, energy, cp))
        k = 2 * np.pi * energy / HC_EV_NM
        with recorder.range("reduction"):
            if self.output.reduction_plan is None:
                intensities = self._image(cp, planes, energy, k)
            else:
                intensities = self._integrated(cp, planes, k)
            return self.output.finish(runtime, cp, intensities, result_index)

    def metadata(self):
        return {
            "angle_policy": "uniform_beam_powder",
            **self.output.ray_metadata(),
            "interpolation": self.endpoint_plan.interpolation,
            "powder_axis": "beam",
            "powder_requested_axis": self.requested_axis,
            "powder_azimuth_samples": self.nodes,
            "powder_source_coverage": "finite_angles" if self.partial else "complete_ring",
            "powder_source_ray_support": "forward_hemisphere",
        }


def build_powder_plan(runtime, morphology, cp, shape, energies, layout, padding_attrs):
    if runtime._num_angles(morphology) != 1:
        raise ValueError(
            "Powder averaging requires a single incident field. Supply EAngleRotation "
            "as [StartAngle, IncrementAngle, EndAngle] with matching endpoints."
        )
    ray_plan = FourierRayPlan.build(morphology, runtime, shape)
    sphere = morphology.backend_options["powder"] == "3d"
    ray_plan.omit_forward = (ray_plan.fourier_order == "physical"
                             and ray_plan.interpolation == "linear_intensity")
    ray_plan.flat_powder = ray_plan.omit_forward
    output = PowderOutput.build(
        runtime, morphology, cp, shape, energies, layout, padding_attrs, ray_plan, sphere=sphere,
    )
    if sphere:
        from ._cupy_powder_shell import ShellPowderPlan

        return ShellPowderPlan.build(morphology, cp, ray_plan, output, energies)
    axis = morphology.backend_options.get("powder_axis", "beam")
    if axis == "sample_normal":
        normal = morphology.backend_options.get("powder_normal", (0., 0., 1.))
        if np.linalg.norm(np.cross(normal, output.detector.beam.k_in)) > 1e-12:
            from ._cupy_powder_poses import SampleNormalPowderPlan

            return SampleNormalPowderPlan.build(morphology, cp, ray_plan, output, normal)
    return BeamPowderPlan.build(morphology, cp, ray_plan, output, axis)
