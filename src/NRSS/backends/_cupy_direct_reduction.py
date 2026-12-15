"""Sample polar stencils from bounded detector tiles."""

from dataclasses import dataclass
import math

import numpy as np

from .._detector_geometry import HC_EV_NM
from ._cupy_compact_rotation import rotate_and_accumulate
from ._cupy_energy_basis import project_energy_fused
from ._cupy_q_window import PixelRectangle, ProjectionDemand
from ._cupy_reduction import plan_detector_reduction, remap_polar_chunk


_TILE_SIDE = 256
_SOURCE_PIXEL_LIMIT = 4 * _TILE_SIDE**2
_KERNELS = {}


def _stencil_kernels(cp):
    if not _KERNELS:
        _KERNELS["addresses"] = cp.ElementwiseKernel(
            "raw float64 y, raw float64 x, int64 stride, int32 ny, int32 nx, "
            "int32 oy, int32 ox, int32 nrows, int32 ncols, int32 height, int32 width, int32 tiles_x",
            "int32 tile, int32 address",
            """
            const int corner = i / stride;
            const int row = (int)floor(y[i % stride]) + corner / 2;
            const int col = (int)floor(x[i % stride]) + corner % 2;
            const int yy = min(max(row - oy, 0), nrows - 1);
            const int xx = min(max(col - ox, 0), ncols - 1);
            const int tile_x = xx / width;
            tile = yy / height * tiles_x + tile_x;
            const int tile_width = min(width, ncols - tile_x * width);
            const int pixel = (yy % height) * tile_width + xx % width;
            address = row >= 0 && row < ny && col >= 0 && col < nx ? pixel : ~pixel;
            """,
            "nrss_polar_tile_addresses",
        )
        _KERNELS["scatter"] = cp.ElementwiseKernel(
            "raw float32 panel, int32 address, int32 slot",
            "raw float32 corners",
            """
            corners[slot] = address >= 0 ? panel[address] : panel[~address] * 0.0f;
            """,
            "nrss_scatter_polar_corner",
        )
        _KERNELS["interpolate"] = cp.ElementwiseKernel(
            "raw float32 corners, float64 fy, float64 fx, int64 stride, bool supported, "
            "bool skip_zero, float64 missing",
            "float64 intensity",
            """
            if (!supported) {
                intensity = missing;
            } else {
                const double a = skip_zero && (fy == 1.0 || fx == 1.0) ? 0.0 :
                    (double)corners[i] * (1.0 - fy) * (1.0 - fx);
                const double b = skip_zero && (fy == 1.0 || fx == 0.0) ? 0.0 :
                    (double)corners[i + stride] * (1.0 - fy) * fx;
                const double c = skip_zero && (fy == 0.0 || fx == 1.0) ? 0.0 :
                    (double)corners[i + 2 * stride] * fy * (1.0 - fx);
                const double d = skip_zero && (fy == 0.0 || fx == 0.0) ? 0.0 :
                    (double)corners[i + 3 * stride] * fy * fx;
                intensity = a + b + c + d;
            }
            """,
            "nrss_interpolate_polar_corners",
            options=("--fmad=false",),
        )
        _KERNELS["affine"] = cp.ElementwiseKernel(
            "int32 y, int32 x, float32 myy, float32 myx, float32 oy, "
            "float32 mxy, float32 mxx, float32 ox, int32 sy, int32 sx",
            "float32 row, float32 col",
            """
            row = (fmaf(myx, (float)x, myy * y) + oy) - sy;
            col = (fmaf(mxx, (float)x, mxy * y) + ox) - sx;
            """,
            "nrss_detector_tile_affine",
        )
    return _KERNELS


def regular_coordinates(plan, cp):
    count = plan.q.size if plan.source_q_count is None else plan.source_q_count
    chi = cp.arange(plan.chi.size, dtype=cp.float64) if plan.chi_samples_deg is None else cp.asarray(plan.chi)
    theta = cp.deg2rad(chi)
    radial = cp.arange(count, dtype=cp.float64)
    y = (radial * plan.radial_step_pixels[0])[None, :] * cp.sin(theta)[:, None] + plan.center[0]
    x = (radial * plan.radial_step_pixels[1])[None, :] * cp.cos(theta)[:, None] + plan.center[1]
    return y, x


@dataclass
class PolarStencils:
    row_weight: object
    col_weight: object
    supported: object
    addresses: object
    slots: object
    rectangles: tuple

    @classmethod
    def build(cls, shape, coords, cp, *, output=None, supported=True):
        y, x = coords
        if not y.size:
            return cls(y, x, supported, None, None, ())
        ny, nx = shape
        origin_y, origin_x = (0, 0) if output is None else output.origin
        nrows, ncols = shape if output is None else output.shape
        divisions = math.ceil(max(nrows, ncols) / _TILE_SIDE)
        height, width = math.ceil(nrows / divisions), math.ceil(ncols / divisions)
        nx_tiles = math.ceil(ncols / width)
        ny_tiles = math.ceil(nrows / height)

        keys, addresses = _stencil_kernels(cp)["addresses"](
            y, x, np.int64(y.size),
            *map(np.int32, (ny, nx, origin_y, origin_x, nrows, ncols, height, width, nx_tiles)),
            size=4 * y.size,
        )
        slots = cp.argsort(keys)
        bounds = cp.asnumpy(cp.searchsorted(keys[slots], cp.arange(nx_tiles * ny_tiles + 1, dtype=cp.int32)))
        addresses = addresses[slots]
        slots = slots.astype(cp.int32)
        rectangles = []
        for tile in np.flatnonzero(np.diff(bounds)):
            iy, ix = divmod(int(tile), nx_tiles)
            rectangle = PixelRectangle(
                (min(nrows - iy * height, height), min(ncols - ix * width, width)),
                (origin_y + iy * height, origin_x + ix * width),
            )
            rectangles.append((rectangle, slice(bounds[tile], bounds[tile + 1])))
        return cls(y - cp.floor(y), x - cp.floor(x), supported, addresses, slots, tuple(rectangles))

    def sample(self, cp, project, *, skip_zero=False):
        size = self.row_weight.size
        if not size:
            return cp.empty(self.row_weight.shape, dtype=cp.float64)
        kernels = _stencil_kernels(cp)
        corners = cp.empty(4 * size, dtype=cp.float32)
        for rectangle, span in self.rectangles:
            panel = project(rectangle)
            kernels["scatter"](
                panel, self.addresses[span], self.slots[span], corners,
            )
        return kernels["interpolate"](
            corners, self.row_weight, self.col_weight, np.int64(size), self.supported,
            np.bool_(skip_zero), np.float64(np.nan),
        )

    def allocation_trace(self, logical_shape, sources):
        return {
            "logical_detector_pixels": math.prod(logical_shape),
            "detector_tiles": len(self.rectangles),
            "largest_output_tile_pixels": max((rectangle.size for rectangle, _ in self.rectangles), default=0),
            "largest_source_tile_pixels": max((rectangle.size for rectangle in sources), default=0),
            "stencil_bytes": sum(
                getattr(array, "nbytes", 0)
                for array in (self.row_weight, self.col_weight, self.supported, self.addresses, self.slots)
            ),
            "corner_workspace_bytes": 4 * self.row_weight.size * np.dtype(np.float32).itemsize,
            "raw_polar_bytes": self.row_weight.nbytes,
        }


def calibrated_reduction(runtime, morphology, detector, energies, cp, layout, padding_attrs, shape_zyx):
    """Choose native scattering-angle bins spanning the calibrated panel."""
    count = math.ceil(math.hypot(*detector.shape) / 2) + 1
    beam = np.asarray(detector.beam.k_in)
    lower, upper = 0., math.pi
    if detector.kind == "physical":
        y, x = detector.axes()
        center = np.asarray(detector.center_mm)
        u, v = np.asarray(detector.u), np.asarray(detector.v)
        corners = np.array([center + a * u + b * v for a in (x[0], x[-1]) for b in (y[0], y[-1])])
        middle = corners.mean(axis=0)
        middle /= np.linalg.norm(middle)
        directions = corners / np.linalg.norm(corners, axis=1, keepdims=True)
        half_cone = np.arccos(np.clip(directions @ middle, -1, 1)).max()
        if half_cone < math.pi / 2:
            offset = math.acos(np.clip(beam @ middle, -1, 1))
            lower, upper = max(0., offset - half_cone), min(math.pi, offset + half_cone)
    angles = np.linspace(lower, upper, count, dtype=np.float64)
    e = detector.beam.electric_field
    offset = math.degrees(math.atan2(np.dot(e, detector.beam.v), np.dot(e, detector.beam.u)))
    attrs = {
        **(padding_attrs or {}),
        "detector_grid_convention": "calibrated_rays_v1",
        "radial_grid_convention": "scattering_angle_sampled_v1",
        "chi_reference": "beam_u_toward_v",
        "scattering_angle_range_deg": tuple(np.rad2deg((lower, upper))),
        "scattering_angle_bin_count": count,
        "sector_polarization_offset_deg": offset,
        "angular_weighting": "equal_chi_samples",
        "intensity_measure": detector.metadata()["intensity_measure"],
    }
    plan = plan_detector_reduction(
        runtime, *detector.axes(), energies, cp, layout, detector_corrected=True,
        shape_zyx=shape_zyx, phys_size_nm=float(morphology.PhysSize),
        q_grid_mode=runtime._result_q_grid_mode(morphology),
        total_chi_wedge_deg=runtime._total_chi_wedge_deg(morphology),
        chi_convention=morphology.backend_options["chi_convention"], attrs=attrs, native_angles=angles,
    )
    return plan, angles


def ray_stencils(plan, detector, cp, angles=None, energy=None):
    if angles is None:
        return PolarStencils.build(detector.shape, regular_coordinates(plan, cp), cp)
    count = plan.q.size if plan.source_q_count is None else plan.source_q_count
    theta = cp.asarray(angles[:count])[None, :, None]
    chi = cp.arange(plan.chi.size, dtype=cp.float64) if plan.chi_samples_deg is None else cp.asarray(plan.chi)
    chi = cp.deg2rad(chi)[:, None, None]
    beam = cp.asarray(detector.beam.k_in)
    azimuth = cp.cos(chi) * cp.asarray(detector.beam.u) + cp.sin(chi) * cp.asarray(detector.beam.v)
    outgoing = cp.cos(theta) * beam + cp.sin(theta) * azimuth
    facing = outgoing @ cp.asarray(detector.normal)
    if detector.kind == "physical":
        center = cp.asarray(detector.center_mm)
        distance = (center @ cp.asarray(detector.normal)) / cp.where(facing > 0, facing, 1)
        offsets = distance[..., None] * outgoing - center
    else:
        offsets = (2 * math.pi * energy / HC_EV_NM) * (outgoing - beam)
    coords = []
    supported = facing > 0 if detector.kind == "physical" else facing >= 0
    for axis, step, center, length in zip(
        (detector.u, detector.v), detector.step_xy, detector.center_px, detector.shape[::-1],
    ):
        pixel = offsets @ cp.asarray(axis) / step + center
        rounded = cp.rint(pixel)
        pixel = cp.where(cp.abs(pixel - rounded) < 2e-10, rounded, pixel)
        supported &= (pixel >= 0) & (pixel <= length - 1)
        coords.append(cp.clip(pixel, 0, length - 1))
    return PolarStencils.build(detector.shape, coords[::-1], cp, supported=supported)


def _rotation_groups(shape, output, angles, affines, *, single_precision=False):
    demand = ProjectionDemand.for_output(shape, output, angles, affines)
    if single_precision and not angles[0].is_identity_rotation:
        # The single-angle ndimage contract evaluates coordinates in float32.
        padding = math.ceil(8 * np.finfo(np.float32).eps * max(shape))
        lo = tuple(max(0, start - padding) for start in demand.source.origin)
        hi = tuple(min(limit, end + padding) for limit, end in zip(shape, (s.stop for s in demand.source.slices)))
        demand = ProjectionDemand(shape, PixelRectangle(tuple(b - a for a, b in zip(lo, hi)), lo), output)
    if demand.source.size <= _SOURCE_PIXEL_LIMIT or len(angles) == 1:
        yield demand, len(angles)
    else:
        middle = len(angles) // 2
        yield from _rotation_groups(shape, output, angles[:middle], affines[:middle])
        yield from _rotation_groups(shape, output, angles[middle:], affines[middle:])


def _single_angle_panel(cp, ndimage, morphology, channels, angle, affine, demand):
    x, y, xy = channels
    if angle.family == "x":
        panel = x
    elif angle.family == "y":
        panel = y
    else:
        panel = x * (angle.mx * angle.mx) + y * (angle.my * angle.my) + xy * (angle.mx * angle.my)
    if not angle.is_identity_rotation:
        output = demand.output
        iy = cp.arange(output.origin[0], output.origin[0] + output.shape[0], dtype=cp.int32)
        ix = cp.arange(output.origin[1], output.origin[1] + output.shape[1], dtype=cp.int32)
        matrix, offset = affine
        coords = _stencil_kernels(cp)["affine"](
            iy[:, None], ix[None, :], *map(np.float32, (*matrix[0], offset[0], *matrix[1], offset[1])),
            *map(np.int32, demand.source.origin),
        )
        panel = ndimage.map_coordinates(panel, cp.stack(coords), order=1, mode="constant", cval=np.nan, prefilter=False)
    if morphology.RotMask:
        panel = cp.where(cp.isfinite(panel), panel, np.float32(0))
    return panel


def compact_stencils(runtime, morphology, plan, cp, shape, demand):
    output = None if demand is None else demand.output
    key = (runtime._rotation_key(morphology, cp, shape), plan.center, plan.radial_step_pixels,
           plan.q.size, plan.source_q_count, plan.attrs["chi_convention"], output)
    state = morphology._backend_runtime_state
    cached = state.get("direct_polar_stencils")
    if cached is not None and cached[0] == key:
        return cached[1]
    stencils = PolarStencils.build(shape, regular_coordinates(plan, cp), cp, output=output)
    angles = runtime._angle_family_plan(morphology)
    affines = runtime._rotation_affines(morphology, cp, shape)
    groups = {
        rectangle: tuple(_rotation_groups(
            shape, rectangle, angles.angles, affines, single_precision=len(angles.angles) == 1,
        ))
        for rectangle, _ in stencils.rectangles
    }
    setup = stencils, angles, affines, groups
    state["direct_polar_stencils"] = key, setup
    return setup


def project_compact(runtime, morphology, cp, ndimage, basis, energy_index, energy, recorder, setup):
    stencils, angles, affines, groups = setup
    if recorder.execution is not None:
        trace = stencils.allocation_trace(
            runtime._shape_tuple(morphology, basis.shape_override)[1:],
            (demand.source for demands in groups.values() for demand, _ in demands),
        )
        recorder.execution.direct_reduction.append({"energy_ev": energy, "projection": "compact", **trace})

    def project_channels(source):
        with recorder.range("D"):
            return project_energy_fused(
                runtime, morphology, cp, basis, energy_index, energy, angles, recorder, pixel_region=source,
            )

    def project(rectangle):
        demands = groups[rectangle]
        if len(angles.angles) == 1:
            demand, _ = demands[0]
            channels = project_channels(demand.source)
            with recorder.range("E"):
                return _single_angle_panel(cp, ndimage, morphology, channels, angles.angles[0], affines[0], demand)
        panel = cp.empty(rectangle.shape, dtype=cp.float32)
        counts = cp.empty(rectangle.shape, dtype=cp.int32) if len(demands) > 1 and morphology.RotMask else None
        start = 0
        for demand, count in demands:
            channels = project_channels(demand.source)
            with recorder.range("E"):
                rotate_and_accumulate(
                    runtime, morphology, cp, *channels, angles, demand,
                    output=panel, angle_range=(start, start + count), counts=counts,
                )
            start += count
        return panel

    return stencils.sample(cp, project)


def finalize(runtime, cp, polar, reduction, radial_window, energy_index):
    integrated = remap_polar_chunk(runtime, polar[None], energy_index, reduction, cp)
    result = runtime._reduce_integrated_chunk_for_layout(integrated, reduction_plan=reduction, cp=cp)
    return (radial_window.select(result, energy_index, cp) if radial_window is not None else result)[0]
