"""Sample polar stencils from bounded detector tiles."""

from dataclasses import dataclass
import math

import numpy as np

from .._detector_geometry import HC_EV_NM, snap_pixel_coordinates
from ._cupy_q_window import PixelRectangle
from ._cupy_reduction import plan_detector_reduction, remap_polar_chunk


_TILE_SIDE = 256
_KERNELS = {}


def _stencil_kernels(cp):
    if not _KERNELS:
        _KERNELS["addresses"] = cp.ElementwiseKernel(
            "raw float64 y, raw float64 x, int64 stride, int32 ny, int32 nx, "
            "int32 height, int32 width, int32 tiles_x",
            "int32 tile, int32 address",
            """
            const int corner = i / stride;
            const int row = (int)floor(y[i % stride]) + corner / 2;
            const int col = (int)floor(x[i % stride]) + corner % 2;
            const int yy = min(max(row, 0), ny - 1);
            const int xx = min(max(col, 0), nx - 1);
            const int tile_x = xx / width;
            tile = yy / height * tiles_x + tile_x;
            const int tile_width = min(width, nx - tile_x * width);
            const int pixel = (yy % height) * tile_width + xx % width;
            address = row >= 0 && row < ny && col >= 0 && col < nx ? pixel : ~pixel;
            """,
            "nrss_polar_tile_addresses",
        )
        _KERNELS["scatter"] = cp.ElementwiseKernel(
            "raw float32 panel, int32 address, int32 slot, bool legacy_boundary, float32 missing",
            "raw float32 corners",
            """
            corners[slot] = address >= 0 ? panel[address] : (legacy_boundary ? panel[~address] * 0.0f : missing);
            """,
            "nrss_scatter_polar_corner",
        )
        _KERNELS["interpolate"] = cp.ElementwiseKernel(
            "raw float32 corners, float64 fy, float64 fx, int64 stride, bool supported, "
            "bool skip_zero, int8 omitted_corner, float64 missing",
            "float64 intensity",
            """
            if (!supported) {
                intensity = missing;
            } else if (omitted_corner >= 0) {
                const double weights[] = {(1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx};
                double numerator = 0.0, kept = 0.0;
                for (int corner = 0; corner < 4; ++corner) {
                    const double value = weights[corner];
                    if (corner == omitted_corner || value == 0.0) continue;
                    kept += value;
                    numerator += value * corners[i + corner * stride];
                }
                intensity = kept > 0.0 ? numerator / kept : missing;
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
    omitted_corner: object = np.int8(-1)

    @classmethod
    def build(cls, shape, coords, cp, *, supported=True, origin=None):
        y, x = coords
        if not y.size:
            return cls(y, x, supported, None, None, ())
        ny, nx = shape
        divisions = math.ceil(max(ny, nx) / _TILE_SIDE)
        height, width = math.ceil(ny / divisions), math.ceil(nx / divisions)
        nx_tiles = math.ceil(nx / width)
        ny_tiles = math.ceil(ny / height)

        keys, addresses = _stencil_kernels(cp)["addresses"](
            y, x, np.int64(y.size),
            *map(np.int32, (ny, nx, height, width, nx_tiles)),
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
                (min(ny - iy * height, height), min(nx - ix * width, width)),
                (iy * height, ix * width),
            )
            rectangles.append((rectangle, slice(bounds[tile], bounds[tile + 1])))
        row, col = cp.floor(y), cp.floor(x)
        omitted = np.int8(-1)
        if origin is not None:
            ry, rx = origin[0] - row, origin[1] - col
            present = (ry >= 0) & (ry <= 1) & (rx >= 0) & (rx <= 1)
            omitted = cp.where(present, 2 * ry + rx, -1).astype(cp.int8)
        return cls(y - row, x - col, supported, addresses, slots, tuple(rectangles), omitted)

    def sample(self, cp, project, *, skip_zero=False, legacy_boundary=False):
        size = self.row_weight.size
        if not size:
            return cp.empty(self.row_weight.shape, dtype=cp.float64)
        kernels = _stencil_kernels(cp)
        corners = cp.empty(4 * size, dtype=cp.float32)
        for rectangle, span in self.rectangles:
            panel = project(rectangle)
            kernels["scatter"](
                panel, self.addresses[span], self.slots[span], np.bool_(legacy_boundary), np.float32(np.nan), corners,
            )
        return kernels["interpolate"](
            corners, self.row_weight, self.col_weight, np.int64(size), self.supported,
            np.bool_(skip_zero), self.omitted_corner, np.float64(np.nan),
        )

    def allocation_trace(self, logical_shape):
        largest = max((rectangle.size for rectangle, _ in self.rectangles), default=0)
        return {
            "logical_detector_pixels": math.prod(logical_shape),
            "detector_tiles": len(self.rectangles),
            "largest_output_tile_pixels": largest,
            "largest_source_tile_pixels": largest,
            "stencil_bytes": sum(
                getattr(array, "nbytes", 0)
                for array in (self.row_weight, self.col_weight, self.supported,
                              self.addresses, self.slots, self.omitted_corner)
            ),
            "corner_workspace_bytes": 4 * self.row_weight.size * np.dtype(np.float32).itemsize,
            "raw_polar_bytes": self.row_weight.nbytes,
        }


def calibrated_grid(detector):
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
    attrs = {
        "detector_grid_convention": "calibrated_rays_v1",
        "radial_grid_convention": "scattering_angle_sampled_v1",
        "chi_reference": "beam_u_toward_v",
        "scattering_angle_range_deg": tuple(np.rad2deg((lower, upper))),
        "scattering_angle_bin_count": count,
        "sector_polarization_offset_deg": detector.sector_offset(calibrated=True),
        "angular_weighting": "equal_chi_samples",
        "intensity_measure": detector.metadata()["intensity_measure"],
    }
    return angles, attrs


def calibrated_reduction(
    runtime, morphology, detector, energies, cp, layout, padding_attrs, shape_zyx, *, omit_forward=False,
):
    angles, attrs = calibrated_grid(detector)
    plan = plan_detector_reduction(
        runtime, *detector.axes(), energies, cp, layout, detector_corrected=True,
        shape_zyx=shape_zyx, phys_size_nm=float(morphology.PhysSize),
        q_grid_mode=runtime._result_q_grid_mode(morphology),
        total_chi_wedge_deg=runtime._total_chi_wedge_deg(morphology),
        chi_convention=morphology.backend_options["chi_convention"],
        attrs={**(padding_attrs or {}), **attrs}, native_angles=angles,
        omit_forward=omit_forward,
    )
    return plan, angles


def ray_stencils(plan, detector, cp, angles=None, energy=None):
    origin = detector.forward_pixel() if plan.omit_forward else None
    if angles is None:
        coordinates = regular_coordinates(plan, cp)
        if plan.attrs.get("fourier_order") != "legacy_igor":
            coordinates = tuple(snap_pixel_coordinates(axis, cp) for axis in coordinates)
        supported = cp.arange(coordinates[0].shape[1])[None, :] != 0 if plan.omit_forward else True
        return PolarStencils.build(detector.shape, coordinates, cp, supported=supported, origin=origin)
    coordinates, supported = calibrated_coordinates(plan, detector, cp, angles, energy)
    return PolarStencils.build(detector.shape, coordinates, cp, supported=supported, origin=origin)


def calibrated_coordinates(plan, detector, cp, angles, energy):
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
        pixel = snap_pixel_coordinates(pixel, cp)
        supported &= (pixel >= 0) & (pixel <= length - 1)
        coords.append(cp.clip(pixel, 0, length - 1))
    if plan.omit_forward:
        supported &= theta[..., 0] != 0.
    return coords[::-1], supported


def finalize(runtime, cp, polar, reduction, radial_window, energy_index):
    integrated = remap_polar_chunk(runtime, polar[None], energy_index, reduction, cp)
    result = runtime._reduce_integrated_chunk_for_layout(integrated, reduction_plan=reduction, cp=cp)
    return (radial_window.select(result, energy_index, cp) if radial_window is not None else result)[0]
