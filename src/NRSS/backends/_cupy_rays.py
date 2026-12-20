"""Gather compact Fourier tiles for calibrated rays and contract the optical tensor."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
import warnings

import numpy as np

from ._cupy_endpoints import collect_endpoints

from .._beam import BeamFrame, DEFAULT_DIRECTION
from .._detector_geometry import DetectorGeometry, HC_EV_NM
from ._cupy_energy_basis import _TENSOR_AXES, mix_endpoint_tensor
from ._cupy_forward import retained_linear_weight


_TILE_PIXELS = 16384
_OUTSIDE_RAY = 1
_OUTSIDE_FFT = 2
_OUTSIDE_Q_MAX = 3
_OMITTED_FORWARD = 4
_SUPPORT_COLUMNS = ("valid", "outside_ray", "outside_fft", "outside_q_max", "omitted_forward")


@lru_cache(maxsize=None)
def _forward_corner_kernel(cp, device, flat=False):
    inputs = ("int64 z, int64 y, int64 x, float64 wz, float64 wy, float64 wx, "
              "float64 retained, bool omit, uint8 reason, int64 cz, int64 cy, int64 cx")
    outputs = "float32 weight"
    operation = """
        weight = reason || (omit && z == cz && y == cy && x == cx)
               ? 0.0f : (float)((wz * wy * wx) / retained);
    """
    name = "nrss_forward_corner_weight"
    if flat:
        # Select the fallback after the original float32 rounding. Endpoint
        # marking uses the extra sentinel. Contraction uses a valid basis slot.
        inputs += ", int64 ny, int64 nx, int64 missing"
        outputs += ", int64 endpoint"
        operation += "endpoint = weight != 0.f ? (z * ny + y) * nx + x : missing;"
        name += "_index"
    return cp.ElementwiseKernel(inputs, outputs, operation, name)



@lru_cache(maxsize=None)
def _forward_support_kernel(cp, device):
    return cp.ElementwiseKernel(
        "float64 z, float64 y, float64 x, bool unresolved, uint8 reason, "
        "int64 cz, int64 cy, int64 cx, uint8 omitted_forward",
        "float64 retained, bool omit, uint8 support",
        """
        const double dz = fmin(fabs(z - cz), 1.);
        const double dy = fmin(fabs(y - cy), 1.);
        const double dx = fmin(fabs(x - cx), 1.);
        const double transverse = __dadd_rn(dy, __dmul_rn(1. - dy, dx));
        const double remaining = __dadd_rn(dz, __dmul_rn(1. - dz, transverse));
        omit = !unresolved || remaining != 0.;
        retained = omit && remaining != 0. ? remaining : 1.;
        support = !reason && omit && remaining == 0. ? omitted_forward : reason;
        """,
        "nrss_forward_support",
    )


@dataclass
class _RayTile:
    span: slice
    out: object
    solid_angle: object
    reason: object
    lower: object
    upper: object
    fraction: object
    retained: object = None
    omit_origin: object = None
    beam_z_only: bool = False

    def corners(self, fft_shape, xp, method, *, flat_missing=None):
        if method == "nearest":
            coords = xp.where(self.fraction < 0.5, self.lower, self.upper)
            yield coords, (self.reason == 0).astype(xp.float32)
            return
        bounds = (self.lower, self.upper)
        weights = (1-self.fraction, self.fraction)
        center = tuple(np.int64(n // 2) for n in fft_shape) if self.retained is not None else None
        # The private flat iterator yields (linear index, weight). The
        # general path keeps (3-vector, weight) for phase-aware callers.
        flat = flat_missing is not None
        kernel = (_forward_corner_kernel(xp, xp.cuda.Device().id, flat)
                  if center is not None and xp is not np else None)
        if flat:
            grid = (np.int64(fft_shape[1]), np.int64(fft_shape[2]), flat_missing)
        # The aligned beam source is sampled on transverse FFT nodes. All
        # corners with an upper x or y index have identically zero weight.
        choices = [(0,) if n == 1 else (0, 1) for n in fft_shape]
        if self.beam_z_only:
            choices[1:] = [(0,), (0,)]
        for corner in product(*choices):
            columns = tuple(bounds[corner[i]][:, i] for i in range(3))
            factors = tuple(weights[corner[i]][:, i] for i in range(3))
            if flat:
                w, endpoint = kernel(*columns, *factors, self.retained, self.omit_origin,
                                     self.reason, *center, *grid)
                yield endpoint, w
                continue
            coords = xp.stack(columns, axis=1)
            if kernel is not None:
                w = kernel(*columns, *factors, self.retained, self.omit_origin, self.reason, *center)
            else:
                w = factors[0] * factors[1] * factors[2]
                if center is not None:
                    excluded = self.omit_origin & xp.all(coords == np.asarray(center), axis=1)
                    w = np.where(excluded | (self.reason != 0), 0., w / self.retained)
                w = w.astype(xp.float32)
            yield coords, w


def _indices(coords, shape):
    return (coords[:, 0] * shape[1] + coords[:, 1]) * shape[2] + coords[:, 2]


def _polarized_field(tensor, components, electric, xp):
    """Contract symmetric tensor coefficients with the incident field."""
    polarized = xp.zeros((3, tensor.shape[-1]), dtype=tensor.dtype)
    for value, i in zip(tensor, components):
        a, b = _TENSOR_AXES[i]
        polarized[a] += electric[b] * value
        if a != b:
            polarized[b] += electric[a] * value
    return polarized


def _transverse(field, outgoing, xp):
    longitudinal = (outgoing * field).sum(axis=0)
    return field - outgoing * longitudinal


def _power(field):
    return (field.real**2 + field.imag**2).sum(axis=0)


def _intensity(field, outgoing, xp):
    return _power(_transverse(field, outgoing, xp))


def _cross_powers(fx, fy, outgoing, xp):
    x = _transverse(fx, outgoing, xp)
    y = _transverse(fy, outgoing, xp)
    return xp.stack((_power(x), _power(y), 2 * (x.real * y.real + x.imag * y.imag).sum(axis=0)))


@dataclass
class FourierRayPlan:
    detector: DetectorGeometry
    fft_shape: tuple[int, int, int]
    voxel_nm: float
    interpolation: str
    fourier_order: str
    q_max: float | None
    components: tuple[int, ...]
    angle_policy: str
    requested_angles: tuple[float, float, float]
    beam_plane: bool = False
    omit_forward: bool = False
    beam_z_only: bool = False
    flat_powder: bool = False
    invariant_axes: tuple = ()

    @classmethod
    def build(cls, morphology, runtime, fft_shape):
        options = morphology._backend_options
        angles = tuple(map(float, morphology.EAngleRotation))
        angle_count = runtime._num_angles(morphology)
        # Legacy E-angle averages rotate a sampled detector in-place. A panel
        # on actual 3D rays uses a single transverse field in the lab instead.
        policy = "single"
        if angle_count > 1:
            policy = "single_after_legacy_angle_suppression"
            if not morphology._backend_runtime_state.get("_private_ray_angle_warned"):
                warnings.warn(
                    "A calibrated or oblique ray geometry uses one incident polarization. "
                    "The legacy multi-angle EAngleRotation average was suppressed. "
                    "Set polarization or polarization_angle_deg to select its field.",
                    UserWarning, stacklevel=4,
                )
                morphology._backend_runtime_state["_private_ray_angle_warned"] = True

        default_angle = angles[0] if angle_count == 1 else 0.0
        beam = BeamFrame.build(
            options.get("k_in", DEFAULT_DIRECTION), options.get("polarization"),
            options.get("polarization_angle_deg", default_angle),
        )
        detector = DetectorGeometry.build(beam, fft_shape, float(morphology.PhysSize), options.get("detector"))
        components = tuple(i for i, (a, b) in enumerate(_TENSOR_AXES)
                           if beam.electric_field[a] or beam.electric_field[b])
        return cls(detector, fft_shape, float(morphology.PhysSize), options.get("interpolation", "linear_intensity"),
                   options["fourier_order"], options.get("q_max"), components, policy,
                   angles)

    def tiles(self, energy, xp):
        count = math.prod(self.detector.shape)
        for start in range(0, count, _TILE_PIXELS):
            stop = min(start + _TILE_PIXELS, count)
            tile = self._tile(energy, xp.arange(start, stop), xp, slice(start, stop))
            # Keep arbitrary batches passed to tile_for_rays on the general path.
            tile.beam_z_only = self.beam_z_only
            yield tile

    def _tile(self, energy, pixels, xp, span):
        return self.tile_for_rays(*self.detector.rays(energy, pixels, xp), xp, span=span)

    def tile_for_rays(self, q, outgoing, valid, omega, xp, *, span=None):
        return self._tile_for_points(q, valid, xp, span=span, outgoing=outgoing, omega=omega)

    def _tile_for_points(self, q, valid, xp, *, span=None, outgoing=None, omega=None):
        shape = self.fft_shape
        center = xp.asarray([n//2 for n in shape])
        end = xp.asarray(shape) - 1
        step = 2 * np.pi / (xp.asarray(shape) * self.voxel_nm)
        logical = q[:, ::-1] / step + center
        # Only intensity powder opts into device fusion. Other consumers
        # keep the shared reference calculation, including singleton axes.
        fused = (self.flat_powder and self.omit_forward and xp is not np
                 and self.interpolation == "linear_intensity")
        unresolved = np.bool_(False)
        if self.omit_forward and (not fused or 1 in shape):
            singleton = end == 0
            unresolved = xp.any(singleton & (xp.abs(logical - center) >= 2e-10), axis=1)
        if self.invariant_axes:
            invariant = xp.ones(len(q), dtype=xp.bool_)
            for axis in self.invariant_axes:
                invariant &= xp.abs(logical[:, axis] - center[axis]) < 2e-10
        # A singleton spatial axis has no resolved variation in its q component.
        for axis, size in enumerate(shape):
            if size == 1:
                logical[:, axis] = 0
        nearest = xp.rint(logical)
        logical = xp.where(xp.abs(logical - nearest) < 2e-10, nearest, logical)
        in_fft = xp.all((logical >= 0) & (logical <= end), axis=1)
        if self.invariant_axes:
            in_fft &= invariant
        reason = xp.where(valid, xp.where(in_fft, 0, _OUTSIDE_FFT), _OUTSIDE_RAY)
        if self.q_max is not None:
            outside_q = xp.linalg.norm(q, axis=1) > self.q_max
            reason = xp.where((reason == 0) & outside_q, _OUTSIDE_Q_MAX, reason)
        reason = reason.astype(xp.uint8)
        safe = xp.where((reason == 0)[:, None], logical, 0)
        lower = xp.floor(safe).astype(xp.int64)
        upper = xp.minimum(lower + 1, end)
        fraction = safe - lower
        out = None if outgoing is None else outgoing.T.astype(xp.float32)
        tile = _RayTile(span, out, omega, reason, lower, upper, fraction)
        if self.omit_forward:
            if fused:
                kernel = _forward_support_kernel(xp, xp.cuda.Device().id)
                origin = [np.int64(n // 2) for n in shape]
                tile.retained, tile.omit_origin, tile.reason = kernel(
                    safe[:, 0], safe[:, 1], safe[:, 2], unresolved, reason, *origin, np.uint8(_OMITTED_FORWARD),
                )
                return tile
            distance = xp.abs(safe - center)
            # Nonzero transfer confined to an unresolved axis has no separate
            # FFT donor. Preserve that measurement when the resolved axes are zero.
            omit = ~(unresolved & xp.all(distance == 0, axis=1))
            if self.interpolation == "nearest":
                chosen = xp.where(fraction < 0.5, lower, upper)
                empty = xp.all(chosen == center, axis=1)
            else:
                retained = retained_linear_weight(xp.minimum(distance, 1.), xp)
                empty = retained == 0
                tile.retained = xp.where(omit & ~empty, retained, 1.)
                tile.omit_origin = omit
            tile.reason = xp.where((reason == 0) & omit & empty, _OMITTED_FORWARD, reason).astype(xp.uint8)
        return tile

    def endpoints(self, energies, xp, *, support_counts=None):
        """Union the participating bins using one byte per logical FFT point."""
        if self.beam_plane:
            qy, qx = map(xp.asarray, self.detector.axes())
            k = 2 * math.pi / (HC_EV_NM / max(energies))
            squared = qy[:, None]**2 + qx[None, :]**2
            return xp.flatnonzero((squared <= k*k) & (squared != 0) if self.omit_forward else squared <= k*k)
        sentinel = math.prod(self.fft_shape)
        energies = tuple(dict.fromkeys(energies))

        def blocks():
            for energy in energies:
                counts = xp.zeros(len(self.support_columns), dtype=xp.int64) if support_counts is not None else None
                for tile in self.tiles(energy, xp):
                    if counts is not None:
                        counts += self._counts(tile, xp)
                    for indices, _, _ in self._indexed_corners(xp, tile, np.int64(sentinel)):
                        yield indices
                if support_counts is not None:
                    support_counts[energy] = counts

        corners = 1 if self.interpolation == "nearest" else 8
        visits = corners * len(energies) * math.prod(self.detector.shape)
        return collect_endpoints(xp, sentinel, blocks(), maximum_visits=visits)

    def _center_phase(self, coords, xp, *, shift=None):
        # Rephase to the voxel-center origin before interpolating amplitudes.
        # Uncorrected index-zero FFT phases can cancel adjacent endpoints.
        if shift is None:
            shift = xp.asarray([(n-1)/(2*n) for n in self.fft_shape])
        midpoint = xp.asarray([n//2 for n in self.fft_shape])
        sign = 1 if self.fourier_order == "physical" else -1
        return xp.exp(sign * 2j * np.pi * ((coords-midpoint) @ shift)).astype(xp.complex64)

    @property
    def support_columns(self):
        return _SUPPORT_COLUMNS if self.omit_forward else _SUPPORT_COLUMNS[:-1]

    def _counts(self, tile, xp):
        return (xp.arange(len(self.support_columns), dtype=xp.uint8)[:, None] == tile.reason).sum(axis=1)

    def _indexed_corners(self, xp, tile, missing):
        # Intensity contractions do not need the 3-vector for phase alignment.
        if (self.flat_powder and self.omit_forward and xp is not np
                and self.interpolation == "linear_intensity" and tile.retained is not None):
            for idx, weight in tile.corners(self.fft_shape, xp, self.interpolation, flat_missing=missing):
                yield idx, weight, None
            return
        live = tile.reason == 0
        for coords, weight in tile.corners(self.fft_shape, xp, self.interpolation):
            indices = xp.where(live & (weight != 0), _indices(coords, self.fft_shape), missing)
            yield indices, weight, coords

    def _endpoint_corners(self, basis, xp, tile):
        return self._indexed_corners(xp, tile, basis.indices[0])

    def _tensor_corners(self, basis, energy_index, xp, tile, *, precise=False):
        for indices, weight, coords in self._endpoint_corners(basis, xp, tile):
            if precise:
                columns = xp.searchsorted(basis.indices, indices)
                coeff = basis.coefficients[energy_index].astype(xp.complex128)
                tensor = coeff @ basis.values[:, columns].astype(xp.complex128)
            else:
                tensor = mix_endpoint_tensor(xp, basis, energy_index, indices)
            if self.omit_forward:
                # The safe lookup for absent donors may contain an unrelated NaN.
                xp.copyto(tensor, 0., where=weight[None, :] == 0.)
            yield tensor, weight, coords

    def _project_tile(self, basis, energy_index, energy, xp, tile, electric=None):
        if basis.indices.size == 0:
            return xp.full(tile.reason.size, xp.nan, dtype=xp.float32)
        k = 2 * math.pi / (HC_EV_NM / energy)
        scale = np.float32((k*k/(4*np.pi))**2)
        if electric is None:
            electric = np.asarray(self.detector.beam.electric_field, dtype=np.float32)
        live = tile.reason == 0
        amplitude_mode = self.interpolation == "linear_amplitude"
        accum = xp.zeros((3, live.size), dtype=xp.complex64) if amplitude_mode else xp.zeros(live.size, dtype=xp.float32)
        for tensor, weight, coords in self._tensor_corners(basis, energy_index, xp, tile):
            field = _polarized_field(tensor, self.components, electric, xp)
            if amplitude_mode:
                accum += field * (weight * self._center_phase(coords, xp))
            else:
                accum += weight * _intensity(field, tile.out, xp)
        intensity = _intensity(accum, tile.out, xp) if amplitude_mode else accum
        if self.detector.pixel_counts:
            intensity *= tile.solid_angle.astype(xp.float32)
        return xp.where(live, intensity * scale, xp.nan)

    def response_planes(self, basis, energy_index, energy, xp):
        """Project the coherent orthogonal responses onto one source panel."""
        detector = self.detector
        size = math.prod(detector.shape)
        result = xp.empty((3, size), dtype=xp.float32)
        for tile in self.tiles(energy, xp):
            result[:, tile.span] = self.response_tile(basis, energy_index, energy, xp, tile)
        return result.reshape((3, *detector.shape))

    def response_tile(self, basis, energy_index, energy, xp, tile):
        live = tile.reason == 0
        result = xp.zeros((3, live.size), dtype=xp.float32)
        if not basis.indices.size:
            result.fill(xp.nan)
            return result
        k = 2 * math.pi * energy / HC_EV_NM
        u, v = (np.asarray(axis, dtype=np.float32) for axis in (self.detector.beam.u, self.detector.beam.v))
        amplitude = self.interpolation == "linear_amplitude"
        if amplitude:
            fx = xp.zeros((3, live.size), dtype=xp.complex64)
            fy = xp.zeros_like(fx)
        for tensor, weight, coords in self._tensor_corners(basis, energy_index, xp, tile):
            x = _polarized_field(tensor, self.components, u, xp)
            y = _polarized_field(tensor, self.components, v, xp)
            if amplitude:
                factor = weight * self._center_phase(coords, xp)
                fx += x * factor
                fy += y * factor
            else:
                result += weight * _cross_powers(x, y, tile.out, xp)
        if amplitude:
            result = _cross_powers(fx, fy, tile.out, xp)
        return xp.where(live, result * np.float32((k*k/(4*np.pi))**2), xp.nan)

    def project_rectangle(self, basis, energy_index, energy, xp, rectangle):
        result = xp.empty(rectangle.size, dtype=xp.float32)
        for start in range(0, rectangle.size, _TILE_PIXELS):
            span = slice(start, min(start + _TILE_PIXELS, rectangle.size))
            indices = rectangle.global_columns(xp.arange(span.start, span.stop), self.detector.shape[1])
            tile = self._tile(energy, indices, xp, span)
            result[span] = self._project_tile(basis, energy_index, energy, xp, tile)
        return result.reshape(rectangle.shape)

    def project(self, basis, energy_index, energy, xp):
        result = xp.empty(math.prod(self.detector.shape), dtype=xp.float32)
        coverage = xp.zeros(len(self.support_columns), dtype=xp.int64)
        for tile in self.tiles(energy, xp):
            coverage += self._counts(tile, xp)
            result[tile.span] = self._project_tile(basis, energy_index, energy, xp, tile)
        return result.reshape(self.detector.shape), coverage

    def metadata(self):
        return {
            "beam": self.detector.beam.metadata(),
            "detector": self.detector.metadata(),
            "angle_policy": self.angle_policy,
            "requested_angles_deg": self.requested_angles,
            "angle_range_order": ("StartAngle", "IncrementAngle", "EndAngle"),
            "interpolation": self.interpolation,
            "projector": "on_shell_transverse",
            "tensor_components": ["xx xy xz yy yz zz".split()[i] for i in self.components],
            "q_max_nm_inv": self.q_max,
            "thin_axes_ZYX": [axis for axis, n in zip("ZYX", self.fft_shape) if n == 1],
        }
