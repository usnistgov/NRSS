"""Gather compact Fourier tiles for calibrated rays and contract the optical tensor."""

from dataclasses import dataclass
from itertools import product
import math
import warnings

import numpy as np

from .._beam import BeamFrame, DEFAULT_DIRECTION
from .._detector_geometry import DetectorGeometry, HC_EV_NM
from ._cupy_energy_basis import _TENSOR_AXES, mix_endpoint_tensor


_TILE_PIXELS = 16384
_OUTSIDE_RAY = 1
_OUTSIDE_FFT = 2
_OUTSIDE_Q_MAX = 3


@dataclass
class _RayTile:
    span: slice
    out: object
    solid_angle: object
    reason: object
    lower: object
    upper: object
    fraction: object

    def corners(self, fft_shape, xp, method):
        if method == "nearest":
            coords = xp.where(self.fraction < 0.5, self.lower, self.upper)
            yield coords, xp.ones(self.reason.shape, dtype=xp.float32)
            return
        bounds = (self.lower, self.upper)
        weights = (1-self.fraction, self.fraction)
        for corner in product(*[(0,) if n == 1 else (0, 1) for n in fft_shape]):
            coords = xp.stack([bounds[corner[i]][:, i] for i in range(3)], axis=1)
            w = weights[corner[0]][:, 0] * weights[corner[1]][:, 1] * weights[corner[2]][:, 2]
            yield coords, w.astype(xp.float32)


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
            yield self._tile(energy, xp.arange(start, stop), xp, slice(start, stop))

    def _tile(self, energy, pixels, xp, span):
        return self.tile_for_rays(*self.detector.rays(energy, pixels, xp), xp, span=span)

    def tile_for_rays(self, q, outgoing, valid, omega, xp, *, span=None):
        shape = self.fft_shape
        center = xp.asarray([n//2 for n in shape])
        end = xp.asarray(shape) - 1
        step = 2 * np.pi / (xp.asarray(shape) * self.voxel_nm)
        logical = q[:, ::-1] / step + center
        # A singleton spatial axis has no resolved variation in its q component.
        for axis, size in enumerate(shape):
            if size == 1:
                logical[:, axis] = 0
        nearest = xp.rint(logical)
        logical = xp.where(xp.abs(logical - nearest) < 2e-10, nearest, logical)
        in_fft = xp.all((logical >= 0) & (logical <= end), axis=1)
        reason = xp.where(valid, xp.where(in_fft, 0, _OUTSIDE_FFT), _OUTSIDE_RAY)
        if self.q_max is not None:
            outside_q = xp.linalg.norm(q, axis=1) > self.q_max
            reason = xp.where((reason == 0) & outside_q, _OUTSIDE_Q_MAX, reason)
        reason = reason.astype(xp.uint8)
        safe = xp.where((reason == 0)[:, None], logical, 0)
        lower = xp.floor(safe).astype(xp.int64)
        upper = xp.minimum(lower + 1, end)
        return _RayTile(span, outgoing.T.astype(xp.float32), omega, reason, lower, upper, safe-lower)

    def endpoints(self, energies, xp, *, support_counts=None):
        """Union the participating bins using one byte per logical FFT point."""
        if self.beam_plane:
            qy, qx = map(xp.asarray, self.detector.axes())
            k = 2 * math.pi / (HC_EV_NM / max(energies))
            return xp.flatnonzero(qy[:, None]**2 + qx[None, :]**2 <= k*k)
        sentinel = math.prod(self.fft_shape)
        selected = xp.zeros(sentinel + 1, dtype=xp.bool_)
        for energy in dict.fromkeys(energies):
            counts = xp.zeros(4, dtype=xp.int64) if support_counts is not None else None
            for tile in self.tiles(energy, xp):
                if counts is not None:
                    counts += self._counts(tile, xp)
                live = tile.reason == 0
                for coords, weight in tile.corners(self.fft_shape, xp, self.interpolation):
                    endpoint = _indices(coords, self.fft_shape)
                    selected[xp.where(live & (weight != 0), endpoint, sentinel)] = True
            if support_counts is not None:
                support_counts[energy] = counts
        return xp.flatnonzero(selected[:-1])

    def _center_phase(self, coords, xp):
        # Rephase to the voxel-center origin before interpolating amplitudes.
        # Uncorrected index-zero FFT phases can cancel adjacent endpoints.
        shift = xp.asarray([(n-1)/(2*n) for n in self.fft_shape])
        midpoint = xp.asarray([n//2 for n in self.fft_shape])
        sign = 1 if self.fourier_order == "physical" else -1
        return xp.exp(sign * 2j * np.pi * ((coords-midpoint) @ shift)).astype(xp.complex64)

    @staticmethod
    def _counts(tile, xp):
        return (xp.arange(4, dtype=xp.uint8)[:, None] == tile.reason).sum(axis=1)

    def _endpoint_corners(self, basis, xp, tile):
        live = tile.reason == 0
        for coords, weight in tile.corners(self.fft_shape, xp, self.interpolation):
            indices = xp.where(live & (weight != 0), _indices(coords, self.fft_shape), basis.indices[0])
            yield indices, weight, coords

    def _tensor_corners(self, basis, energy_index, xp, tile, *, precise=False):
        for indices, weight, coords in self._endpoint_corners(basis, xp, tile):
            if precise:
                columns = xp.searchsorted(basis.indices, indices)
                coeff = basis.coefficients[energy_index].astype(xp.complex128)
                tensor = coeff @ basis.values[:, columns].astype(xp.complex128)
            else:
                tensor = mix_endpoint_tensor(xp, basis, energy_index, indices)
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
        coverage = xp.zeros(4, dtype=xp.int64)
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
