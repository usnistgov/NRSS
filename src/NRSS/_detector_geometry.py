"""Calibration and tiled signed-ray geometry for opt-in Born detectors."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from ._beam import unit_vector


HC_EV_NM = 1239.84197
LAB_FRAME = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def snap_pixel_coordinates(coords, xp):
    """Snap coordinate roundoff within the calibrated 2e-10 pixel tolerance."""
    integer = xp.rint(coords)
    return xp.where(xp.abs(coords - integer) < 2e-10, integer, coords)


def _numbers(value, length, name):
    try:
        fields = tuple(map(float, value))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain {length} finite numbers.") from None
    if len(fields) != length or not all(map(math.isfinite, fields)):
        raise ValueError(f"{name} must contain {length} finite numbers.")
    return fields


def _scalar(value, name):
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be finite.") from None
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def normalize_detector(value):
    """Validate the serialized geometry options without allocating detector rays."""
    if not isinstance(value, Mapping):
        raise ValueError("detector must be a calibration mapping.")
    options = dict(value)
    kind = options.setdefault("kind", "reciprocal")
    if kind not in ("reciprocal", "physical"):
        raise ValueError("detector kind must be 'reciprocal' or 'physical'.")
    keys = {"kind", "pointing", "u_lab", "v_lab"}  # common orientation controls
    if kind == "physical":
        keys |= {"shape_yx", "distance_mm", "center_mm", "pitch_mm", "center_px",
                 "arm_axis_lab", "arm_angle_deg", "tilt_deg", "roll_deg", "offset_mm", "pixel_counts"}
    if unknown := set(options) - keys:
        raise ValueError(f"Unsupported {kind} detector options {', '.join(map(str, unknown))}.")
    pointing = options.setdefault("pointing", "following")
    if pointing not in ("following", "fixed"):
        raise ValueError("detector pointing must be 'following' or 'fixed'.")
    explicit_axes = "u_lab" in options or "v_lab" in options
    if explicit_axes:
        if "u_lab" not in options or "v_lab" not in options:
            raise ValueError("Provide both u_lab and v_lab for a calibrated detector frame.")
        u, v = (unit_vector(options[name], name) for name in ("u_lab", "v_lab"))
        if abs(np.dot(u, v)) > 1e-10:
            raise ValueError("Detector axes u_lab and v_lab must be orthogonal.")
        if {"arm_angle_deg", "arm_axis_lab", "tilt_deg", "roll_deg"} & options.keys():
            raise ValueError("Calibrated lab axes are incompatible with arm, tilt, or roll options.")
        options["u_lab"], options["v_lab"] = u, v
    if kind == "reciprocal":
        return options

    if "shape_yx" in options:
        shape = options["shape_yx"]
        if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape
        ):
            raise ValueError("detector.shape_yx requires two positive integers.")
        options["shape_yx"] = tuple(map(int, shape))
    if "pitch_mm" not in options:
        raise ValueError("A physical detector requires pitch_mm in X,Y order.")
    pitch = options["pitch_mm"]
    pitch = (float(pitch),) * 2 if np.isscalar(pitch) else pitch
    options["pitch_mm"] = _numbers(pitch, 2, "pitch_mm")
    if min(options["pitch_mm"]) <= 0:
        raise ValueError("Detector pitches must be positive.")
    if "center_mm" in options:
        if {"distance_mm", "arm_angle_deg", "arm_axis_lab", "offset_mm"} & options.keys():
            raise ValueError("A calibrated center_mm is incompatible with distance, arm, or offset options.")
        options["center_mm"] = _numbers(options["center_mm"], 3, "center_mm")
    else:
        distance = _scalar(options.get("distance_mm"), "distance_mm")
        if distance <= 0:
            raise ValueError("Detector distance_mm must be positive.")
        options["distance_mm"] = distance
    for name in ("center_px", "tilt_deg", "offset_mm"):
        if name in options:
            options[name] = _numbers(options[name], 3 if name == "offset_mm" else 2, name)
    for name in ("arm_angle_deg", "roll_deg"):
        if name in options:
            options[name] = _scalar(options[name], name)
    if "arm_angle_deg" in options and "arm_axis_lab" not in options:
        raise ValueError("A detector arm angle requires arm_axis_lab.")
    if "arm_axis_lab" in options:
        options["arm_axis_lab"] = unit_vector(options["arm_axis_lab"], "arm_axis_lab")
    if "pixel_counts" in options:
        if not isinstance(options["pixel_counts"], (bool, np.bool_)):
            raise ValueError("pixel_counts must be a boolean.")
        options["pixel_counts"] = bool(options["pixel_counts"])
    return options


def _rotate(vectors, axis, degrees):
    """Right-hand Rodrigues rotation of one or more vectors."""
    angle = math.radians(degrees)
    return (math.cos(angle) * vectors + math.sin(angle) * np.cross(axis, vectors)
            + (1 - math.cos(angle)) * (vectors @ axis)[..., None] * axis)


@dataclass(frozen=True)
class DetectorGeometry:
    kind: str
    shape: tuple[int, int]
    step_xy: tuple[float, float]
    center_px: tuple[float, float]
    center_mm: tuple[float, float, float] | None
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    normal: tuple[float, float, float]
    beam: object
    pixel_counts: bool
    pointing: str

    @classmethod
    def build(cls, beam, fft_shape, voxel_nm, options=None, *, reciprocal_step_xy=None):
        options = {} if options is None else options
        kind = options.get("kind", "reciprocal")
        pointing = options.get("pointing", "following")
        basis = (beam.u, beam.v) if pointing == "following" else LAB_FRAME
        u, v = np.array(basis)
        beam_normal = np.cross(u, v)

        if "u_lab" in options:
            u, v = np.array((options["u_lab"], options["v_lab"]))
            # Canonicalize the last few bits of a calibrated basis.
            v = np.array(unit_vector(v - (u @ v) * u, "v_lab"))
        elif "arm_angle_deg" in options:
            arm = np.array(options["arm_axis_lab"])
            u, v = _rotate(np.stack((u, v)), arm, options["arm_angle_deg"])
            beam_normal = _rotate(beam_normal, arm, options["arm_angle_deg"])

        if kind == "reciprocal":
            ny, nx = fft_shape[1:]
            normal = np.cross(u, v)
            if np.dot(normal, beam.k_in) <= 1e-12:
                raise ValueError("A reciprocal detector must face the incident direction. Use following pointing.")
            step = ((2 * np.pi / (nx * voxel_nm), 2 * np.pi / (ny * voxel_nm))
                    if reciprocal_step_xy is None else tuple(reciprocal_step_xy))
            return cls(kind, (ny, nx), step, (nx // 2, ny // 2), None,
                       tuple(u), tuple(v), tuple(normal), beam, False, pointing)

        center = options.get("center_mm")
        if center is None:
            center = options["distance_mm"] * beam_normal + np.array(options.get("offset_mm", (0, 0, 0)))
        t_u, t_v = options.get("tilt_deg", (0, 0))
        v = _rotate(v, u, t_u)
        u = _rotate(u, v, t_v)
        normal = np.cross(u, v)
        u, v = _rotate(np.stack((u, v)), normal, options.get("roll_deg", 0))
        if np.dot(center, normal) <= 1e-12:
            raise ValueError("Physical detector normal must point away from the sample and its plane cannot cross it.")
        ny, nx = options.get("shape_yx", fft_shape[1:])
        center_px = options.get("center_px", ((nx - 1) / 2, (ny - 1) / 2))
        return cls(kind, (ny, nx), options["pitch_mm"], center_px, tuple(center), tuple(u), tuple(v),
                   tuple(normal), beam, options.get("pixel_counts", False), pointing)

    def _offsets(self, pixel, xp):
        y, x = xp.divmod(pixel, self.shape[1])
        return (x - self.center_px[0]) * self.step_xy[0], (y - self.center_px[1]) * self.step_xy[1]

    def axes(self):
        ny, nx = self.shape
        left = (np.arange(nx) - self.center_px[0]) * self.step_xy[0]
        bottom = (np.arange(ny) - self.center_px[1]) * self.step_xy[1]
        return bottom, left

    @property
    def beam_aligned(self):
        return self.kind == "reciprocal" and np.allclose(
            self.normal, self.beam.k_in, rtol=0., atol=1e-10,
        )

    def sector_offset(self, *, calibrated):
        u, v = (self.beam.u, self.beam.v) if calibrated else (self.u, self.v)
        e = self.beam.electric_field
        return math.degrees(math.atan2(np.dot(e, v), np.dot(e, u)))

    def inverse_intersection(self, outgoing, q, xp, *, solid_angle=False):
        """Return detector-frame coordinates, physical facing, and optional solid angle."""
        normal = xp.asarray(self.normal)
        facing = outgoing @ normal
        omega = None
        if self.kind == "physical":
            center = xp.asarray(self.center_mm)
            distance = (center @ normal) / xp.where(facing > 0, facing, 1)
            offset = distance[..., None] * outgoing - center
            supported = facing > 0
            if solid_angle:
                omega = math.prod(self.step_xy) * facing / distance**2
        else:
            offset = q
            supported = facing >= 0
        pixels = tuple(
            offset @ xp.asarray(axis) / step + origin
            for axis, step, origin in zip((self.u, self.v), self.step_xy, self.center_px)
        )
        return pixels, supported, omega

    def forward_pixel(self):
        """Return the pixel hit by the incident direction, when one exists."""
        x, y = self.center_px
        if self.kind == "physical":
            beam = np.asarray(self.beam.k_in)
            normal = np.asarray(self.normal)
            facing = beam @ normal
            if facing <= 0.:
                return None
            center = np.asarray(self.center_mm)
            offset = ((center @ normal) / facing) * beam - center
            x += (offset @ self.u) / self.step_xy[0]
            y += (offset @ self.v) / self.step_xy[1]
        row, col = round(y), round(x)
        if (abs(row - y) < 2e-10 and abs(col - x) < 2e-10
                and 0 <= row < self.shape[0] and 0 <= col < self.shape[1]):
            return row, col
        return None

    def rays(self, energy, pixels, xp):
        """Evaluate a tile. Return signed q, unit outgoing rays, validity, and solid angle."""
        k = 2 * math.pi / (HC_EV_NM / float(energy))
        x, y = self._offsets(pixels, xp)
        s, u, v, n = (xp.asarray(axis) for axis in (self.beam.k_in, self.u, self.v, self.normal))
        if self.kind == "physical":
            pos = xp.asarray(self.center_mm) + x[:, None] * u + y[:, None] * v
            distance = xp.linalg.norm(pos, axis=1)
            out = pos / distance[:, None]
            cosine = out @ n
            area = math.prod(self.step_xy)
            return k * (out - s), out, cosine > 0, area * cosine / distance**2

        su = np.dot(self.beam.k_in, self.u)
        sv = np.dot(self.beam.k_in, self.v)
        kn = k * np.dot(self.beam.k_in, self.normal)
        transverse = x*x + y*y + (2*k*su)*x + (2*k*sv)*y
        radicand = kn*kn - transverse
        w = -transverse / (kn + xp.sqrt(xp.maximum(radicand, 0)))
        q = x[:, None]*u + y[:, None]*v + w[:, None]*n
        return q, s + q/k, radicand >= 0, None

    def metadata(self):
        return {
            "kind": self.kind,
            "shape_yx": self.shape,
            "pitch_xy": self.step_xy,
            "center_px_xy": self.center_px,
            "center_mm_lab": self.center_mm,
            "u_lab": self.u,
            "v_lab": self.v,
            "normal_lab": self.normal,
            "pointing": self.pointing,
            "pitch_units": "nm^-1" if self.kind == "reciprocal" else "mm",
            "intensity_measure": "per_pixel_solid_angle" if self.pixel_counts else "per_solid_angle",
        }
