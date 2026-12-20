"""Incident direction and transverse electric field in laboratory XYZ coordinates."""

from dataclasses import dataclass
import math

import numpy as np


DEFAULT_DIRECTION = (0.0, 0.0, 1.0)


def unit_vector(value, name):
    """Normalize a finite, nonzero XYZ vector without overflow or underflow."""
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite nonzero XYZ vector.") from None
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite nonzero XYZ vector.")
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError(f"{name} must be a finite nonzero XYZ vector.")
    vector = vector / scale
    return tuple(float(x) for x in vector / np.linalg.norm(vector))


def _transverse(vector, k_in):
    field = np.array(unit_vector(vector, "polarization"))
    drift = float(field @ k_in)
    if abs(drift) > 1e-10:
        raise ValueError("polarization must be transverse to k_in.")
    return np.array(unit_vector(field - drift * np.asarray(k_in), "polarization"))


def _horizontal_axis(k_in, field):
    sx, _, sz = k_in
    if sz != 0:
        # Multiply through by s_z before normalization. A positive lab x
        # projection fixes the sign on both hemispheres.
        sign = math.copysign(1, sz)
        return np.array(unit_vector((sign * sz, 0, -sign * sx), "horizontal field"))
    if sx == 0:
        return np.array((1.0, 0.0, 0.0))
    if field is not None:
        return field
    raise ValueError("Supply an explicit transverse polarization for grazing incidence.")


@dataclass(frozen=True)
class BeamFrame:
    k_in: tuple[float, float, float]
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    electric_field: tuple[float, float, float]
    field_angle_deg: float
    field_source: str

    @classmethod
    def build(cls, k_in=DEFAULT_DIRECTION, polarization=None, angle_deg=0):
        direction = unit_vector(k_in, "k_in")
        explicit = None if polarization is None else _transverse(polarization, direction)
        u = _horizontal_axis(direction, explicit)
        v = np.cross(direction, u)
        e1 = u if explicit is None else explicit
        if not math.isfinite(angle_deg):
            raise ValueError("The polarization angle must be finite.")
        angle = math.radians(angle_deg)
        e = math.cos(angle) * e1 + math.sin(angle) * np.cross(direction, e1)
        source = "horizontal_xy" if explicit is None else "explicit_transverse"
        return cls(direction, tuple(u), tuple(v), tuple(e), float(angle_deg), source)

    def metadata(self):
        return {
            "k_in": self.k_in,
            "u_lab": self.u,
            "v_lab": self.v,
            "electric_field_lab": self.electric_field,
            "field_angle_deg": self.field_angle_deg,
            "field_source": self.field_source,
        }


def use_ray_geometry(options):
    """Route beam and detector options that require sampling general 3D rays."""
    return (
        options.get("k_in", DEFAULT_DIRECTION) != DEFAULT_DIRECTION
        or any(key in options for key in ("detector", "polarization", "polarization_angle_deg", "interpolation", "sample_rotation_angles"))
    )
