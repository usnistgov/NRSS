"""Native first-Born scattering from a spherical radial material profile."""

from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy as shallow_copy

import numpy as np


_FIELDS = ("r_nm", "phi", "Qrr", "core_phi", "exterior_phi")
_MOMENTS = ("M", "Grr")


def _labels(mapping, name):
    values = mapping.get(name)
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must contain ordered string labels.")
    if any(not isinstance(label, str) or not label for label in values) or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique, nonempty string labels.")
    return tuple(values)


def _validate(data, xp):
    phi, order, core, exterior = (data[name] for name in ("phi", "Qrr", "core_phi", "exterior_phi"))
    axes = (len(data["case_ids"]), len(data["material_ids"]))
    radii = data["r_nm"]
    if phi.ndim != 3 or phi.shape[:2] != axes or not phi.shape[-1] or order.shape != phi.shape:
        raise ValueError("phi and Qrr must have matching [case, material, radius] shapes.")
    if radii.shape not in ((phi.shape[-1],), (axes[0], phi.shape[-1])):
        raise ValueError("r_nm must have shape [radius] or [case, radius].")
    if core.shape != axes or exterior.shape != axes:
        raise ValueError("core_phi and exterior_phi must have shape [case, material].")
    flat_radii = xp.broadcast_to(radii, (axes[0], phi.shape[-1]))
    checks = [
        ("r_nm must be finite, nonnegative and increasing to a positive outer radius.",
         xp.isfinite(radii).all() & (flat_radii[:, 0] >= 0).all() & (flat_radii[:, -1] > 0).all()
         & (xp.diff(radii, axis=-1) > 0).all()),
        ("Qrr must lie in [-0.5, 1] and the occupied origin must be isotropic.",
         (xp.isfinite(order) & (order >= -.5 - 1e-12) & (order <= 1 + 1e-12)).all()
         & ((flat_radii[:, :1] > 0) | (abs(order[:, :, 0] * phi[:, :, 0]) <= 1e-12)).all()),
    ]
    for name, value in (("phi", phi), ("core_phi", core), ("exterior_phi", exterior)):
        valid = xp.isfinite(value).all() & (value >= 0).all()
        if data["density_mode"] == "volume_fraction":
            valid &= (value <= 1 + 1e-12).all() & (abs(value.sum(axis=1) - 1) <= 1e-7).all()
        checks.append((f"{name} has invalid density or material closure.", valid))
    if "M" in data:
        mass, moment = (data[name] for name in _MOMENTS)
        if mass.shape != phi.shape or moment.shape != phi.shape:
            raise ValueError("M and Grr must match the shape of phi.")
        supported = mass > 1e-12
        ratio = moment / xp.where(supported, mass, 1)
        matches = xp.where(supported, abs(order - ratio) <= 3e-7 + 1e-7 * abs(ratio),
                           (abs(order) <= 3e-7) & (abs(moment) <= 1e-12))
        checks.append(("Qrr must match Grr/M where supported by finite, nonnegative M.",
                       (xp.isfinite(mass) & xp.isfinite(moment) & (mass >= -1e-13) & matches).all()))
    valid = xp.stack([value for _, value in checks])
    if xp is not np:
        valid = valid.get()
    for (message, _), good in zip(checks, valid, strict=True):
        if not good:
            raise ValueError(message)


class RadialMorphology:
    """Concentric radial material profile with an explicitly declared exterior.

    The first radius bounds an isotropic core. The material-derived shell
    susceptibilities are linear between knots. The exterior starts beyond the
    final knot. One positive knot denotes a homogeneous core with no shell.
    """

    @classmethod
    def from_radial_v1(cls, payload, *, optics=None, copy=False, config=None,
                       backend_options=None, stream=None, producer_event=None):
        """Retain float64 fields on their device, or copy them explicitly."""
        owner = None
        if not isinstance(payload, Mapping):
            owner = payload
            payload = owner.to_radial_v1()
        if payload.get("schema") != "radial-morph/1":
            raise ValueError("Expected schema='radial-morph/1'.")
        if payload.get("radius_units", "nm") != "nm":
            raise ValueError("r_nm must be in absolute nanometres.")
        missing = set(_FIELDS) - payload.keys()
        if missing:
            raise ValueError(f"Missing radial fields {sorted(missing)}.")
        if ("M" in payload) != ("Grr" in payload):
            raise ValueError("M and Grr must be supplied together.")
        density = payload.get("density_mode")
        if density == "relative_density" and payload.get("density_to_susceptibility") != "linear":
            raise ValueError("relative_density requires density_to_susceptibility='linear'.")
        if density not in ("volume_fraction", "relative_density"):
            raise ValueError("Unsupported radial density mode.")

        obj = cls()
        obj._xp = xp = np
        obj._device = None
        if hasattr(payload["phi"], "__cuda_array_interface__"):
            import cupy as cp

            obj._xp = xp = cp
            obj._device = cp.cuda.Device().id
        obj._owner = owner
        obj._event = None
        obj._optics = None
        obj._copy_bytes = 0
        obj._optics_upload_bytes = 0
        obj._config = dict(config or {})
        obj._backend_options = dict(backend_options or {})
        obj._data = {"schema": "radial-morph/1", "radius_units": "nm",
                     "case_ids": _labels(payload, "case_ids"),
                     "material_ids": _labels(payload, "material_ids"), "density_mode": density}
        if density == "relative_density":
            obj._data["density_to_susceptibility"] = "linear"
        with obj._stream(stream) as active:
            if producer_event is not None:
                if active is None:
                    raise ValueError("A producer event requires CUDA fields.")
                obj._wait_event(active, producer_event)
            elif active is not None and owner is not None:
                owner.wait_on(active)
            field_names = _FIELDS + (_MOMENTS if "M" in payload else ())
            for name in field_names:
                value = payload[name]
                is_cuda = hasattr(value, "__cuda_array_interface__")
                if is_cuda != (xp is not np) or (is_cuda and value.device.id != obj._device):
                    raise ValueError(f"{name} is on a different namespace or CUDA device.")
                if copy:
                    value = xp.array(value, dtype=xp.float64, order="C", copy=True)
                    obj._copy_bytes += value.nbytes
                elif not isinstance(value, xp.ndarray) or value.dtype != xp.float64 or not value.flags.c_contiguous:
                    raise ValueError(f"{name} must be a contiguous float64 array when copy=False.")
                obj._data[name] = value
            _validate(obj._data, xp)
            if optics is not None:
                obj.bind_optics(optics, stream=active)
            if active is not None:
                obj._event = active.record()
        return obj

    def _stream(self, stream):
        if self._xp is np:
            if stream is not None:
                raise ValueError("Only CUDA fields accept a consumer stream.")
            return nullcontext()
        if self._device != self._xp.cuda.Device().id:
            raise ValueError(f"Activate CUDA device {self._device} before using the radial fields.")
        if stream is not None and stream.device_id not in (-1, self._device):
            raise ValueError("Consumer stream belongs to a different CUDA device.")
        return stream if stream is not None else self._xp.cuda.get_current_stream()

    def _wait_event(self, stream, event):
        if getattr(event, "device_id", -1) not in (-1, self._device):
            raise ValueError("Producer event belongs to a different CUDA device.")
        stream.wait_event(event)

    def wait_on(self, stream):
        """Order a CUDA consumer after the latest validated field state."""
        if self._event is not None:
            self._stream(stream)
            self._wait_event(stream, self._event)

    def mark_modified(self, *, stream=None):
        """Validate a borrowed profile after external edits on the producer stream."""
        with self._stream(stream) as active:
            if active is not None:
                self.wait_on(active)
            _validate(self._data, self._xp)
            if active is not None:
                self._event = active.record()

    def bind_optics(self, tables, *, stream=None):
        """Replace the calibrated material-index tables for subsequent captures."""
        xp = self._xp
        prepared = []
        uploaded = 0
        with self._stream(stream) as active:
            for material in self.material_ids:
                if material not in tables:
                    raise ValueError(f"Missing optics for material {material!r}.")
                table = tables[material]
                columns = []
                for name, dtype in (("energy_eV", xp.float64), ("n_e", xp.complex128), ("n_o", xp.complex128)):
                    if name not in table:
                        raise ValueError(f"Missing {name} in optics for {material!r}.")
                    source = table[name]
                    device = hasattr(source, "__cuda_array_interface__")
                    if device and (xp is np or source.device.id != self._device):
                        raise ValueError(f"{material}.{name} is on a different device.")
                    value = xp.array(source, dtype=dtype, order="C", copy=True)
                    uploaded += value.nbytes if xp is not np and not device else 0
                    columns.append(value)
                e, ne, no = columns
                if e.ndim != 1 or not e.size or ne.shape != e.shape or no.shape != e.shape:
                    raise ValueError(f"Optical columns for {material!r} must be matching, nonempty vectors.")
                if not bool((xp.isfinite(e).all() & (e[0] > 0) & (xp.diff(e) > 0).all()
                             & xp.isfinite(ne).all() & xp.isfinite(no).all()
                             & (ne.real > 0).all() & (no.real > 0).all()
                             & (ne.imag >= 0).all() & (no.imag >= 0).all())):
                    raise ValueError(f"Optics for {material!r} require increasing energies and passive indices.")
                prepared.append((e, ne, no))
            if active is not None:
                self.wait_on(active)
                self._event = active.record()
        self._optics = tuple(prepared)
        self._optics_upload_bytes = uploaded

    @property
    def case_ids(self):
        return self._data["case_ids"]

    @property
    def material_ids(self):
        return self._data["material_ids"]

    def to_radial_v1(self):
        """Expose the retained fields and ordered labels."""
        return dict(self._data)

    def case(self, case_id):
        """Bind one case for a detector observation without copying its fields."""
        if case_id not in self.case_ids:
            raise ValueError(f"Unknown radial case {case_id!r}.")
        index = self.case_ids.index(case_id)
        selected = shallow_copy(self)
        selected._data = dict(self._data, case_ids=(case_id,))
        for name in _FIELDS + _MOMENTS:
            field = self._data.get(name)
            if field is not None and (name != "r_nm" or field.ndim == 2):
                selected._data[name] = field[index:index+1]
        return selected
