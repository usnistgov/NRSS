"""Native first-Born scattering from a spherical radial material profile."""

from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy as shallow_copy, deepcopy
from dataclasses import dataclass
from math import cos, isfinite, pi, sin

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


def _euler_order(specification, materials):
    if not isinstance(specification, Mapping) or set(specification) - {"theta", "psi", "S", "material_ids"}:
        raise ValueError("euler_order requires theta and S, with optional psi and material_ids.")
    try:
        theta, psi, order = (float(specification[name]) if name != "psi"
                             else float(specification.get(name, 0.))
                             for name in ("theta", "psi", "S"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("euler_order requires scalar theta, psi and S.") from error
    if not (isfinite(theta) and isfinite(psi) and isfinite(order) and -.5 <= order <= 1.):
        raise ValueError("Euler angles must be finite and S must lie in [-0.5, 1].")
    selected = _labels({"material_ids": specification.get("material_ids", materials)}, "material_ids")
    if not set(selected) <= set(materials):
        raise ValueError("euler_order material_ids must identify materials in the radial profile.")
    return dict(theta=theta, psi=psi, S=order, material_ids=selected)


def _radial_order(specification, materials):
    if not isinstance(specification, Mapping) or set(specification) != {"theta_r", "S", "material_ids"}:
        raise ValueError("radial_order requires theta_r, S and explicit material_ids.")
    try:
        theta, order = float(specification["theta_r"]), float(specification["S"])
    except (TypeError, ValueError) as error:
        raise ValueError("radial_order requires scalar theta_r and S.") from error
    if not (0 <= theta <= pi/2 and 0 <= order <= 1):
        raise ValueError("theta_r must be in [0, pi/2] and local S must lie in [0, 1].")
    selected = _labels(specification, "material_ids")
    if not set(selected) <= set(materials):
        raise ValueError("radial_order material_ids must identify materials in the radial profile.")
    return dict(theta_r=theta, S=order, material_ids=selected)


def _local_moment(specification):
    legendre = (3 * cos(specification["theta_r"])**2 - 1) / 2
    return specification["S"] * (0. if abs(legendre) <= np.finfo(float).eps else legendre)


@dataclass
class _ProfileState:
    data: dict
    fixed_cases: tuple
    event: object = None
    revision: int = 0
    valid: bool = True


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
    fixed = data.get("euler_order")
    local = data.get("radial_order")
    if fixed is not None and local is not None and set(fixed["material_ids"]) & set(local["material_ids"]):
        raise ValueError("Fixed Euler order and local radial order require disjoint materials.")
    fixed_occupancy = None
    for specification, name in ((fixed, "Fixed Euler order"), (local, "Local radial order")):
        if specification is not None:
            selected = [data["material_ids"].index(label) for label in specification["material_ids"]]
            occupied = phi[:, selected] > 0
            checks.append((f"{name} and nonzero occupied Qrr cannot describe the same material.",
                           ~((order[:, selected] != 0) & occupied).any()))
            if specification is fixed and fixed["S"]:
                fixed_occupancy = (core[:, selected] > 0).any(axis=1)
                if phi.shape[-1] > 1:
                    fixed_occupancy |= occupied.any(axis=(1, 2))
            if specification is local:
                if phi.shape[-1] < 2:
                    raise ValueError("Local radial order requires an occupied shell interval.")
                checks.append(("Local radial order requires occupied shell knots for every selected material.",
                               occupied.any(axis=(0, 2)).all()))
                if _local_moment(local):
                    checks.append(("Local radial order requires an isotropic occupied origin.",
                                   ((flat_radii[:, :1] > 0) | ~occupied[:, :, 0]).all()))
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
    if fixed_occupancy is not None:
        valid = xp.concatenate((valid, fixed_occupancy))
    if xp is not np:
        valid = valid.get()
    for (message, _), good in zip(checks, valid[:len(checks)], strict=True):
        if not good:
            raise ValueError(message)
    return tuple(label for label, live in zip(data["case_ids"], valid[len(checks):]) if live)


class RadialMorphology:
    """Concentric radial material profile with an explicitly declared exterior.

    The first radius bounds the core. The material-derived shell
    susceptibilities are linear between knots. The exterior starts beyond the
    final knot. One positive knot denotes a homogeneous core with no shell.
    """

    @classmethod
    def from_radial_v1(cls, payload, *, optics=None, copy=False, config=None,
                       backend_options=None, stream=None, producer_event=None,
                       euler_order=None, radial_order=None):
        """Retain float64 radial fields on their device, or copy them explicitly.

        Optional `euler_order` applies one specimen-fixed optic axis to selected
        materials in the core and shell. Give `theta` and optionally `psi` in
        radians, and a scalar `S` in [-0.5, 1]. With psi=0 the axis lies in XZ.
        `material_ids` defaults to all materials. The exterior stays isotropic.
        Optional `radial_order` gives selected shell materials a local cone
        angle `theta_r` from the radius in [0, pi/2] and ordered fraction `S`
        in [0, 1]. Supply explicit `material_ids`. The lossless exchange uses
        radial-morph/2 and can be restored through this constructor.
        """
        owner = None
        if not isinstance(payload, Mapping):
            owner = payload
            export = getattr(owner, "to_radial_profile", None)
            payload = owner.to_radial_v1() if export is None else export()
        schema = payload.get("schema")
        if schema not in ("radial-morph/1", "radial-morph/2"):
            raise ValueError("Expected schema='radial-morph/1' or 'radial-morph/2'.")
        if schema == "radial-morph/2":
            if "radial_order" not in payload or radial_order is not None:
                raise ValueError("radial-morph/2 requires its own radial_order specification.")
            radial_order = payload["radial_order"]
            if radial_order is None:
                raise ValueError("radial-morph/2 requires a local radial order specification.")
        elif "radial_order" in payload:
            raise ValueError("Use radial-morph/2 to exchange local radial order.")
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
        obj._optics_event = None
        obj._identity_cache = None
        obj._optics = None
        obj._copy_bytes = 0
        obj._optics_upload_bytes = 0
        obj._config = deepcopy(dict(config or {}))
        obj._backend_options = deepcopy(dict(backend_options or {}))
        obj._data = {"schema": "radial-morph/1", "radius_units": "nm",
                     "case_ids": _labels(payload, "case_ids"),
                     "material_ids": _labels(payload, "material_ids"), "density_mode": density}
        if density == "relative_density":
            obj._data["density_to_susceptibility"] = "linear"
        if euler_order is None:
            euler_order = payload.get("euler_order")
        if euler_order is not None:
            obj._data["euler_order"] = _euler_order(euler_order, obj.material_ids)
        if radial_order is not None:
            obj._data["schema"] = "radial-morph/2"
            obj._data["radial_order"] = _radial_order(radial_order, obj.material_ids)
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
            fixed_cases = _validate(obj._data, xp)
            obj._state = _ProfileState(obj._data, fixed_cases, active.record() if active is not None else None)
            if optics is not None:
                obj.bind_optics(optics, stream=active)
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

    def _require_valid(self):
        if not self._state.valid:
            raise ValueError("Radial fields are invalid. Correct the fields and call mark_modified().")

    def wait_on(self, stream):
        """Order a CUDA consumer after the validated fields and calibration."""
        self._require_valid()
        for event in (self._state.event, self._optics_event):
            if event is not None:
                self._stream(stream)
                self._wait_event(stream, event)

    def mark_modified(self, *, stream=None):
        """Validate all shared radial fields after edits on the producer stream."""
        self._state.valid = False
        with self._stream(stream) as active:
            if active is not None and self._state.event is not None:
                self._wait_event(active, self._state.event)
            fixed_cases = _validate(self._state.data, self._xp)
            if active is not None:
                self._state.event = active.record()
        self._state.fixed_cases = fixed_cases
        self._state.revision += 1
        self._state.valid = True

    def bind_optics(self, tables, *, stream=None):
        """Replace the calibrated material-index tables for subsequent captures."""
        self._require_valid()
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
                self._optics_event = active.record()
        self._identity_cache = None
        self._optics = tuple(prepared)
        self._optics_upload_bytes = uploaded

    @property
    def case_ids(self):
        return self._data["case_ids"]

    @property
    def material_ids(self):
        return self._data["material_ids"]

    def to_radial_v1(self):
        """Expose a version 1 profile with its original field references."""
        if self._data["schema"] != "radial-morph/1":
            raise ValueError("Use to_radial_profile() for a lossless export of local radial order.")
        return self.to_radial_profile()

    def to_radial_profile(self):
        """Expose the versioned profile with retained fields and ordered labels."""
        self._require_valid()
        data = dict(self._data)
        for name in ("euler_order", "radial_order"):
            if name in data:
                data[name] = dict(data[name])
        return data

    def case(self, case_id):
        """Bind one case for a detector observation without copying its fields."""
        self._require_valid()
        if case_id not in self.case_ids:
            raise ValueError(f"Unknown radial case {case_id!r}.")
        index = self.case_ids.index(case_id)
        selected = shallow_copy(self)
        selected._identity_cache = None
        selected._data = dict(self._data, case_ids=(case_id,))
        for name in _FIELDS + _MOMENTS:
            field = self._data.get(name)
            if field is not None and (name != "r_nm" or field.ndim == 2):
                selected._data[name] = field[index:index+1]
        return selected

    @property
    def _uses_fixed_euler(self):
        return any(label in self._state.fixed_cases for label in self.case_ids)

    @property
    def _fixed_axis(self):
        if not self._uses_fixed_euler:
            return None
        specification = self._data["euler_order"]
        theta, psi = specification["theta"], specification["psi"]
        director = self._xp.asarray((sin(theta)*cos(psi), sin(theta)*sin(psi), cos(theta)))
        return (3 * director[:, None] * director - self._xp.eye(3)) / 2

    PhysSize = None
    RotMask = False

    @property
    def backend_options(self):
        return {"chi_convention": "centered", **deepcopy(self._backend_options)}

    def _backend_provenance(self, **geometry):
        from ._morphology_hdf5 import json_record

        return {"nrss_source": self._data["schema"], "case_id": self.case_ids[0],
                "units": "nm^2", "profile_origin": "radial_profile_center",
                "nrss_metadata": json_record(geometry)}

    def _prepare_radial_response(self, host, *, factors, max_bytes, annuli):
        from ._radial_observation import capture
        from ._structure_response import PreparedResponse

        self._require_valid()
        if annuli is not None:
            from ._structure_annuli import prepare

            return prepare(self, host, self._xp, annuli, max_bytes, factors=factors)
        source = capture(self, host, max_bytes=max_bytes, factors=factors)
        return PreparedResponse.from_source(source, host)

    def run(self, *, factor=None, max_bytes=256 * 2**20, return_xarray=True):
        """Observe a selected radial case or an explicit finite packing."""
        from . import structure
        from ._radial_observation import capture

        packing = structure.unity() if factor is None else structure._decode(factor)
        source = capture(self, "exterior", max_bytes=max_bytes, factors=(packing,),
                         packed=packing.kind != "unity", fingerprint=False)
        result = source.result(packing)
        return result.to_xarray() if return_xarray else result

    def release_runtime(self):
        """Release working observation state while retaining the radial profile."""
        # Observations use local workspace and their results own all delivered data.
        return None

    def _columns(self, energy_eV):
        self._require_valid()
        xp = self._xp
        if self._optics is None:
            raise ValueError("Bind calibrated optics before evaluating a radial tensor.")
        if hasattr(energy_eV, "__cuda_array_interface__") and (
            xp is np or energy_eV.device.id != self._device
        ):
            raise ValueError("Requested energies are on a different device.")
        energies = xp.atleast_1d(xp.asarray(energy_eV, dtype=xp.float64))
        if energies.ndim != 1 or not energies.size or not bool((xp.isfinite(energies) & (energies > 0)).all()):
            raise ValueError("energy_eV requires positive finite values.")
        for calibrated, _, _ in self._optics:
            if not bool(((energies >= calibrated[0]) & (energies <= calibrated[-1])).all()):
                raise ValueError("energy_eV is outside the common optics calibration.")
        extraordinary = xp.stack([xp.interp(energies, e, ne) for e, ne, _ in self._optics], axis=1)
        ordinary = xp.stack([xp.interp(energies, e, no) for e, _, no in self._optics], axis=1)
        mean = (extraordinary + 2 * ordinary) / 3
        split = extraordinary - ordinary
        isotropic = (mean - 1) * (mean + 1)
        phi, order, core, exterior = (self._data[name] for name in ("phi", "Qrr", "core_phi", "exterior_phi"))
        scalar = xp.einsum("bmr,em->ber", phi - exterior[..., None], isotropic)
        scalar += xp.einsum("bmr,em->ber", phi * xp.maximum(order, -2 * order), (2 / 9) * split**2)
        angular = xp.einsum("bmr,em->ber", phi * order, (2 / 3) * split * (extraordinary + ordinary))
        core_scalar = (core - exterior) @ isotropic.T
        local = self._data.get("radial_order")
        if local is not None and local["S"]:
            ids = [self.material_ids.index(label) for label in local["material_ids"]]
            local_split = split[:, ids]
            trace = local["S"] * (2/9) * local_split**2
            coefficient = _local_moment(local) * (2/3) * local_split * (extraordinary + ordinary)[:, ids]
            scalar += xp.einsum("bmr,em->ber", phi[:, ids], trace)
            angular += xp.einsum("bmr,em->ber", phi[:, ids], coefficient)
        if not self._uses_fixed_euler:
            return core_scalar, scalar, angular, None
        specification = self._data["euler_order"]
        ids = [self.material_ids.index(label) for label in specification["material_ids"]]
        S = specification["S"]
        trace = max(S, -2*S) * (2/9) * split[:, ids]**2
        order_column = S * (2/3) * split[:, ids] * (extraordinary + ordinary)[:, ids]
        core_scalar += core[:, ids] @ trace.T
        scalar += xp.einsum("bmr,em->ber", phi[:, ids], trace)
        return (core_scalar, scalar, angular,
                (core[:, ids] @ order_column.T, xp.einsum("bmr,em->ber", phi[:, ids], order_column)))

    def _tensor_geometry(self, vectors):
        xp = self._xp
        if hasattr(vectors, "__cuda_array_interface__") and (xp is np or vectors.device.id != self._device):
            raise ValueError("Requested q vectors are on a different device.")
        q = xp.asarray(vectors, dtype=xp.float64)
        if q.ndim != 2 or q.shape[1] != 3 or not bool(xp.isfinite(q).all()):
            raise ValueError("q_xyz_nm_inv must be a finite signed [N, 3] array in inverse nanometres.")
        magnitude = xp.linalg.norm(q, axis=1)
        if not bool(xp.isfinite(magnitude).all()):
            raise ValueError("Requested q magnitude exceeds float64 range.")
        direction = q / xp.where(magnitude > 0, magnitude, 1.)[:, None]
        return xp.unique(magnitude, return_inverse=True), direction

    def form_tensor(self, *, q_xyz_nm_inv, energy_eV, max_bytes=128 * 2**20, stream=None):
        """Evaluate complex first-Born form tensors [case, energy, q, XYZ, XYZ] in nm³."""
        from numbers import Integral

        if isinstance(max_bytes, bool) or not isinstance(max_bytes, Integral) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer.")
        xp = self._xp
        with self._stream(stream) as active:
            if active is not None:
                self.wait_on(active)
            columns = self._columns(energy_eV)
            core, _, _, fixed_columns = columns
            (magnitudes, inverse), direction = self._tensor_geometry(q_xyz_nm_inv)
            size = len(inverse)
            fixed_axis = self._fixed_axis
            components = 2 if fixed_axis is None else 3
            occupied = core.size * (9 * size + components * len(magnitudes)) * 16 + size * 128
            if occupied > max_bytes:
                raise MemoryError("Radial tensor output exceeds max_bytes. Request fewer q nodes or energies.")
            c0, c2, fixed = self._transforms(magnitudes, *columns, max_bytes - occupied)
            identity = xp.eye(3)
            axis = (3 * direction[:, :, None] * direction[:, None, :] - identity) / 2
            result = c2[..., inverse, None, None] * axis
            if fixed_columns is not None:
                for i in range(3):
                    for j in range(3):
                        result[..., i, j] += fixed[..., inverse] * fixed_axis[i, j]
            for i in range(3):
                result[..., i, i] += c0[..., inverse]
            return result

    def _transforms(self, q, core, scalar, angular, fixed, scratch):
        """Integrate each unique magnitude over separately resolved knot intervals."""
        from math import isfinite

        xp = self._xp
        radii = xp.broadcast_to(self._data["r_nm"], (len(core), scalar.shape[-1]))
        c0 = xp.empty((*core.shape, len(q)), dtype=xp.complex128)
        c2 = xp.empty_like(c0)
        c_fixed = None if fixed is None else xp.empty_like(c0)
        if not len(q):
            return c0, c2, c_fixed
        rule = xp.asarray(_GAUSS_NODES)
        weights = xp.asarray(_GAUSS_WEIGHTS)
        m = float(q[-1])
        for i, r in enumerate(radii):
            if not isfinite(m * float(r[-1])):
                raise ValueError("q times radius exceeds float64 range.")
            if r.size == 1:
                c0[i] = 4 * np.pi * core[i, :, None] * float(r[0])**3 * _j1_over_z(r[0] * q, xp)
                c2[i] = 0.
                if fixed is not None:
                    c_fixed[i] = 4 * np.pi * fixed[0][i, :, None] * float(r[0])**3 * _j1_over_z(r[0] * q, xp)
                continue
            width = xp.diff(r)
            subdivisions = xp.ceil(width * (m / 8))
            if float(subdivisions.sum()) > scratch // (16 * 128):
                raise MemoryError("Radial interval resolution exceeds max_bytes. Use fewer or smaller q queries.")
            subdivisions = xp.maximum(subdivisions.astype(xp.int64), 1)
            total = int(subdivisions.sum())
            points = total * len(rule)
            workspace = scratch - points * (32 + (32 if fixed is None else 48) * core.shape[1]) - total * 40
            bytes_per_q = 128 * points + 96 * core.shape[1]
            count = min(1024, workspace // bytes_per_q)
            if count < 1:
                raise MemoryError("Radial quadrature needs a larger max_bytes or fewer knots.")
            interval = xp.repeat(xp.arange(len(width)), subdivisions)
            first = xp.repeat(xp.cumsum(subdivisions) - subdivisions, subdivisions)
            portion = (xp.arange(total)[:, None] - first[:, None] + rule) / subdivisions[interval, None]
            evaluation = r[interval, None] + width[interval, None] * portion
            measure = evaluation**2 * (width[interval, None] / subdivisions[interval, None]) * weights
            coefficients = []
            columns = (scalar[i], angular[i])
            if fixed is not None:
                columns += (fixed[1][i],)
            for column in columns:
                delta = xp.diff(column, axis=-1)
                value = column[:, interval, None] + delta[:, interval, None] * portion
                coefficients.append((value * measure).reshape(core.shape[1], -1))
            radius = evaluation.ravel()
            for start in range(0, len(q), count):
                span = slice(start, start + count)
                values = q[span]
                argument = radius[:, None] * values
                j0, j2 = _spherical_bessel(argument, xp)
                c0[i, :, span] = 4 * np.pi * (
                    coefficients[0] @ j0 + core[i, :, None] * r[0]**3 * _j1_over_z(r[0] * values, xp)
                )
                c2[i, :, span] = -4 * np.pi * (coefficients[1] @ j2)
                if fixed is not None:
                    c_fixed[i, :, span] = 4 * np.pi * (
                        coefficients[2] @ j0 + fixed[0][i, :, None] * r[0]**3 * _j1_over_z(r[0] * values, xp)
                    )
        return c0, c2, c_fixed


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(16)
_GAUSS_NODES = (_GAUSS_NODES + 1) / 2
_GAUSS_WEIGHTS /= 2


def _spherical_bessel(z, xp):
    small = abs(z) < .35
    x = xp.where(small, 1., z)
    x2 = x * x
    sinc = xp.sin(x) / x
    y = xp.where(small, z, 0.)**2
    j0 = 1 + y * (-1/6 + y * (1/120 + y * (-1/5040 + y * (1/362880 - y/39916800))))
    j2 = y * (1/15 + y * (-1/210 + y * (1/7560 + y * (-1/498960 + y/51891840))))
    return xp.where(small, j0, sinc), xp.where(small, j2, (3/x2 - 1)*sinc - 3*xp.cos(x)/x2)


def _j1_over_z(z, xp):
    small = abs(z) < .35
    x = xp.where(small, 1., z)
    y = xp.where(small, z, 0.)**2
    series = 1/3 + y * (-1/30 + y * (1/840 + y * (-1/45360 + y * (1/3991680 - y/518918400))))
    return xp.where(small, series, (xp.sin(x)/x - xp.cos(x)) / x**2)
