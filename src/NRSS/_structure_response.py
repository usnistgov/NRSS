"""Owned same-node structure-factor snapshots."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import h5py
import numpy as np
import xarray as xr

from ._morphology_hdf5 import json_record, to_host
from . import structure
from .backends._cupy_q_window import RadialQWindow
from .backends._cupy_reduction import _ReducedResultPlan, reduce_integrated_chunk_for_layout, remap_polar_chunk
from .backends._cupy_structure import _weighted
from .backends.cupy_rsoxs import CupyRsoxsBackendRuntime


_VERSION = 1
_PAYLOAD = ("q", "shape", "target_map", "chi", "target_live", "target_omega", "n_angles", "ring_rho", "ring_q", "reasons")
_POINT_PAYLOAD = "fixed_ray_power_or_three_powder_terms"
_ANNULAR_PAYLOAD = "transverse_annulus_optical_harmonics"


def _checksum(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def _freeze(values):
    return {key: (np.array(to_host(value), copy=True) if isinstance(value, np.ndarray)
                  or hasattr(value, "__cuda_array_interface__") else value)
            for key, value in values.items()}


def _morphology_hash(morph):
    digest = hashlib.sha256(morph._backend_provenance()["nrss_metadata"].encode())
    fields = []
    for _, material in sorted(morph.materials.items()):
        for name in ("Vfrac", "S", "theta", "psi"):
            value = getattr(material, name)
            if isinstance(value, np.ndarray) or hasattr(value, "__cuda_array_interface__"):
                fields.append(("", value))
        if material.Q is not None:
            fields.extend(sorted(material.Q.named_arrays().items()))

    def update(checksums):
        for (name, _), checksum in zip(fields, checksums, strict=True):
            digest.update(name.encode())
            digest.update(checksum.encode())

    arrays = [value for _, value in fields]
    # Parallel hashing only walks already-contiguous host fields. Non-contiguous
    # views and device fields retain the existing one-at-a-time staging.
    if (all(isinstance(value, np.ndarray) and value.flags.c_contiguous for value in arrays)
            and sum(value.nbytes >= 8 * 2**20 for value in arrays) >= 2):
        with ThreadPoolExecutor(max_workers=2) as pool:
            update(pool.map(_checksum, arrays))
    else:
        update(_checksum(to_host(value)) for value in arrays)
    return digest.hexdigest()


def _put(group, mapping):
    scalars = {}
    for name, value in mapping.items():
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "bifuc":
                raise ValueError(f"Cannot save response array {name} with dtype {value.dtype}.")
            ds = group.create_dataset(name, data=value, chunks=True if value.ndim else None)
            ds.attrs["sha256"] = _checksum(value)
        else:
            scalars[name] = value
    text = json_record(scalars)
    group.attrs["metadata"] = text
    group.attrs["metadata_sha256"] = hashlib.sha256(text.encode()).hexdigest()


def _read(group, allowance):
    text = group.attrs["metadata"]
    if hashlib.sha256(text.encode()).hexdigest() != group.attrs["metadata_sha256"]:
        raise ValueError(f"Response metadata checksum mismatch in {group.name}.")
    data = json.loads(text)
    for name in group:
        if not isinstance(group.get(name, getlink=True), h5py.HardLink):
            raise ValueError("Structure response requires self-contained datasets.")
        ds = group[name]
        if not isinstance(ds, h5py.Dataset) or ds.dtype.kind not in "bifuc" or ds.is_virtual or ds.external:
            raise ValueError(f"Invalid response array {ds.name}.")
        size = math.prod(ds.shape)*ds.dtype.itemsize
        allowance[0] -= size
        if allowance[0] < 0:
            raise ValueError("Saved response exceeds max_bytes. Increase the explicitly allocated memory budget.")
        arr = ds[()]
        if _checksum(arr) != ds.attrs["sha256"]:
            raise ValueError(f"Response checksum mismatch for {ds.name}.")
        data[name] = arr
    return data


def _require_recoverable_support(meta, banks, plan, window):
    if meta.get("measurement_support_version") == 2:
        return
    if plan is not None:
        if window is not None and (plan.device_q_bounds is not None or window.device_mask is not None):
            raise ValueError("Reprepare this response to establish the native donors of the capped reduction.")
        if plan.device_q_bounds is not None:
            # Uncapped archives captured the full native axes. Use their
            # recorded interpolation plan to remove unused donors at replay.
            donors = RadialQWindow.plan(plan, math.inf, np, active=True)
            for energy, bank in zip(dict.fromkeys(meta["energies"]), banks, strict=True):
                shape = tuple(bank["shape"])
                if donors.source_q_count > shape[-1]:
                    raise ValueError("Reprepare this response to recover missing native donors.")
                mask = np.zeros(shape[-1], dtype=bool)
                mask[:donors.source_q_count] = donors.native_support[meta["energies"].index(energy)]
                unused = ~np.broadcast_to(mask, shape).ravel()
                if bank["n_angles"]:
                    bank["target_live"][unused] = False
                else:
                    bank["power"][unused] = np.nan
        return
    geometry = meta["attrs"].get("ray_geometry", {})
    if isinstance(geometry, str):
        try:
            geometry = json.loads(geometry)
        except json.JSONDecodeError:
            return
    if not isinstance(geometry, dict):
        return
    panel = geometry.get("detector", {})
    beam = geometry.get("beam", {})
    if panel.get("kind") != "physical" or "k_in" not in beam:
        return
    fields = ("shape_yx", "pitch_xy", "center_px_xy", "center_mm_lab", "u_lab", "v_lab", "normal_lab", "pointing")
    if not set(fields) <= panel.keys():
        raise ValueError("Reprepare this response to establish its calibrated direct-beam geometry.")
    from ._detector_geometry import DetectorGeometry

    detector = DetectorGeometry(
        panel["kind"], tuple(panel["shape_yx"]), panel["pitch_xy"], panel["center_px_xy"],
        panel["center_mm_lab"], panel["u_lab"], panel["v_lab"], panel["normal_lab"],
        SimpleNamespace(k_in=beam["k_in"]), False, panel["pointing"],
    )
    pixel = detector.forward_pixel()
    if pixel is None:
        return
    for bank in banks:
        if bank["n_angles"]:
            accepted = bank["target_live"].reshape(bank["shape"])[..., pixel[0], pixel[1]]
        else:
            accepted = np.isfinite(bank["power"].reshape(bank["shape"])[..., pixel[0], pixel[1]])
        if np.any(accepted):
            raise ValueError("Reprepare this response to exclude its recorded calibrated direct beam.")


class PreparedResponse:
    def __init__(self, meta, payloads, coordinate_data, plan=None, window=None):
        self._meta = meta
        self._payloads = payloads
        self._coords = coordinate_data
        self._plan = plan
        self._window = window

    @classmethod
    def from_source(cls, source, host):
        morph = source.morphology
        template = source.result(structure.unity()).to_xarray()
        coordinates = {name: (tuple(coord.dims), coord.values.copy(), dict(coord.attrs))
                       for name, coord in template.coords.items()}
        plan = source.output.reduction_plan
        dims = tuple(template.dims) if isinstance(template, xr.DataArray) else tuple(
            next(iter(template.data_vars.values())).dims,
        )
        identity = source.source_metadata
        if identity is None:
            identity = dict(origin="occupied_voxel_center", source_sha256=_morphology_hash(morph),
                            pitch_nm=float(morph.PhysSize), shape_zyx=tuple(morph.NumZYX))
        meta = dict(version=_VERSION, energies=source.energies, dims=dims, attrs=dict(template.attrs),
                    variables=list(template.data_vars) if isinstance(template, xr.Dataset) else [],
                    partial=bool(morph.RotMask), host=host, precision="float64 measurement power",
                    sampling=deepcopy(source.sampling), padding=source.padding, payload=_POINT_PAYLOAD,
                    measurement_support_version=2,
                    **identity)
        plan = None if plan is None else _ReducedResultPlan(**_freeze(vars(plan)))
        window = source.output.radial_window
        window = None if window is None else RadialQWindow(**_freeze(vars(window)))
        banks = []
        for e in dict.fromkeys(source.energies):
            fields = {name: getattr(source.grid[e], name) for name in _PAYLOAD}
            fields["power"] = source.powers[e]
            banks.append(_freeze(fields))
        return cls(meta, banks, coordinates, plan, window)

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._payloads = None
        self._coords = None
        self._plan = None
        self._window = None

    def _live(self):
        if self._payloads is None:
            raise RuntimeError("This structure response is closed.")

    def describe(self):
        self._live()
        nbytes = sum(v.nbytes for bank in self._payloads for v in bank.values() if isinstance(v, np.ndarray))
        if self._meta["payload"] == _ANNULAR_PAYLOAD:
            return dict(deepcopy(self._meta),retained_bytes=nbytes,replay_morphology_ffts=0,
                        replay_optical_projections=0,measurement="smooth transverse annulus harmonics")
        return dict(deepcopy(self._meta), retained_bytes=nbytes, replay_morphology_ffts=0, replay_optical_projections=0,
                    measurement="fixed physical point nodes with recorded support")

    def _require_fixed_nodes(self, *, energies, q_xyz_nm_inv, source_sha256):
        """Reject using a fixed-node bank for another physical request."""
        self._live()
        if self._meta["payload"] != _POINT_PAYLOAD:
            raise ValueError("This check requires a fixed-node response.")
        if source_sha256 != self._meta["source_sha256"]:
            raise ValueError("The response was prepared for another source.")
        if tuple(energies) != tuple(self._meta["energies"]):
            raise ValueError("The response was prepared for another energy sequence.")
        if len(q_xyz_nm_inv) != len(self._payloads) or any(
            not np.array_equal(q, bank["q"])
            for q, bank in zip(q_xyz_nm_inv, self._payloads, strict=True)
        ):
            raise ValueError("The response lacks the requested signed specimen-frame nodes.")

    def _replay_module(self, replay, *, split=False):
        if replay == "cpu":
            return np
        if replay == "cupy" and (split or self._meta["payload"] == _ANNULAR_PAYLOAD):
            from .backends.cupy_rsoxs import require_cupy_modules

            return require_cupy_modules()[0]
        raise ValueError("Use replay='cpu', or replay='cupy' with annuli or explicit positional sampling.")

    def apply(self, factor, *, replay="cpu", positional_samples=None, resolution="unchecked", max_bytes=256*2**20):
        """Apply a packing on the captured nodes or on an explicit finer angular grid."""
        if positional_samples is not None:
            return self._split(positional_samples, replay, resolution, max_bytes).apply(factor)
        if resolution != "unchecked":
            raise ValueError("A split resolution check requires positional_samples.")
        self._live()
        factor = structure._decode(factor)
        xp = self._replay_module(replay)
        if self._meta["payload"] == _ANNULAR_PAYLOAD:
            from ._structure_annuli import iter_apply

            return next(iter_apply(self._meta,self._payloads,(factor,),xp=xp))
        runtime = CupyRsoxsBackendRuntime()
        keys = tuple(dict.fromkeys(self._meta["energies"]))
        banks = dict(zip(keys, self._payloads, strict=True))
        panels = []
        for i, e in enumerate(self._meta["energies"]):
            bank = banks[e]
            panel = _weighted(np, SimpleNamespace(**bank), bank["power"], factor, partial=self._meta["partial"])
            if self._plan is not None:
                integrated = remap_polar_chunk(runtime, panel[None], i, self._plan, np)
                result = reduce_integrated_chunk_for_layout(runtime, integrated, reduction_plan=self._plan, cp=np)
                panel = (self._window.select(result, i, np) if self._window else result)[0]
            panels.append(panel)
        result = np.stack(panels)
        attrs = deepcopy(self._meta["attrs"])
        attrs["structure_factor"] = json_record(factor.record())
        coords = {name: xr.Variable(dims, data.copy(), attrs=deepcopy(metadata))
                  for name, (dims, data, metadata) in self._coords.items()}
        dims = self._meta["dims"]
        if self._meta["variables"]:
            data = {name: (dims, result[:, i]) for i, name in enumerate(self._meta["variables"])}
            return xr.Dataset(data, coords=coords, attrs=attrs)
        return xr.DataArray(result, dims=dims, coords=coords, attrs=attrs)

    def _split(self, count, replay, resolution, max_bytes):
        from ._structure_spin_trial import SpinReplay

        return SpinReplay(self, count=count, resolution=resolution, max_bytes=max_bytes,
                          xp=self._replay_module(replay, split=True))

    def iter_apply(self, factors, *, replay="cpu", positional_samples=None, resolution="unchecked",
                   max_bytes=256*2**20):
        """Yield independent results in input order using bounded batches."""
        if positional_samples is not None:
            split = self._split(positional_samples, replay, resolution, max_bytes)
            for factor in factors:
                yield factor, split.apply(factor)
            return
        if resolution != "unchecked":
            raise ValueError("A split resolution check requires positional_samples.")
        self._live()
        xp = self._replay_module(replay)
        if self._meta["payload"] == _ANNULAR_PAYLOAD:
            from ._structure_annuli import iter_apply
            from itertools import islice

            items = iter(factors)
            while batch := tuple(islice(items,64)):
                decoded = tuple(structure._decode(factor) for factor in batch)
                yield from zip(batch,iter_apply(self._meta,self._payloads,decoded,xp=xp),strict=True)
            return
        for factor in factors:
            yield factor, self.apply(factor)

    def save(self, path):
        self._live()
        path = Path(path)
        fd, name = tempfile.mkstemp(prefix=".nrss-response-", dir=path.parent)
        os.close(fd)
        try:
            with h5py.File(name, "w") as file:
                _put(file.create_group("identity"), self._meta)
                payload = file.create_group("payload")
                for i, bank in enumerate(self._payloads):
                    _put(payload.create_group(str(i)), bank)
                coords = file.create_group("coordinates")
                for key, (dims, data, metadata) in self._coords.items():
                    _put(coords.create_group(key), dict(dims=dims, values=data, attrs=metadata))
                if self._plan is not None:
                    _put(file.create_group("reduction"), vars(self._plan))
                if self._window is not None:
                    _put(file.create_group("selection"), vars(self._window))
                file.flush()
            os.link(name, path)
        finally:
            os.unlink(name)

    @classmethod
    def load(cls, path, *, max_bytes):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, (int, np.integer)) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer.")
        allowance = [max_bytes]
        with h5py.File(path, "r") as file:
            meta = _read(file["identity"], allowance)
            if (meta.get("version") != _VERSION or meta.get("origin") not in ("occupied_voxel_center", "radial_profile_center")
                    or meta.get("payload") not in (_POINT_PAYLOAD,_ANNULAR_PAYLOAD)):
                raise ValueError("Unsupported structure response version, origin or payload.")
            number = len(set(meta["energies"]))
            if set(file["payload"]) != {str(i) for i in range(number)}:
                raise ValueError("Structure response energy payload is incomplete.")
            banks = [_read(file["payload"][str(i)], allowance) for i in range(number)]
            coords = {}
            for name in file["coordinates"]:
                value = _read(file["coordinates"][name], allowance)
                coords[name] = (value["dims"], value["values"], value["attrs"])
            plan = _ReducedResultPlan(**_read(file["reduction"], allowance)) if "reduction" in file else None
            window = RadialQWindow(**_read(file["selection"], allowance)) if "selection" in file else None
        if meta["payload"] == _ANNULAR_PAYLOAD:
            from ._structure_annuli import validate_banks

            validate_banks(meta,banks)
            meta["max_bytes"] = min(meta["max_bytes"],max_bytes)
            return cls(meta,banks,coords)
        if "sampling" not in meta:
            attrs = meta["attrs"]
            ray_geometry = attrs.get("ray_geometry")
            if isinstance(ray_geometry, str):
                try:
                    ray_geometry = json.loads(ray_geometry)
                except json.JSONDecodeError:
                    ray_geometry = None
            has_geometry_label = isinstance(ray_geometry, dict) and "finite_sampling" in ray_geometry
            if "finite_sampling" in attrs or has_geometry_label:
                meta["legacy_recorded_sampling"] = {
                    "result": attrs.get("finite_sampling"),
                    "ray_geometry": ray_geometry.get("finite_sampling") if has_geometry_label else None,
                }
                meta["sampling"] = {"method": "legacy_unverified"}
                attrs["finite_sampling"] = "legacy_unverified"
                attrs["finite_provenance"] = json_record(meta["sampling"])
                if has_geometry_label:
                    ray_geometry["finite_sampling"] = "legacy_unverified"
                    attrs["ray_geometry"] = json_record(ray_geometry)
        for bank in banks:
            if (bank["q"].ndim != 2 or bank["q"].shape[1] != 3 or bank["power"].shape[-1] != len(bank["q"])
                    or not np.isfinite(bank["q"]).all()):
                raise ValueError("Invalid response node or power shape.")
        _require_recoverable_support(meta, banks, plan, window)
        return cls(meta, banks, coords, plan, window)
