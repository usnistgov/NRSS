"""Versioned NRSS additions to the historical morphology HDF5 layout."""

import hashlib
import json

import numpy as np

from .qfield import QField


Q_GROUP = "Morphology_Parameters/NRSS_Q"
OPTICS_GROUP = "Morphology_Parameters/NRSS_Optics"
OBSERVATIONS_GROUP = "Morphology_Parameters/NRSS_Observations"
METADATA_ATTR = "nrss_metadata"
SCHEMA_VERSION = 1
_OPTION_RECORDS = ("backend_options_requested", "backend_options_effective")
_STRUCTURE_ARRAYS = {"xyz_nm": (2, "nm"), "q_nm_inv": (1, "nm^-1"), "values": (1, "1")}


def json_record(value):
    def array_value(item):
        if isinstance(item, (np.ndarray, np.generic)):
            return item.tolist()
        raise TypeError(f"Cannot serialize {type(item).__name__} in NRSS metadata.")

    return json.dumps(value, default=array_value, sort_keys=True, separators=(",", ":"))


def optical_table(opt_constants):
    if opt_constants is None:
        return None
    return np.asarray(
        [[energy, *values] for energy, values in opt_constants.items()], dtype="<f8",
    ).reshape(-1, 5)


def optical_table_id(table):
    return hashlib.sha256(table.tobytes()).hexdigest() if table is not None else None


def to_host(arr):
    return arr.get() if hasattr(arr, "__cuda_array_interface__") else arr


def _store_observation_vectors(f, metadata):
    records = dict(metadata)
    for key in _OPTION_RECORDS:
        if key not in records:
            continue
        options = records[key] = dict(records[key])
        vectors = [(options, "sample_rotation_angles")]
        detector = options.get("detector") or {}
        if detector.get("kind") == "fourier_section":
            section = options["detector"] = dict(detector)
            vectors.extend((section, axis) for axis in ("qx", "qy", "qz", "qu", "qv"))
        for record, name in vectors:
            values = np.asarray(record.get(name))
            if values.ndim == 1 and values.size > 256:
                path = f"{OBSERVATIONS_GROUP}/{key}/{name}"
                ds = f.create_dataset(path, data=values, dtype="<f8")
                ds.attrs["units"] = "degree" if name == "sample_rotation_angles" else "nm^-1"
                record[name] = {"dataset": path}
        if options.get("structure_factor"):
            factor = options["structure_factor"] = dict(options["structure_factor"])
            for name, (ndim, units) in _STRUCTURE_ARRAYS.items():
                values = np.asarray(factor.get(name), dtype="<f8")
                if values.ndim == ndim and values.size > 256:
                    path = f"{OBSERVATIONS_GROUP}/{key}/structure_{name}"
                    ds = f.create_dataset(path, data=values)
                    ds.attrs["units"] = units
                    factor[name] = {"dataset": path, "sha256": optical_table_id(values)}
    return records


def write_extensions(f, q_materials, metadata, optics):
    if q_materials:
        group = f.create_group(Q_GROUP)
        group.attrs.update(
            version=SCHEMA_VERSION, axes="ZYX", units=QField.units,
            normalization=QField.normalization, packing=",".join(QField.component_names),
        )
        for material_id, (vfrac, q) in q_materials.items():
            group_mat = group.create_group(f"Mat_{material_id}")
            group_mat.attrs["optical_convention"] = q.optical_convention
            for name, field in {"Vfrac": vfrac, **q.named_arrays()}.items():
                ds = group_mat.create_dataset(name, data=to_host(field), compression="gzip", compression_opts=9)
                for axis, label in enumerate("ZYX"):
                    ds.dims[axis].label = label
            if q.f_A is not None and np.isscalar(q.f_A):
                group_mat.create_dataset("f_A", data=q.f_A)
    if metadata is not None:
        f["Morphology_Parameters"].attrs[METADATA_ATTR] = json_record(_store_observation_vectors(f, metadata))
    for material_id, table in (optics or {}).items():
        if table is not None:
            ds = f.create_dataset(f"{OPTICS_GROUP}/Mat_{material_id}", data=table)
            ds.attrs["columns"] = "energy_eV,delta_parallel,beta_parallel,delta_perpendicular,beta_perpendicular"


def read_metadata(f):
    attrs = f["Morphology_Parameters"].attrs
    metadata = json.loads(attrs[METADATA_ATTR]) if METADATA_ATTR in attrs else {}
    if metadata and metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported NRSS morphology metadata version.")
    if OBSERVATIONS_GROUP in f:
        for key in _OPTION_RECORDS:
            group = f.get(f"{OBSERVATIONS_GROUP}/{key}")
            if group is None:
                continue
            options = metadata[key]
            for name, vector in group.items():
                if name.startswith("structure_"):
                    field = name.removeprefix("structure_")
                    factor = options.get("structure_factor", {})
                    reference = factor.get(field)
                    if (field not in _STRUCTURE_ARRAYS or not isinstance(reference, dict)
                            or reference.get("dataset") != vector.name.lstrip("/")
                            or vector.ndim != _STRUCTURE_ARRAYS[field][0]):
                        raise ValueError(f"Invalid structure factor dataset {vector.name}.")
                    values = np.asarray(vector[()], dtype="<f8")
                    if optical_table_id(values) != reference.get("sha256"):
                        raise ValueError(f"Structure factor checksum mismatch for {vector.name}.")
                    factor[field] = values.tolist()
                    continue
                record = options if name == "sample_rotation_angles" else options["detector"]
                if record.get(name) != {"dataset": vector.name.lstrip("/")} or vector.ndim != 1:
                    raise ValueError(f"Invalid observation coordinate dataset {vector.name}.")
                record[name] = vector[()].tolist()
    return metadata


def read_optics(f, material_id, expected):
    ds = f.get(f"{OPTICS_GROUP}/Mat_{material_id}")
    if ds is None:
        if expected is not None:
            raise ValueError(f"Missing optical constants for material {material_id}.")
        return None
    table = np.asarray(ds[()], dtype="<f8")
    if table.ndim != 2 or table.shape[1] != 5:
        raise ValueError(f"Invalid optical table for material {material_id}.")
    if expected is not None and optical_table_id(table) != expected:
        raise ValueError(f"Optical table checksum mismatch for material {material_id}.")
    return {float(row[0]): row[1:].tolist() for row in table}


def read_q(f, material_id):
    group = f[Q_GROUP]
    if (group.attrs.get("version") != SCHEMA_VERSION or group.attrs.get("axes") != "ZYX"
        or group.attrs.get("packing") != ",".join(QField.component_names)):
        raise ValueError("Unsupported NRSS Q schema, packing or axis order.")
    material = group[f"Mat_{material_id}"]
    return material["Vfrac"][()], QField.from_tensor(
        *(material[name][()] for name in QField.component_names),
        f_A=material["f_A"][()] if "f_A" in material else None,
        optical_convention=material.attrs["optical_convention"],
        units=group.attrs["units"], normalization=group.attrs["normalization"],
    )
