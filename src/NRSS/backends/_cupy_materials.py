"""Prepare CuPy views of the bound NRSS material fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrays import assess_array_for_backend_runtime, coerce_array_for_backend, inspect_array


@dataclass(frozen=True)
class _RuntimeMaterialView:
    materialID: int
    opt_constants: dict[float, list[float]]
    Vfrac: Any
    S: Any
    theta: Any
    psi: Any
    is_full_isotropic: bool
    phi_a: Any | None = None
    sx: Any | None = None
    sy: Any | None = None
    sz: Any | None = None
    q_components: dict[int, Any] | None = None
    q_convention: str | None = None
    f_A: Any | None = None
    fraction_basis: bool = False


def validate_material_metadata(morphology, shape):
    """Check borrowed and staged fields without touching their elements."""
    for material_id, material in morphology.materials.items():
        for name, field in morphology._material_array_fields(material).items():
            if field is None:
                raise ValueError(f"Material {material_id} {name} is not populated.")
            info = inspect_array(field)
            if not info["recognized"] or np.dtype(info["dtype"]).kind not in "fiub":
                raise TypeError(f"Material {material_id} {name} must be a real NumPy or CuPy array.")
            if info["shape"] != shape:
                raise ValueError(f"Material {material_id} {name} shape {info['shape']} must match NumZYX {shape}.")
        for energy in dict.fromkeys(morphology.Energies):
            validate_optical_row(material.opt_constants, energy, f"Material {material_id}")


def validate_optical_row(optics, energy, label):
    try:
        values = np.asarray(optics[energy])
    except (KeyError, TypeError, ValueError):
        values = np.empty(0)
    if values.shape != (4,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{label} needs four finite optical constants at {energy} eV.")


def is_runtime_zero_field_array(runtime, value, cp) -> bool:
    if value is None:
        return False
    info = inspect_array(value)
    namespace = info["namespace"]
    if namespace == "numpy":
        return bool(np.count_nonzero(np.asarray(value)) == 0)
    if namespace == "cupy":
        return bool(int(cp.count_nonzero(value).item()) == 0)
    raise TypeError(
        "cupy-rsoxs runtime zero-field detection requires numpy or cupy arrays, "
        f"received namespace {namespace!r}."
    )


def supports_runtime_zero_field_shortcut(runtime, morphology) -> bool:
    return runtime._execution_path(morphology) in {"tensor_coeff", "direct_polarization"}


def uses_host_reusable_precompute(runtime, morphology) -> bool:
    if str(getattr(morphology, "resident_mode", "")) != "host":
        return False
    if runtime._execution_path(morphology) not in {"tensor_coeff", "direct_polarization"}:
        return False
    runtime_dtype = str(morphology._runtime_compute_contract.get("runtime_dtype", "float32"))
    return runtime_dtype == "float32"


def material_is_runtime_zero_field(runtime, morphology, material, cp) -> bool:
    if not runtime._supports_runtime_zero_field_shortcut(morphology):
        return False
    if morphology._material_is_explicit_isotropic(material):
        return False
    return all(
        runtime._is_runtime_zero_field_array(getattr(material, field_name), cp)
        for field_name in ("S", "theta", "psi")
    )


def stage_runtime_field(
    runtime,
    value,
    *,
    field_name: str,
    material_id: int,
    runtime_contract,
    staging_reports: list[Any],
):
    plan = assess_array_for_backend_runtime(
        value,
        backend_name=runtime.name,
        field_name=field_name,
        material_id=material_id,
        contract=runtime_contract,
    )
    staging_reports.append(plan)
    return coerce_array_for_backend(value, plan)


def build_precomputed_runtime_fields_gpu(runtime, *, vfrac, s, theta, psi, cp) -> dict[str, Any]:
    phi_a = cp.empty_like(vfrac)
    sx = cp.empty_like(vfrac)
    sy = cp.empty_like(vfrac)
    sz = cp.empty_like(vfrac)
    total = np.uint64(vfrac.size)
    threads = 256
    blocks = (vfrac.size + threads - 1) // threads
    runtime._host_reusable_precompute_float32_kernel(cp)(
        (blocks,),
        (threads,),
        (vfrac, s, theta, psi, phi_a, sx, sy, sz, total),
    )
    return {
        "Vfrac": vfrac,
        "phi_a": phi_a,
        "sx": sx,
        "sy": sy,
        "sz": sz,
    }


def _stage_q(runtime, morphology, material_id, material, staging_reports, required_components):
    def stage(field, name):
        return runtime._stage_runtime_field(
            field, field_name=name, material_id=material_id,
            runtime_contract=morphology._runtime_compute_contract, staging_reports=staging_reports,
        )

    q = material.Q
    # The compact solver uses xx, xy, xz, yy, yz.
    names = ("qxx", "qxy", "qxz", "qyy", "qyz")
    fields = q.named_arrays()
    # All Q tensor rows and the population correction vanish when the
    # indices match throughout this scan. Keep only the scalar spatial row.
    birefringent = any(
        (d_par, b_par) != (d_per, b_per)
        for d_par, b_par, d_per, b_per in (material.opt_constants[e] for e in morphology.Energies)
    )
    components = {}
    if birefringent:
        requested = tuple(i for i in required_components if i < len(names))
        staging = tuple(dict.fromkeys((*requested, 0, 3))) if 5 in required_components else requested
        packed = {i: stage(fields[names[i]], names[i]) for i in staging}
        components = {i: (packed[0], packed[3]) if i == 5 else packed[i] for i in required_components}
    f = q.f_A if birefringent and q.optical_convention == "population" else None
    if "f_A" in fields and f is not None:
        f = stage(f, "f_A")
    # A spatial f needs a transform. A scalar f only needs a separate row
    # when the exterior belongs to this material and has f=0.
    separate_fraction = f is not None and (
        not np.isscalar(f) or (f != 0 and morphology.backend_options.get("virtual_pad_material") == material_id)
    )
    return _RuntimeMaterialView(
        material_id, material.opt_constants, stage(material.Vfrac, "Vfrac"),
        None, None, None, False, q_components=components,
        q_convention=q.optical_convention, f_A=f, fraction_basis=separate_fraction,
    )


def runtime_material_views(runtime, morphology, cp, required_components=None):
    runtime_contract = morphology._runtime_compute_contract
    staging_reports = []
    runtime_materials = []
    use_host_reusables = runtime._uses_host_reusable_precompute(morphology)
    for material_id, material in morphology.materials.items():
        if material.Q is not None:
            if required_components is None:
                required_components = runtime._angle_family_plan(morphology).required_nt_components
            runtime_materials.append(_stage_q(
                runtime, morphology, material_id, material, staging_reports, required_components,
            ))
            continue
        is_full_isotropic = morphology._material_is_explicit_isotropic(material) or (
            runtime._material_is_runtime_zero_field(morphology, material, cp)
        )
        staged_fields = {
            "Vfrac": None,
            "S": None,
            "theta": None,
            "psi": None,
            "phi_a": None,
            "sx": None,
            "sy": None,
            "sz": None,
        }
        if is_full_isotropic:
            staged_fields["Vfrac"] = runtime._stage_runtime_field(
                material.Vfrac,
                field_name="Vfrac",
                material_id=material_id,
                runtime_contract=runtime_contract,
                staging_reports=staging_reports,
            )
        elif use_host_reusables:
            staged_fields["Vfrac"] = runtime._stage_runtime_field(
                material.Vfrac,
                field_name="Vfrac",
                material_id=material_id,
                runtime_contract=runtime_contract,
                staging_reports=staging_reports,
            )
            raw_s = runtime._stage_runtime_field(
                material.S,
                field_name="S",
                material_id=material_id,
                runtime_contract=runtime_contract,
                staging_reports=staging_reports,
            )
            raw_theta = runtime._stage_runtime_field(
                material.theta,
                field_name="theta",
                material_id=material_id,
                runtime_contract=runtime_contract,
                staging_reports=staging_reports,
            )
            raw_psi = runtime._stage_runtime_field(
                material.psi,
                field_name="psi",
                material_id=material_id,
                runtime_contract=runtime_contract,
                staging_reports=staging_reports,
            )
            precomputed = runtime._build_precomputed_runtime_fields_gpu(
                vfrac=staged_fields["Vfrac"],
                s=raw_s,
                theta=raw_theta,
                psi=raw_psi,
                cp=cp,
            )
            staged_fields.update(precomputed)
            del raw_s, raw_theta, raw_psi
        else:
            for field_name in ("Vfrac", "S", "theta", "psi"):
                staged_fields[field_name] = runtime._stage_runtime_field(
                    getattr(material, field_name),
                    field_name=field_name,
                    material_id=material_id,
                    runtime_contract=runtime_contract,
                    staging_reports=staging_reports,
                )

        runtime_materials.append(
            _RuntimeMaterialView(
                materialID=material_id,
                opt_constants=material.opt_constants,
                Vfrac=staged_fields["Vfrac"],
                S=staged_fields["S"],
                theta=staged_fields["theta"],
                psi=staged_fields["psi"],
                is_full_isotropic=is_full_isotropic,
                phi_a=staged_fields["phi_a"],
                sx=staged_fields["sx"],
                sy=staged_fields["sy"],
                sz=staged_fields["sz"],
            )
        )

    morphology.last_runtime_staging_report = staging_reports
    return tuple(runtime_materials)
