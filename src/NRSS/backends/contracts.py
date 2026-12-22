from __future__ import annotations

from numbers import Real
from typing import Any, Mapping

import numpy as np


class BackendOptionError(ValueError):
    """Raised when backend options are invalid for the selected backend."""


def normalize_virtual_pad_material(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise BackendOptionError("virtual_pad_material must be None or an integer material ID.")
    return int(value)


def normalize_virtual_3d_pad_shape(value):
    if isinstance(value, (int, np.integer)):
        value = (value,) * 3
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1
        for count in value
    ):
        raise BackendOptionError("virtual_3d_pad_to must be a positive integer or three positive integers in ZYX order.")
    return tuple(int(count) for count in value)


class ResidentModeError(ValueError):
    """Raised when resident_mode is invalid for the selected backend."""


_BACKEND_ARRAY_CONTRACTS = {
    "cyrsoxs": {
        "default_resident_mode": "host",
        "supported_resident_modes": ("host",),
        "resident_modes": {
            "host": {
                "namespace": "numpy",
                "device": "cpu",
            },
        },
        "runtime_namespace": "numpy",
        "runtime_device": "cpu",
        "default_dtype": "float32",
        "supported_dtypes": ("float32",),
        "supported_backend_options": ("dtype",),
        "default_mixed_precision_mode": None,
        "supported_mixed_precision_modes": (None,),
        "runtime_compute_dtype": "float32",
        "runtime_complex_dtype": "complex64",
    },
    "cupy-rsoxs": {
        "default_resident_mode": "host",
        "supported_resident_modes": ("host", "device"),
        "resident_modes": {
            "host": {
                "namespace": "numpy",
                "device": "cpu",
            },
            "device": {
                "namespace": "cupy",
                "device": "gpu",
            },
        },
        "runtime_namespace": "cupy",
        "runtime_device": "gpu",
        "default_dtype": "float32",
        "supported_dtypes": ("float32",),
        "default_execution_path": "tensor_coeff",
        "supported_execution_paths": ("tensor_coeff",),
        "default_mixed_precision_mode": None,
        "supported_mixed_precision_modes": (None,),
        "default_z_collapse_mode": None,
        "supported_z_collapse_modes": (None,),
        "supported_kernel_preload_stages": ("off", "a1", "a2"),
        "default_direct_isotropic_mode": None,
        "supported_direct_isotropic_modes": (None,),
        "default_energy_progress_bar": True,
        "default_result_residency": "host",
        "default_result_chunk_size": 1,
        "default_result_layout": "detector",
        "default_result_q_grid_mode": "intersection",
        "default_total_chi_wedge_deg": 90.0,
        "supported_rawkernel_backends": (
            "auto",
            "nvcc",
            "nvrtc",
        ),
        "supported_result_residencies": (
            "host",
            "device",
        ),
        "supported_result_layouts": (
            "detector",
            "integrated",
            "i_only",
            "i_para_i_perp",
            "i_a",
        ),
        "supported_result_q_grid_modes": (
            "intersection",
            "union",
        ),
        "supported_backend_options": (
            "execution_path",
            "energy_basis_mode",
            "fourier_order",
            "chi_convention",
            "rotation_convention",
            "projection_convention",
            "k_in",
            "polarization",
            "polarization_angle_deg",
            "detector",
            "sample_rotation_axis",
            "sample_rotation_angles",
            "interpolation",
            "depth_sampling",
            "structure_factor",
            "structure_host",
            "structure_annuli",
            "structure_sampling",
            "structure_positional_samples",
            "structure_resolution",
            "powder",
            "powder_axis",
            "powder_normal",
            "powder_azimuth_samples",
            "powder_sphere_order",
            "powder_shell_step_nm_inv",
            "virtual_z_pad_to",
            "virtual_3d_pad_to",
            "virtual_z_method",
            "virtual_pad_material",
            "mixed_precision_mode",
            "z_collapse_mode",
            "kernel_preload_stage",
            "igor_shift_backend",
            "direct_polarization_backend",
            "direct_isotropic_mode",
            "energy_progress_bar",
            "result_residency",
            "result_chunk_size",
            "result_layout",
            "result_q_grid_mode",
            "q_max",
            "total_chi_wedge_deg",
        ),
        "runtime_compute_dtype": "float32",
        "runtime_complex_dtype": "complex64",
    },
}


def _backend_contract_spec(backend_name: str) -> dict[str, Any]:
    try:
        return _BACKEND_ARRAY_CONTRACTS[backend_name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported backend contract lookup for {backend_name!r}."
        ) from exc


def normalize_dtype_name(dtype: Any) -> str:
    try:
        return np.dtype(dtype).name
    except TypeError as exc:
        raise BackendOptionError(
            f"Unsupported backend dtype option {dtype!r}."
        ) from exc


def normalize_mixed_precision_mode_name(mode: Any) -> str | None:
    if mode is None:
        return None

    cleaned = str(mode).strip().lower()
    aliases = {
        "": None,
        "none": None,
        "off": None,
        "default": None,
        "reduced-morphology-bit-depth": "reduced_morphology_bit_depth",
    }
    return aliases.get(cleaned, cleaned)


def normalize_z_collapse_mode_name(mode: Any) -> str | None:
    if mode is None:
        return None

    cleaned = str(mode).strip().lower()
    aliases = {
        "": None,
        "none": None,
        "off": None,
        "default": None,
    }
    return aliases.get(cleaned, cleaned)


def normalize_kernel_preload_stage_name(stage: Any) -> str:
    if stage is None:
        return "off"

    cleaned = str(stage).strip().lower()
    aliases = {
        "": "off",
        "none": "off",
        "default": "off",
        "constructor": "a1",
        "prepare": "a1",
        "staging": "a2",
    }
    return aliases.get(cleaned, cleaned)


def normalize_rawkernel_backend_name(backend: Any) -> str:
    if backend is None:
        return "nvrtc"

    cleaned = str(backend).strip().lower()
    aliases = {
        "": "nvrtc",
        "default": "nvrtc",
    }
    return aliases.get(cleaned, cleaned)


def normalize_direct_isotropic_mode_name(mode: Any) -> str | None:
    if mode is None:
        return None

    cleaned = str(mode).strip().lower()
    aliases = {
        "": None,
        "none": None,
        "off": None,
        "default": None,
        "cached-base": "cached_base",
    }
    return aliases.get(cleaned, cleaned)


def normalize_energy_progress_bar_name(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False

    cleaned = str(value).strip().lower()
    aliases = {
        "": False,
        "0": False,
        "1": True,
        "default": False,
        "false": False,
        "none": False,
        "no": False,
        "off": False,
        "on": True,
        "true": True,
        "yes": True,
    }
    if cleaned not in aliases:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' does not support energy_progress_bar="
            f"{value!r}. Supported values: True, False, 'on', 'off'."
        )
    return aliases[cleaned]


def normalize_result_residency_name(value: Any) -> str:
    if value is None:
        return "host"

    cleaned = str(value).strip().lower()
    aliases = {
        "": "host",
        "cpu": "host",
        "default": "host",
        "gpu": "device",
    }
    return aliases.get(cleaned, cleaned)


def normalize_result_chunk_size(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"", "auto", "default", "none", "off"}:
            return None
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' result_chunk_size must be a positive integer "
            "or one of: auto, default, none, off."
        ) from exc
    if normalized <= 0:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' result_chunk_size must be a positive integer."
        )
    return normalized


def normalize_result_layout_name(value: Any) -> str:
    if value is None:
        return "detector"

    cleaned = str(value).strip().lower()
    aliases = {
        "": "detector",
        "default": "detector",
        "raw": "detector",
        "scattering": "detector",
        "detector": "detector",
        "integrated": "integrated",
        "reduced": "integrated",
        "polar": "integrated",
        "i-only": "i_only",
        "i_only": "i_only",
        "i": "i_only",
        "i-para-i-perp": "i_para_i_perp",
        "i_para_i_perp": "i_para_i_perp",
        "ipara_iperp": "i_para_i_perp",
        "i-and-a": "i_a",
        "i_a": "i_a",
        "ia": "i_a",
    }
    return aliases.get(cleaned, cleaned)


def normalize_result_q_grid_mode_name(value: Any) -> str:
    if value is None:
        return "intersection"

    cleaned = str(value).strip().lower()
    aliases = {
        "": "intersection",
        "default": "intersection",
        "overlap": "intersection",
        "intersection": "intersection",
        "full": "union",
        "union": "union",
    }
    return aliases.get(cleaned, cleaned)


def normalize_q_max(value: Any) -> float | None:
    if value is None:
        return None
    message = "Backend 'cupy-rsoxs' q_max must be a finite nonnegative real in inverse nm."
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise BackendOptionError(message)
    try:
        limit = float(value)
    except OverflowError as exc:
        raise BackendOptionError(message) from exc
    if not np.isfinite(limit) or limit < 0:
        raise BackendOptionError(message)
    return limit


def normalize_total_chi_wedge_deg(value: Any) -> float:
    if value is None:
        return 90.0
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' total_chi_wedge_deg must be a finite float in (0, 180]."
        ) from exc
    if not np.isfinite(normalized) or normalized <= 0.0 or normalized > 180.0:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' total_chi_wedge_deg must be a finite float in (0, 180]."
        )
    return normalized


def normalize_resident_mode(
    backend_name: str,
    resident_mode: str | None = None,
) -> str:
    spec = _backend_contract_spec(backend_name)
    if resident_mode is None:
        return spec["default_resident_mode"]

    normalized = str(resident_mode).strip().lower()
    aliases = {
        "cpu": "host",
        "gpu": "device",
    }
    normalized = aliases.get(normalized, normalized)

    if normalized not in spec["supported_resident_modes"]:
        raise ResidentModeError(
            f"Unsupported resident_mode {resident_mode!r} for backend {backend_name!r}. "
            f"Supported resident modes: {', '.join(spec['supported_resident_modes'])}."
        )
    return normalized


def normalize_backend_options(
    backend_name: str,
    backend_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from .registry import warn_redirect

    spec = _backend_contract_spec(backend_name)
    options = {} if backend_options is None else dict(backend_options)

    if backend_name == "cupy-rsoxs" and "dtype" in options:
        raise BackendOptionError(
            "Backend 'cupy-rsoxs' does not expose a generic dtype option. "
            "Remove backend_options['dtype'] to use float32."
        )

    unknown = sorted(set(options) - set(spec["supported_backend_options"]))
    if unknown:
        raise BackendOptionError(
            f"Unsupported backend option(s) for {backend_name!r}: {', '.join(unknown)}. "
            f"Supported options are: {', '.join(spec['supported_backend_options'])}."
        )

    normalized_options = {}
    if "dtype" in spec["supported_backend_options"]:
        normalized_dtype = normalize_dtype_name(options.get("dtype", spec["default_dtype"]))
        if normalized_dtype not in spec["supported_dtypes"]:
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support dtype {normalized_dtype!r}. "
                f"Supported dtypes: {', '.join(spec['supported_dtypes'])}."
            )
        normalized_options["dtype"] = normalized_dtype

    if "execution_path" in spec["supported_backend_options"]:
        execution_path = str(
            options.get("execution_path", spec["default_execution_path"])
        ).strip().lower()
        aliases = {
            "default": spec["default_execution_path"],
            "tensor": "tensor_coeff",
            "direct": "direct_polarization",
            "cupy_tensor_coeff": "tensor_coeff",
            "cupy_direct_polarization": "direct_polarization",
        }
        execution_path = aliases.get(execution_path, execution_path)
        if execution_path == "direct_polarization":
            warn_redirect("execution_path", repr(execution_path), "'tensor_coeff'")
            execution_path = "tensor_coeff"
        if execution_path not in spec["supported_execution_paths"]:
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support execution_path {execution_path!r}. "
                "Supported execution paths: "
                f"{', '.join(spec['supported_execution_paths'])}."
            )
        normalized_options["execution_path"] = execution_path
    if "fourier_order" in spec["supported_backend_options"]:
        order = options.get("fourier_order", "physical")
        if order not in ("physical", "legacy_igor"):
            raise BackendOptionError("fourier_order must be 'physical' or 'legacy_igor'.")
        normalized_options["fourier_order"] = order
    if "chi_convention" in spec["supported_backend_options"]:
        default_chi = "legacy_igor" if normalized_options["fourier_order"] == "legacy_igor" else "centered"
        chi = options.get("chi_convention", default_chi)
        if chi not in ("centered", "legacy_igor"):
            raise BackendOptionError("chi_convention must be 'centered' or 'legacy_igor'.")
        normalized_options["chi_convention"] = chi
    if "rotation_convention" in spec["supported_backend_options"]:
        default_rotation = "legacy_pixel" if normalized_options["fourier_order"] == "legacy_igor" else "reciprocal"
        rotation = options.get("rotation_convention", default_rotation)
        if rotation not in ("reciprocal", "legacy_pixel"):
            raise BackendOptionError("rotation_convention must be 'reciprocal' or 'legacy_pixel'.")
        normalized_options["rotation_convention"] = rotation
    if "projection_convention" in spec["supported_backend_options"]:
        default_projection = (
            "legacy_endpoint" if normalized_options["fourier_order"] == "legacy_igor" else "physical"
        )
        projection = options.get("projection_convention", default_projection)
        if projection not in ("physical", "legacy_endpoint"):
            raise BackendOptionError("projection_convention must be 'physical' or 'legacy_endpoint'.")
        normalized_options["projection_convention"] = projection
    if "energy_basis_mode" in options:
        mode = options["energy_basis_mode"]
        if mode not in (None, "auto", "compact_c2c", "compact_r2c", "direct_r2c"):
            raise BackendOptionError(
                "energy_basis_mode must be None, 'auto', 'compact_c2c', 'compact_r2c', or 'direct_r2c'."
            )
        if mode not in ("auto", "compact_r2c"):
            warn_redirect("energy_basis_mode", repr(mode), "'compact_r2c'")
        normalized_options["energy_basis_mode"] = "compact_r2c"
    if "virtual_z_pad_to" in options:
        depth = options["virtual_z_pad_to"]
        if isinstance(depth, (bool, np.bool_)) or not isinstance(depth, (int, np.integer)) or depth < 1:
            raise BackendOptionError("virtual_z_pad_to must be a positive integer.")
        normalized_options["virtual_z_pad_to"] = int(depth)
    if "virtual_3d_pad_to" in options:
        if "virtual_z_pad_to" in options:
            raise BackendOptionError("virtual_z_pad_to and virtual_3d_pad_to are mutually exclusive.")
        if "virtual_z_method" in options:
            raise BackendOptionError("virtual_z_method cannot be used with virtual_3d_pad_to.")
        normalized_options["virtual_3d_pad_to"] = normalize_virtual_3d_pad_shape(options["virtual_3d_pad_to"])
    if "virtual_z_method" in options:
        method = options["virtual_z_method"]
        if "virtual_z_pad_to" not in options or method not in ("sum", "residues"):
            raise BackendOptionError("virtual_z_method requires virtual_z_pad_to and must be 'sum' or 'residues'.")
        normalized_options["virtual_z_method"] = method
    if "virtual_pad_material" in options:
        material_id = normalize_virtual_pad_material(options["virtual_pad_material"])
        if material_id is not None and not ({"virtual_z_pad_to", "virtual_3d_pad_to"} & options.keys()):
            raise BackendOptionError("virtual_pad_material requires virtual_z_pad_to or virtual_3d_pad_to.")
        normalized_options["virtual_pad_material"] = material_id
    if "mixed_precision_mode" in spec["supported_backend_options"]:
        mixed_precision_mode = normalize_mixed_precision_mode_name(
            options.get("mixed_precision_mode", spec["default_mixed_precision_mode"])
        )
        if mixed_precision_mode == "reduced_morphology_bit_depth":
            warn_redirect("mixed_precision_mode", repr(mixed_precision_mode), "None")
            mixed_precision_mode = None
        if mixed_precision_mode not in spec["supported_mixed_precision_modes"]:
            supported_modes = tuple(
                "None" if mode is None else mode
                for mode in spec["supported_mixed_precision_modes"]
            )
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support mixed_precision_mode "
                f"{mixed_precision_mode!r}. Supported modes: {', '.join(supported_modes)}."
            )
        normalized_options["mixed_precision_mode"] = mixed_precision_mode
    if "z_collapse_mode" in spec["supported_backend_options"]:
        z_collapse_mode = normalize_z_collapse_mode_name(
            options.get("z_collapse_mode", spec.get("default_z_collapse_mode"))
        )
        if z_collapse_mode == "mean":
            warn_redirect("z_collapse_mode", repr(z_collapse_mode), "None")
            z_collapse_mode = None
        if z_collapse_mode not in spec.get("supported_z_collapse_modes", (None,)):
            supported_modes = tuple(
                "None" if mode is None else mode
                for mode in spec.get("supported_z_collapse_modes", (None,))
            )
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support z_collapse_mode "
                f"{z_collapse_mode!r}. Supported modes: {', '.join(supported_modes)}."
            )
        normalized_options["z_collapse_mode"] = z_collapse_mode

    if "kernel_preload_stage" in spec["supported_backend_options"]:
        stage = normalize_kernel_preload_stage_name(options.get("kernel_preload_stage", "off"))
        if stage not in spec["supported_kernel_preload_stages"]:
            raise BackendOptionError(
                f"Unknown kernel_preload_stage {stage!r}. Use 'off'."
            )
        if stage != "off":
            warn_redirect("kernel_preload_stage", repr(stage), "'off'")
        normalized_options["kernel_preload_stage"] = "off"

    for option_name in ("igor_shift_backend", "direct_polarization_backend"):
        if option_name not in options:
            continue
        compiler = normalize_rawkernel_backend_name(options[option_name])
        if compiler not in spec["supported_rawkernel_backends"]:
            raise BackendOptionError(
                f"Unrecognized {option_name}={compiler!r}."
            )
        warn_redirect(option_name, repr(compiler), "the compact solver's automatic kernel selection")

    if "direct_isotropic_mode" in spec["supported_backend_options"]:
        direct_isotropic_mode = normalize_direct_isotropic_mode_name(
            options.get("direct_isotropic_mode", spec.get("default_direct_isotropic_mode"))
        )
        if direct_isotropic_mode == "cached_base":
            warn_redirect("direct_isotropic_mode", repr(direct_isotropic_mode), "None")
            direct_isotropic_mode = None
        if direct_isotropic_mode not in spec.get("supported_direct_isotropic_modes", (None,)):
            supported_modes = tuple(
                "None" if mode is None else mode
                for mode in spec.get("supported_direct_isotropic_modes", (None,))
            )
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support direct_isotropic_mode "
                f"{direct_isotropic_mode!r}. Supported modes: {', '.join(supported_modes)}."
            )
        normalized_options["direct_isotropic_mode"] = direct_isotropic_mode

    if "energy_progress_bar" in spec["supported_backend_options"]:
        normalized_options["energy_progress_bar"] = normalize_energy_progress_bar_name(
            options.get("energy_progress_bar", spec.get("default_energy_progress_bar", False))
        )

    if "result_residency" in spec["supported_backend_options"]:
        result_residency = normalize_result_residency_name(
            options.get("result_residency", spec.get("default_result_residency", "host"))
        )
        if result_residency not in spec.get("supported_result_residencies", ("host",)):
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support result_residency "
                f"{result_residency!r}. Supported values: "
                f"{', '.join(spec.get('supported_result_residencies', ('host',)))}."
            )
        normalized_options["result_residency"] = result_residency

    if "result_chunk_size" in spec["supported_backend_options"]:
        default_chunk = (2 if options.get("depth_sampling") == "continuous"
                         else int(spec.get("default_result_chunk_size", 1)))
        result_chunk_size = normalize_result_chunk_size(options.get("result_chunk_size", default_chunk))
        if result_chunk_size is None:
            result_chunk_size = default_chunk
        normalized_options["result_chunk_size"] = result_chunk_size

    if "result_layout" in spec["supported_backend_options"]:
        result_layout = normalize_result_layout_name(
            options.get("result_layout", spec.get("default_result_layout", "detector"))
        )
        if result_layout not in spec.get("supported_result_layouts", ("detector",)):
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support result_layout "
                f"{result_layout!r}. Supported values: "
                f"{', '.join(spec.get('supported_result_layouts', ('detector',)))}."
            )
        normalized_options["result_layout"] = result_layout

    if "result_q_grid_mode" in spec["supported_backend_options"]:
        result_q_grid_mode = normalize_result_q_grid_mode_name(
            options.get(
                "result_q_grid_mode",
                spec.get("default_result_q_grid_mode", "intersection"),
            )
        )
        if result_q_grid_mode not in spec.get(
            "supported_result_q_grid_modes", ("intersection",)
        ):
            raise BackendOptionError(
                f"Backend {backend_name!r} does not support result_q_grid_mode "
                f"{result_q_grid_mode!r}. Supported values: "
                f"{', '.join(spec.get('supported_result_q_grid_modes', ('intersection',)))}."
            )
        if result_q_grid_mode != "intersection" and normalized_options.get(
            "result_layout"
        ) == "detector":
            raise BackendOptionError(
                "Backend 'cupy-rsoxs' result_q_grid_mode='union' requires a reduced "
                "result_layout; choose integrated, i_only, i_para_i_perp, or i_a."
            )
        normalized_options["result_q_grid_mode"] = result_q_grid_mode

    if "q_max" in options:
        normalized_options["q_max"] = normalize_q_max(options["q_max"])

    if "powder" in options:
        powder = options["powder"]
        if powder not in ("none", "2d", "3d"):
            raise BackendOptionError("powder must be 'none', '2d', or '3d'.")
        normalized_options["powder"] = powder
    if {"powder_axis", "powder_azimuth_samples", "powder_normal"} & options.keys():
        if options.get("powder") != "2d":
            raise BackendOptionError("Powder axis, normal and azimuth options require powder='2d'.")
        axis = options.get("powder_axis", "beam")
        if axis not in ("beam", "sample_normal"):
            raise BackendOptionError("powder_axis must be 'beam' or 'sample_normal'.")
        normalized_options["powder_axis"] = axis
        if "powder_normal" in options:
            from .._beam import unit_vector

            if axis != "sample_normal":
                raise BackendOptionError("powder_normal requires powder_axis='sample_normal'.")
            try:
                normalized_options["powder_normal"] = unit_vector(options["powder_normal"], "powder_normal")
            except ValueError as exc:
                raise BackendOptionError(str(exc)) from exc
        if "powder_azimuth_samples" in options:
            nodes = options["powder_azimuth_samples"]
            if isinstance(nodes, (bool, np.bool_)) or not isinstance(nodes, (int, np.integer)) or nodes < 5:
                raise BackendOptionError("powder_azimuth_samples must be an integer of at least five.")
            normalized_options["powder_azimuth_samples"] = int(nodes)

    if {"powder_sphere_order", "powder_shell_step_nm_inv"} & options.keys():
        if options.get("powder") != "3d":
            raise BackendOptionError("Powder sphere and shell options require powder='3d'.")
        if "powder_sphere_order" in options:
            order = options["powder_sphere_order"]
            if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 2:
                raise BackendOptionError("powder_sphere_order must be an integer of at least two.")
            normalized_options["powder_sphere_order"] = int(order)
        if "powder_shell_step_nm_inv" in options:
            try:
                step = normalize_q_max(options["powder_shell_step_nm_inv"])
                if step is None or step == 0:
                    raise ValueError
            except ValueError:
                raise BackendOptionError("powder_shell_step_nm_inv must be positive and finite.") from None
            normalized_options["powder_shell_step_nm_inv"] = step

    if "total_chi_wedge_deg" in spec["supported_backend_options"]:
        normalized_options["total_chi_wedge_deg"] = normalize_total_chi_wedge_deg(
            options.get("total_chi_wedge_deg", spec.get("default_total_chi_wedge_deg", 90.0))
        )

    geometry_keys = {"k_in", "polarization", "polarization_angle_deg", "detector", "interpolation"}
    if geometry_keys.intersection(options):
        from .._beam import BeamFrame, DEFAULT_DIRECTION, unit_vector
        from .._detector_geometry import normalize_detector

        try:
            if "k_in" in options or "polarization" in options:
                beam = BeamFrame.build(options.get("k_in", DEFAULT_DIRECTION), options.get("polarization"))
                if "k_in" in options:
                    normalized_options["k_in"] = beam.k_in
                if "polarization" in options:
                    normalized_options["polarization"] = unit_vector(options["polarization"], "polarization")
            if "polarization_angle_deg" in options:
                angle = float(options["polarization_angle_deg"])
                if not np.isfinite(angle):
                    raise ValueError("polarization_angle_deg must be finite.")
                normalized_options["polarization_angle_deg"] = angle
            if "detector" in options:
                detector = options["detector"]
                if isinstance(detector, Mapping) and detector.get("kind") == "fourier_section":
                    from ..observations import normalize_fourier_section

                    detector = normalize_fourier_section(detector)
                else:
                    detector = normalize_detector(detector)
                normalized_options["detector"] = detector
            if "interpolation" in options:
                method = options["interpolation"]
                if method not in ("nearest", "linear_intensity", "linear_amplitude"):
                    raise ValueError("interpolation must be 'nearest', 'linear_intensity' or 'linear_amplitude'.")
                normalized_options["interpolation"] = method
        except (TypeError, ValueError, OverflowError) as exc:
            raise BackendOptionError(str(exc)) from exc

    pose_keys = {"sample_rotation_axis", "sample_rotation_angles"}
    if pose_keys & options.keys():
        from .._beam import unit_vector

        if not pose_keys <= options.keys():
            raise BackendOptionError("Provide both sample_rotation_axis and sample_rotation_angles.")
        if normalized_options.get("result_layout") != "detector" or options.get("powder", "none") != "none":
            raise BackendOptionError("A pose scan requires result_layout='detector' and powder='none'.")
        if normalized_options.get("fourier_order") != "physical":
            raise BackendOptionError("A pose scan requires fourier_order='physical'.")
        try:
            axis = unit_vector(options["sample_rotation_axis"], "sample_rotation_axis")
            angles = np.asarray(options["sample_rotation_angles"], dtype=np.float64)
            if angles.ndim != 1 or not angles.size or not np.isfinite(angles).all():
                raise ValueError("sample_rotation_angles must be a nonempty 1D sequence of finite degrees.")
        except (TypeError, ValueError, OverflowError) as exc:
            raise BackendOptionError(str(exc)) from exc
        normalized_options.update(sample_rotation_axis=axis, sample_rotation_angles=tuple(angles.tolist()))
    if normalized_options.get("detector", {}).get("kind") == "fourier_section":
        if options.keys() & {"k_in", "polarization", "polarization_angle_deg", *pose_keys}:
            raise BackendOptionError("A Fourier section is in specimen coordinates and cannot take ray or pose options.")
        if (normalized_options.get("result_layout") != "detector"
                or normalized_options.get("fourier_order") != "physical"
                or options.get("powder", "none") != "none"):
            raise BackendOptionError("A Fourier section requires the detector layout, physical order and no powder.")
        if normalized_options.get("interpolation", "linear_amplitude") != "linear_amplitude":
            raise BackendOptionError("A Fourier section requires registered linear_amplitude interpolation.")
        if normalized_options.get("virtual_pad_material") is not None:
            raise BackendOptionError("A Fourier section currently supports vacuum padding.")
        normalized_options["interpolation"] = "linear_amplitude"
    if "depth_sampling" in options:
        if options["depth_sampling"] != "continuous":
            raise BackendOptionError("depth_sampling must be 'continuous' when specified.")
        if (normalized_options.get("fourier_order") != "physical"
                or normalized_options.get("projection_convention") != "physical"
                or normalized_options.get("result_layout") != "detector"
                or normalized_options.get("powder", "none") != "none"
                or normalized_options.get("q_max") is not None
                or options.keys() & {"detector", "interpolation", "virtual_z_pad_to",
                                     "virtual_z_method", "virtual_3d_pad_to", "virtual_pad_material", *pose_keys}):
            raise BackendOptionError(
                "Continuous depth requires the native physical reciprocal detector with no explicit "
                "detector, padding, interpolation, powder, pose scan, q_max or reduced result layout."
            )
        if (normalized_options.get("k_in", (0., 0., 1.)) != (0., 0., 1.)
                or normalized_options.get("polarization", (1., 0., 0.)) != (1., 0., 0.)
                or normalized_options.get("polarization_angle_deg", 0.) != 0.):
            raise BackendOptionError("Continuous depth requires a +Z beam and +X polarization.")
        normalized_options["depth_sampling"] = "continuous"
    if "structure_factor" in options or "structure_host" in options:
        from ..structure import _normalize_options
        from ._cupy_structure_options import check_options

        selected = {key: options[key] for key in ("structure_factor", "structure_host") if key in options}
        _normalize_options(selected)
        normalized_options.update(selected)
        if selected:
            check_options(normalized_options)
    if "structure_sampling" in options:
        from ._cupy_structure_options import normalize_sampling

        if "structure_factor" not in normalized_options:
            raise BackendOptionError("structure_sampling requires an active finite structure factor.")
        normalized_options["structure_sampling"] = normalize_sampling(
            options["structure_sampling"], normalized_options, annuli="structure_annuli" in options,
        )
    if options.keys() & {"structure_positional_samples", "structure_resolution"}:
        from ._cupy_structure_options import split_options

        if "structure_factor" not in normalized_options:
            raise BackendOptionError("Split powder requires an active finite structure factor.")
        normalized_options.update({key: options[key] for key in ("structure_positional_samples", "structure_resolution")
                                   if key in options})
        split_options(normalized_options, annuli="structure_annuli" in options)
    if "structure_annuli" in options:
        from .._structure_annuli import normalize,validate_options

        if "structure_factor" not in normalized_options:
            raise BackendOptionError("structure_annuli requires an active finite structure factor.")
        normalized_options["structure_annuli"] = normalize(options["structure_annuli"])
        validate_options(normalized_options)
    return normalized_options


def _resolve_precision_contract(
    backend_name: str,
    spec: Mapping[str, Any],
    normalized_options: Mapping[str, Any],
) -> dict[str, str | None]:
    mixed_precision_mode = normalized_options.get("mixed_precision_mode")
    authoritative_dtype = spec["default_dtype"]
    runtime_dtype = spec["default_dtype"]
    if backend_name == "cupy-rsoxs" and mixed_precision_mode == "reduced_morphology_bit_depth":
        authoritative_dtype = "float16"
        runtime_dtype = "float16"

    return {
        "mixed_precision_mode": mixed_precision_mode,
        "authoritative_dtype": authoritative_dtype,
        "runtime_dtype": runtime_dtype,
        "runtime_compute_dtype": spec["runtime_compute_dtype"],
        "runtime_complex_dtype": spec["runtime_complex_dtype"],
    }


def resolve_backend_array_contract(
    backend_name: str,
    backend_options: Mapping[str, Any] | None = None,
    resident_mode: str | None = None,
) -> dict[str, Any]:
    spec = _backend_contract_spec(backend_name)
    normalized_options = normalize_backend_options(backend_name, backend_options)
    precision = _resolve_precision_contract(backend_name, spec, normalized_options)
    normalized_resident_mode = normalize_resident_mode(
        backend_name,
        resident_mode,
    )
    resident_spec = spec["resident_modes"][normalized_resident_mode]
    return {
        "namespace": resident_spec["namespace"],
        "device": resident_spec["device"],
        "resident_mode": normalized_resident_mode,
        "default_resident_mode": spec["default_resident_mode"],
        "supported_resident_modes": spec["supported_resident_modes"],
        "default_dtype": spec["default_dtype"],
        "supported_dtypes": spec["supported_dtypes"],
        "default_execution_path": spec.get("default_execution_path"),
        "supported_execution_paths": spec.get("supported_execution_paths", ()),
        "default_mixed_precision_mode": spec.get("default_mixed_precision_mode"),
        "supported_mixed_precision_modes": spec.get("supported_mixed_precision_modes", (None,)),
        "default_z_collapse_mode": spec.get("default_z_collapse_mode"),
        "supported_z_collapse_modes": spec.get("supported_z_collapse_modes", (None,)),
        "supported_backend_options": spec["supported_backend_options"],
        "dtype": precision["authoritative_dtype"],
        "authoritative_dtype": precision["authoritative_dtype"],
        "runtime_dtype": precision["runtime_dtype"],
        "runtime_compute_dtype": precision["runtime_compute_dtype"],
        "runtime_complex_dtype": precision["runtime_complex_dtype"],
        "mixed_precision_mode": precision["mixed_precision_mode"],
        "z_collapse_mode": normalized_options.get("z_collapse_mode"),
        "options": normalized_options,
    }


def resolve_backend_runtime_contract(
    backend_name: str,
    backend_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    spec = _backend_contract_spec(backend_name)
    normalized_options = normalize_backend_options(backend_name, backend_options)
    precision = _resolve_precision_contract(backend_name, spec, normalized_options)
    return {
        "namespace": spec["runtime_namespace"],
        "device": spec["runtime_device"],
        "resident_mode": "runtime-compute",
        "default_resident_mode": spec["default_resident_mode"],
        "supported_resident_modes": spec["supported_resident_modes"],
        "default_dtype": spec["default_dtype"],
        "supported_dtypes": spec["supported_dtypes"],
        "default_execution_path": spec.get("default_execution_path"),
        "supported_execution_paths": spec.get("supported_execution_paths", ()),
        "default_mixed_precision_mode": spec.get("default_mixed_precision_mode"),
        "supported_mixed_precision_modes": spec.get("supported_mixed_precision_modes", (None,)),
        "default_z_collapse_mode": spec.get("default_z_collapse_mode"),
        "supported_z_collapse_modes": spec.get("supported_z_collapse_modes", (None,)),
        "supported_backend_options": spec["supported_backend_options"],
        "dtype": precision["runtime_dtype"],
        "authoritative_dtype": precision["authoritative_dtype"],
        "runtime_dtype": precision["runtime_dtype"],
        "runtime_compute_dtype": precision["runtime_compute_dtype"],
        "runtime_complex_dtype": precision["runtime_complex_dtype"],
        "mixed_precision_mode": precision["mixed_precision_mode"],
        "z_collapse_mode": normalized_options.get("z_collapse_mode"),
        "options": normalized_options,
    }
