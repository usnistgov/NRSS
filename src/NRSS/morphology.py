import h5py
# import pathlib
import warnings
from . import __version__
from ._beam import use_ray_geometry
from ._morphology_hdf5 import (
    Q_GROUP, SCHEMA_VERSION, json_record, optical_table, optical_table_id,
    read_metadata, read_optics, read_q,
)
from .checkH5 import check_NumMat
from .material_contracts import SFieldMode, is_isotropic_s_field_mode
from .qfield import QField
from .reader import read_material, read_config
from .writer import write_opts, write_hdf5
from .visualizer import morphology_visualizer
from .backends import (
    assess_array_for_backend,
    coerce_array_for_backend,
    get_namespace_module,
    get_backend_info,
    inspect_array,
    normalize_backend_options,
    normalize_resident_mode,
    resolve_backend_name,
    resolve_backend_array_contract,
    resolve_backend_runtime_contract,
    to_python_bool,
)
from .backends.contracts import normalize_mixed_precision_mode_name
from .backends.registry import requested_backend_name, warn_redirect
from .backends.runtime import get_backend_runtime

import numpy as np
import copy
import json

from typing import Callable, TypeVar, ParamSpec

P = ParamSpec("P")
T = TypeVar("T")


class _LegacyInputDataProxy:
    """Backend-neutral compatibility shim for legacy ``morph.inputData`` usage."""

    _ATTRIBUTE_TO_CONFIG = {
        "windowingType": "WindowingType",
        "interpolationType": "EwaldsInterpolation",
        "referenceFrame": "ReferenceFrame",
        "rotMask": "RotMask",
    }

    def __init__(self, morphology):
        object.__setattr__(self, "_morphology", morphology)

    def __bool__(self):
        # Preserve callers' check for the former external InputData object.
        return False

    def __repr__(self):
        return (
            f"<LegacyInputDataProxy backend={self._morphology.backend!r} "
            f"NumMaterial={self._morphology.numMaterial}>"
        )

    def __getattr__(self, name):
        if name in self._ATTRIBUTE_TO_CONFIG:
            return getattr(self._morphology, self._ATTRIBUTE_TO_CONFIG[name])
        if name == "NumMaterial":
            return self._morphology.numMaterial
        raise AttributeError(
            f"{type(self).__name__!s} does not provide attribute {name!r}. "
            "The compatibility proxy exposes configuration fields."
        )

    def __setattr__(self, name, value):
        if name in self._ATTRIBUTE_TO_CONFIG:
            setattr(self._morphology, self._ATTRIBUTE_TO_CONFIG[name], value)
            return
        raise AttributeError(
            f"{type(self).__name__!s} does not support setting attribute {name!r}. "
            "The compatibility proxy exposes configuration fields."
        )

    def setCaseType(self, value):
        self._morphology.CaseType = value

    def setMorphologyType(self, value):
        self._morphology.MorphologyType = value

    def setAlgorithm(self, AlgorithmID, MaxStreams=1):
        del MaxStreams
        self._morphology.AlgorithmType = AlgorithmID

    def setEnergies(self, energies):
        self._morphology.Energies = energies

    def setERotationAngle(self, *args, **kwargs):
        if args and kwargs:
            raise TypeError("setERotationAngle accepts either positional or keyword arguments, not both.")
        if kwargs:
            try:
                start_angle = kwargs["StartAngle"]
                end_angle = kwargs["EndAngle"]
                increment_angle = kwargs["IncrementAngle"]
            except KeyError as exc:
                raise TypeError(
                    "setERotationAngle requires StartAngle, EndAngle, and IncrementAngle."
                ) from exc
        elif len(args) == 3:
            start_angle, end_angle, increment_angle = args
        else:
            raise TypeError(
                "setERotationAngle requires exactly three values: "
                "StartAngle, EndAngle, IncrementAngle."
            )
        self._morphology.EAngleRotation = [start_angle, increment_angle, end_angle]

    def setPhysSize(self, value):
        self._morphology.PhysSize = value

    def setDimensions(self, dimensions, order=None):
        if order is not None and str(order) != "ZYX":
            raise ValueError("Only ZYX morphology ordering is supported.")
        self._morphology.NumZYX = tuple(int(v) for v in dimensions)

    def validate(self):
        try:
            self._morphology.validate_all(quiet=True)
        except Exception:
            return False
        return True

    def print(self):
        print(
            "Legacy InputData compatibility proxy\n"
            f"backend = {self._morphology.backend}\n"
            f"CaseType = {self._morphology.CaseType}\n"
            f"Energies = {self._morphology.Energies}\n"
            f"EAngleRotation = {self._morphology.EAngleRotation}\n"
            f"MorphologyType = {self._morphology.MorphologyType}\n"
            f"AlgorithmType = {self._morphology.AlgorithmType}\n"
            f"WindowingType = {self._morphology.WindowingType}\n"
            f"RotMask = {self._morphology.RotMask}\n"
            f"ReferenceFrame = {self._morphology.ReferenceFrame}\n"
            f"EwaldsInterpolation = {self._morphology.EwaldsInterpolation}\n"
            f"PhysSize = {self._morphology.PhysSize}\n"
            f"NumZYX = {self._morphology.NumZYX}"
        )


def wraps(wrapper: Callable[P, T]) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    A decorator to preserve the original function's docstring.

    Args:
        wrapper: The wrapper function.

    Returns:
        A decorator that preserves the original function's docstring.
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        """
        A decorator to preserve the original function's docstring.

        Args:
            func: The original function.

        Returns:
            The original function with its original docstring.
        """
        func.__doc__ = wrapper.__doc__
        return func

    return decorator

def _validate_input_policy(policy):
    if policy not in {"coerce", "strict"}:
        raise ValueError(
            f"Unsupported NRSS input_policy {policy!r}. "
            "Supported policies are 'coerce' and 'strict'."
        )
    return policy


def _validate_output_policy(policy):
    normalized = "backend-native" if policy == "backend" else policy
    if normalized not in {"numpy", "backend-native"}:
        raise ValueError(
            f"Unsupported NRSS output_policy {policy!r}. "
            "Supported policies are 'numpy', 'backend-native', and alias 'backend'."
        )
    return normalized


def _validate_resident_mode(policy, backend_name):
    return normalize_resident_mode(backend_name, policy)


def _validate_ownership_policy(policy, backend_name):
    if policy is None:
        return "borrow" if backend_name == "cupy-rsoxs" else "copy"
    if policy not in {"copy", "borrow"}:
        raise ValueError(
            f"Unsupported NRSS ownership_policy {policy!r}. "
            "Supported policies are 'copy', 'borrow', or None."
        )
    return policy

class Morphology:
    '''
    Object used to hold the components necessary for a complete NRSS morphology
    and its backend execution contract.

    Attributes
    ----------
    input_mapping : dict
        A dictionary to handle specific configuration input types

    materials : dict
        A dictionary of Material objects

    NumZYX : tuple or list
        Number of voxels in the Z, Y, and X directions (NumZ, NumY, NumX)

    create_cy_object : bool
        Prepare backend runtime objects on construction when true.
    '''

    config_default = {'CaseType': 0, 'Energies': [270.0], 'EAngleRotation': [0.0, 1.0, 0.0],
                      'MorphologyType': 0, 'AlgorithmType': 0, 'WindowingType': 0,
                      'RotMask': 0,
                      'ReferenceFrame': 1,
                      'EwaldsInterpolation': 1}

    def __init__(self, numMaterial, materials=None, PhysSize=None,
                 config={'CaseType': 0, 'MorphologyType': 0, 'Energies': [270.0], 'EAngleRotation': [0.0, 1.0, 0.0]},
                 create_cy_object=True,
                 backend=None,
                 backend_options=None,
                 resident_mode=None,
                 input_policy='coerce',
                 output_policy='numpy',
                 ownership_policy=None):
        """
        Create a morphology and bind it to an NRSS backend.

        Parameters
        ----------
        numMaterial : int
            Number of materials in the morphology.
        materials : dict[int, Material] or None, default None
            Mapping from material ID to :class:`Material` objects. If omitted,
            empty ``Material`` placeholders are created.
        PhysSize : float or None, default None
            Physical voxel size.
        config : dict, default {"CaseType": 0, "MorphologyType": 0,
                                "Energies": [270.0],
                                "EAngleRotation": [0.0, 1.0, 0.0]}
            Simulation configuration. Missing keys are filled from
            ``Morphology.config_default``. In particular, the effective defaults
            also include ``AlgorithmType=0``, ``WindowingType=0``,
            ``RotMask=0``, ``ReferenceFrame=1``, and
            ``EwaldsInterpolation=1``.

            ``EAngleRotation`` is ordered as
            ``[StartAngle, IncrementAngle, EndAngle]``.
        create_cy_object : bool, default True
            If ``True``, prepare backend/runtime objects during construction.
        backend : {"cupy-rsoxs"} or None, default None
            Selects the CuPy compact real Fourier basis solver. Historical
            names such as ``"cyrsoxs"`` redirect with a warning.
        backend_options : mapping or None, default None
            Options are normalized during construction.

            - ``fourier_order`` takes ``"physical"`` (default), which places the
              detector at increasing z in the input array, or ``"legacy_igor"``.
            - ``chi_convention`` takes ``"centered"``, which samples each reported
              angle from positive detector qx toward positive qy. The
              historical Fourier lookup defaults to ``"legacy_igor"`` for chi.
            - ``rotation_convention`` takes ``"reciprocal"`` (default) or
              ``"legacy_pixel"`` (default with historical Fourier lookup).
            - ``powder="2d"`` averages a uniform full turn about the incident
              beam. Select a single incident field and optionally set
              ``powder_azimuth_samples`` to refine the source ring quadrature.
              The default, ``powder="none"``, uses the configured field sweep.
            - ``virtual_z_pad_to``: opt-in centered vacuum extension, given as
              the total axial transform depth in planes. Requires full-depth
              float32 compact tensor when the depth exceeds the material depth.
              For that extension, ``WindowingType=1`` applies Hann in XY only.
            - ``virtual_z_method``: ``"sum"`` (default) or ``"residues"``.
              The residue FFT requires an integer ratio of transform depth to
              occupied depth.
            - ``energy_progress_bar``: ``True`` by default.
              Multi-energy terminal progress bar for ``cupy-rsoxs``.
              Set ``backend_options={"energy_progress_bar": False}`` to opt
              out if you want the legacy no-progress behavior.
              NRSS shows the ASCII ``tqdm`` bar only when more than one energy
              is requested, ``run(stdout=True, stderr=True)`` is used, and
              stderr is attached to an interactive TTY. Any stdout or stderr
              suppression behaves the same as disabling this option.
            - ``energy_basis_mode`` takes ``"compact_r2c"`` or ``"auto"``. Both
              select the compact real Fourier basis for full-depth float32
              fields. Older execution, precision and kernel selectors are
              accepted as migration aliases with warnings.
            - ``result_residency``: ``"host"`` (default) or ``"device"``.
              Controls where the retained simulation result buffer lives after
              the run completes. ``"host"`` keeps the result contract
              NumPy-backed and uses pinned host memory plus asynchronous device
              to host copies while the energy loop is still running.
              ``"device"`` retains the final result as a CuPy array on the GPU.
              This option affects result storage only; it does not change the
              authoritative morphology-array ``resident_mode`` contract.
            - ``result_chunk_size``: positive integer, default ``1``.
              Host-streaming chunk size for ``result_residency="host"``.
              ``1`` copies one completed energy slice at a time. Values larger
              than ``1`` use double-buffered CuPy staging chunks and stream
              completed chunks asynchronously to pinned host memory. The value
              is clamped to the number of requested energies. This option has
              no effect for ``result_residency="device"``.
            - ``result_layout``: ``"detector"`` (default), ``"integrated"``,
              ``"i_only"``, ``"i_para_i_perp"``, or ``"i_a"``.
              Controls whether ``morph.run()`` retains raw detector panels
              ``(energy, qy, qx)``, integrated output ``(energy, chi, q)``, a
              chi-averaged intensity ``(energy, q)``, or multi-channel reduced
              observables packaged as an xarray ``Dataset``. ``"detector"``
              preserves the historical raw scattering contract.
              ``"integrated"`` performs the polar remesh inside
              ``cupy-rsoxs`` and returns output compatible with the maintained
              native polar reduction as an ``xarray.DataArray`` with
              dims ``(energy, chi, q)``. ``"i_only"`` returns the weighted
              mean across all chi as an ``xarray.DataArray`` with dims
              ``(energy, q)``. ``"i_para_i_perp"`` returns an
              ``xarray.Dataset`` with ``I_para`` and ``I_perp`` data variables,
              each indexed by ``(energy, q)``. ``"i_a"`` returns an
              ``xarray.Dataset`` with chi-averaged ``I`` and anisotropy ``A``
              data variables, each indexed by ``(energy, q)``.
              For all non-``"detector"`` layouts, the reduction stays on GPU
              until the final requested result buffer is streamed or retained,
              and ``result_chunk_size`` applies to reduced chunks rather than
              raw detector images. Calibrated physical panels and reciprocal
              panels tilted relative to the beam use scattering-angle bins
              labeled by ``|q|``, with chi measured from the beam frame's
              ``u`` toward ``v`` and sectors centered on the incident field.
            - ``result_q_grid_mode``: ``"intersection"`` (default) or
              ``"union"``. Controls the shared detector-corrected ``q``
              coordinate for multi-energy 3D and calibrated reduced layouts.
              ``"intersection"`` retains common support by
              retaining only the q range supported by every energy. ``"union"``
              retains the range supported by any energy and fills samples
              outside each energy's physical support with ``NaN``. Union mode
              applies to ``"integrated"``, ``"i_only"``,
              ``"i_para_i_perp"``, and ``"i_a"``; it is rejected with
              ``result_layout="detector"``. The common q grid retains the polar
              remesh bin count, so union and intersection modes generally have
              different q increments. See the user-guide section on
              ``cupy-rsoxs`` reduced-result q grids for details.
            - ``total_chi_wedge_deg``: float in ``(0, 180]``, default ``90``.
              Total angular width for the parallel/perpendicular sector
              reductions used by ``result_layout="i_para_i_perp"`` and
              ``result_layout="i_a"``. The wedge handling uses weighted chi-bin
              edge overlap on the GPU so sector boundaries remain balanced even
              when the requested width lands on bin edges.
        resident_mode : {"host", "device"} or None, default None
            Location of the authoritative morphology arrays. The default
            ``"host"`` uses NumPy arrays. ``"device"`` uses CuPy arrays.
        input_policy : {"coerce", "strict"}, default "coerce"
            How input arrays are validated for the selected backend.
            ``"coerce"`` converts arrays as needed. ``"strict"`` requires
            arrays to already satisfy the backend contract.
        output_policy : {"numpy", "backend-native", "backend"}, default "numpy"
            Output array policy for simulation results. ``"backend"`` is
            accepted as an alias for ``"backend-native"``.
        ownership_policy : {"copy", "borrow"} or None, default None
            How input material arrays are retained by the morphology. If
            omitted, this defaults to ``"borrow"``. The CyRSoXS alias
            preserves its historical default of ``"copy"``.

        Notes
        -----
        :attr:`backend_options` exposes the normalized options. Result
        attributes record the requested and effective options and both
        conventions.
        """

        self._numMaterial = numMaterial
        self._PhysSize = PhysSize
        self.NumZYX = None
        self._requested_backend = requested_backend_name(backend)
        self._legacy_backend = (self._requested_backend or '').strip().lower().replace('_', '-') in (
            'cyrsoxs', 'legacy-cyrsoxs',
        )
        self._backend = resolve_backend_name(backend)
        self._backend_info = get_backend_info(self._backend)
        self._backend_runtime = get_backend_runtime(self._backend)
        self._resident_mode = _validate_resident_mode(resident_mode, self._backend)
        backend_options = {} if backend_options is None else dict(backend_options)
        if "structure_factor" in backend_options or "structure_host" in backend_options:
            from .structure import _normalize_options

            _normalize_options(backend_options)
        self._requested_backend_options = dict(backend_options)
        for key in ("k_in", "polarization", "detector", "sample_rotation_axis", "sample_rotation_angles"):
            if key in backend_options:
                self._requested_backend_options[key] = copy.deepcopy(backend_options[key])
        self._requested_legacy_config = {}
        if self._legacy_backend and "dtype" in backend_options:
            normalize_backend_options("cyrsoxs", {"dtype": backend_options.pop("dtype")})
        self._backend_options = normalize_backend_options(self._backend, backend_options)
        self._energy_basis_mode = "compact_r2c"
        self._backend_array_contract = resolve_backend_array_contract(
            self._backend,
            self._backend_options,
            resident_mode=self._resident_mode,
        )
        self._runtime_compute_contract = resolve_backend_runtime_contract(
            self._backend,
            self._backend_options,
        )
        self._input_policy = _validate_input_policy(input_policy)
        self._output_policy = _validate_output_policy(output_policy)
        if ownership_policy is None and self._legacy_backend:
            ownership_policy = 'copy'
        self._ownership_policy = _validate_ownership_policy(ownership_policy, self._backend)
        self._results_locked = False
        self._backend_result = None
        self._backend_runtime_state = {}
        self._backend_timings = {}
        self.input_compatibility_report = []
        self.construction_backend_coercion_report = []
        self.last_backend_coercion_report = []
        self.last_runtime_staging_report = []
        self.last_kernel_backend_report = {}
        self.last_kernel_preload_report = {}
        self.inputData = _LegacyInputDataProxy(self)
        self.OpticalConstants = None
        self.voxelData = None
        self.scatteringPattern = None
        # add config keys and values to class dict
        for key in self.config_default:
            if key in config:
                self.__dict__['_'+key] = self._effective_config_value(key, config[key])
            else:
                self.__dict__['_'+key] = self.config_default[key]

        # add materials
        self.materials = {}
        for i in range(1, self._numMaterial+1):
            if materials is None:
                self.materials[i] = Material(materialID=i)
            else:
                try:
                    if self._ownership_policy == "copy":
                        self.materials[i] = materials[i].copy()
                    else:
                        self.materials[i] = materials[i]
                    if i == 1:
                        self._Energies = materials[i].energies
                        self.NumZYX = materials[i].NumZYX
                except KeyError:
                    warnings.warn('numMaterial is greater than number of Material objects passed in. Creating empty Material')
                    self.materials[i] = Material(materialID=i)

        self._backend_runtime.validate_bound_materials(self)
        self._bind_material_owners()
        self._normalize_material_contracts()
        self.normalize_materials_for_backend(report_attr='construction_backend_coercion_report')

        # flag denoting if Morphology has been simulated
        self._simulated = False

        if create_cy_object:
            self.prepare()

    def __repr__(self):
        return f'Morphology (NumMaterial : {self.numMaterial}, PhysSize : {self.PhysSize})'

    def _bind_material_owners(self):
        for material in self.materials.values():
            material._owner_morphology = self

    @staticmethod
    def _material_is_explicit_isotropic(material):
        return bool(getattr(material, "_explicit_isotropic_contract", False))

    def _normalize_material_contract(self, material):
        explicit_isotropic = is_isotropic_s_field_mode(material.S)
        object.__setattr__(material, "_explicit_isotropic_contract", explicit_isotropic)
        if not explicit_isotropic:
            return

        material_id = getattr(material, "materialID", "unknown")
        for field_name in ("theta", "psi"):
            if getattr(material, field_name) is None:
                continue
            warnings.warn(
                f"Material {material_id} uses SFieldMode.ISOTROPIC, so {field_name} is ignored and will be treated as None.",
                stacklevel=2,
            )
            object.__setattr__(material, field_name, None)

    def _normalize_material_contracts(self):
        for material in self.materials.values():
            self._normalize_material_contract(material)

    def _material_contract_field_names(self, material, *, include_effective_euler=False):
        if material.Q is not None:
            return ("Vfrac",)
        if self._material_is_explicit_isotropic(material) and not include_effective_euler:
            return ("Vfrac",)
        return ("Vfrac", "S", "theta", "psi")

    def _material_array_fields(self, material):
        fields = {name: getattr(material, name) for name in self._material_contract_field_names(material)}
        if material.Q is not None:
            fields.update(material.Q.named_arrays())
        return fields

    def _material_effective_field(self, material, field_name):
        if field_name == "Vfrac":
            return material.Vfrac

        if not self._material_is_explicit_isotropic(material):
            return getattr(material, field_name)

        vfrac = material.Vfrac
        if vfrac is None:
            return None

        info = inspect_array(vfrac)
        if info["namespace"] == "numpy":
            return np.zeros_like(np.asarray(vfrac), dtype=vfrac.dtype)
        if info["namespace"] == "cupy":
            xp = get_namespace_module("cupy")
            return xp.zeros_like(vfrac, dtype=vfrac.dtype)
        raise TypeError(
            "Explicit isotropic material contract requires Vfrac to be a NumPy or CuPy array "
            f"before synthesizing effective field {field_name!r}."
        )

    def _material_effective_fields(self, material):
        return {
            field_name: self._material_effective_field(material, field_name)
            for field_name in ("Vfrac", "S", "theta", "psi")
        }

    def _assert_mutation_allowed(self, target="morphology"):
        if self._results_locked:
            raise RuntimeError(
                f"Cannot mutate {target} after a simulation result has been created for this "
                "Morphology. Create a new Morphology or release/invalidate results first."
            )

    def _lock_results(self):
        self._results_locked = True

    def _reset_result_state(self):
        self._results_locked = False
        self._backend_result = None
        self.scatteringPattern = None
        self._simulated = False
        self._backend_timings = {}
        if hasattr(self, "scattering_data"):
            self.scattering_data = None

    @property
    def ownership_policy(self):
        return self._ownership_policy

    @property
    def resident_mode(self):
        return self._resident_mode

    @property
    def backend_timings(self):
        return dict(self._backend_timings)

    def _set_private_backend_timing_segments(self, segments):
        unique_segments = tuple(dict.fromkeys(str(segment) for segment in segments))
        self._backend_runtime_state["_private_backend_timing_segments"] = unique_segments
        self._backend_timings = {}

    def _clear_private_backend_timing_segments(self):
        self._backend_runtime_state.pop("_private_backend_timing_segments", None)
        self._backend_timings = {}

    def release_runtime(self, *, preserve_cache: bool = False) -> None:
        """Detach the result and release runtime state owned by this morphology.

        By default also request cleanup of shared CuPy kernels, FFT plans and
        unused memory pool blocks. Pass preserve_cache=True between solves to
        leave that infrastructure warm. Reserved device memory can remain high.
        Neither mode retains a morphology-dependent basis for a later solve.
        Caller-held results and prepared structure responses have independent
        lifetimes. Prepare a new response after changing the optical inputs.
        """
        if not isinstance(preserve_cache, bool):
            raise TypeError("preserve_cache must be a bool.")
        try:
            if hasattr(self._backend_runtime, "release"):
                if preserve_cache:
                    self._backend_runtime.release(self, preserve_cache=True)
                else:
                    self._backend_runtime.release(self)
        finally:
            self._backend_runtime_state.clear()
            self._reset_result_state()

    def invalidate_runtime(self):
        """Detach the current result and discard derived state after external edits."""
        for key in tuple(self._backend_runtime_state):
            if not isinstance(key, str) or not key.startswith("_private_"):
                del self._backend_runtime_state[key]
        self._reset_result_state()

    def update_S(self, material_id, values):
        """Replace one Euler S field and detach the current result.

        Validation precedes any change. Retained results keep their original
        data. Array residency, input coercion, and ownership follow this
        morphology's policies.
        """
        material = self.materials[material_id]
        if self._material_is_explicit_isotropic(material):
            raise ValueError("Updating S requires an Euler material with theta and psi arrays.")
        if material.theta is None or material.psi is None:
            raise ValueError("Updating S requires existing theta and psi arrays.")
        plan = assess_array_for_backend(
            values, backend_name=self.backend, field_name="S", material_id=material_id,
            backend_options=self._backend_options, resident_mode=self.resident_mode,
            contract=self._backend_array_contract,
        )
        if not plan.supported or plan.shape != tuple(self.NumZYX or ()):
            raise ValueError(f"S must be a supported array with ZYX shape {self.NumZYX}.")
        if self._effective_input_policy() == "strict" and self._plan_requires_coercion(plan):
            raise TypeError(self._format_backend_input_error([plan], strict=True))
        field = coerce_array_for_backend(values, plan)
        xp = get_namespace_module(plan.target_namespace)
        if not to_python_bool(xp.all(xp.isfinite(field) & (field >= 0) & (field <= 1))):
            raise ValueError("S must contain finite values in [0, 1].")
        if self.ownership_policy == "copy" and field is values:
            field = field.copy()

        # Only this field changes. Existing Euler angles and optical constants
        # remain bound to the same material.
        self._reset_result_state()
        material.S = field
        self.refresh_backend_assessment()

    def update_Q(self, material_id, values):
        """Replace a Q field transactionally, preserving retained results."""
        material = self.materials[material_id]
        if material.Q is None or not isinstance(values, QField):
            raise ValueError("Updating Q requires a Q material and a QField.")
        if values.shape != tuple(self.NumZYX or ()):
            raise ValueError(f"Q must have morphology ZYX shape {self.NumZYX}.")
        values.validate()
        fields = values.named_arrays()
        plans = {
            name: self._assess_material_array(arr, name, material_id) for name, arr in fields.items()
        }
        unsupported = [plan for plan in plans.values() if not plan.supported]
        if unsupported:
            raise TypeError(self._format_backend_input_error(unsupported, strict=False))
        required = [plan for plan in plans.values() if self._plan_requires_coercion(plan)]
        if required and self._effective_input_policy() == "strict":
            raise TypeError(self._format_backend_input_error(required, strict=True))
        updates = {}
        for name, arr in fields.items():
            field = coerce_array_for_backend(arr, plans[name])
            updates[name] = field.copy() if field is arr and self.ownership_policy == "copy" else field
        if any(updates[name] is not arr for name, arr in fields.items()):
            values = values.with_arrays(updates)

        self.invalidate_runtime()
        material.Q = values
        self.refresh_backend_assessment()

    @property
    def CaseType(self):
        return self._CaseType

    @CaseType.setter
    def CaseType(self, casevalue):
        self._assert_mutation_allowed("Morphology.CaseType")
        if (casevalue != 0) & (casevalue != 1) & (casevalue !=2):
            raise ValueError('CaseType must be 0, 1, or 2')
        else:
            self._CaseType = casevalue


    @property
    def Energies(self):
        return self._Energies

    @Energies.setter
    def Energies(self, Elist):
        self._assert_mutation_allowed("Morphology.Energies")
        self._Energies = Elist


    @property
    def EAngleRotation(self):
        return self._EAngleRotation

    @EAngleRotation.setter
    def EAngleRotation(self, anglelist):
        self._assert_mutation_allowed("Morphology.EAngleRotation")
        self._EAngleRotation = anglelist


    @property
    def MorphologyType(self):
        return self._MorphologyType

    @MorphologyType.setter
    def MorphologyType(self, value):
        self._assert_mutation_allowed("Morphology.MorphologyType")
        if value != 0:
            raise ValueError('Only Euler Morphology is currently supported')
        else:
            self._MorphologyType = value


    @property
    def AlgorithmType(self):
        return self._AlgorithmType

    @AlgorithmType.setter
    def AlgorithmType(self, value):
        self._assert_mutation_allowed("Morphology.AlgorithmType")
        if (value != 0) & (value != 1):
            raise ValueError('AlgorithmType must be 0 (communication minimizing) or 1 (memory minimizing).')
        else:
            self._AlgorithmType = value

    @property
    def WindowingType(self):
        return self._WindowingType

    @WindowingType.setter
    def WindowingType(self, value):
        self._assert_mutation_allowed("Morphology.WindowingType")
        if (value != 0) & (value != 1):
            raise ValueError('WindowingType must be 0 (None) or 1 (Hanning).')
        else:
            self._WindowingType = value


    @property
    def RotMask(self):
        return self._RotMask

    @RotMask.setter
    def RotMask(self, value):
        self._assert_mutation_allowed("Morphology.RotMask")
        if (value != 0) & (value != 1):
            raise ValueError('RotMask must be 0 (False) or 1 (True).')
        else:
            self._RotMask = value


    @property
    def EwaldsInterpolation(self):
        return self._EwaldsInterpolation

    @EwaldsInterpolation.setter
    def EwaldsInterpolation(self, value):
        self._assert_mutation_allowed("Morphology.EwaldsInterpolation")
        if (value != 0) & (value != 1):
            raise ValueError('EwaldsInterpolation must be 0 (Nearest Neighbor) or 1 (Trilinear).')
        else:
            self._EwaldsInterpolation = self._effective_config_value("EwaldsInterpolation", value)


    @property
    def ReferenceFrame(self):
        return self._ReferenceFrame

    @ReferenceFrame.setter
    def ReferenceFrame(self, value):
        self._assert_mutation_allowed("Morphology.ReferenceFrame")
        if (value != 0) & (value != 1):
            raise ValueError('ReferenceFrame must be 0 (Material Frame) or 1 (Lab Frame - Default).')
        else:
            self._ReferenceFrame = self._effective_config_value("ReferenceFrame", value)


    @property
    def simulated(self):
        """Whether the morphology currently has a completed simulation."""
        return self._simulated

    @property
    def backend(self):
        return self._backend

    @property
    def backend_info(self):
        return self._backend_info

    @property
    def backend_options(self):
        options = dict(self._backend_options)
        if "detector" in options:
            options["detector"] = dict(options["detector"])
        if "structure_factor" in options:
            options["structure_factor"] = dict(options["structure_factor"])
        return options

    @property
    def mixed_precision_mode(self):
        return self._backend_options.get("mixed_precision_mode")

    @property
    def z_collapse_mode(self):
        return self._backend_options.get("z_collapse_mode")

    @property
    def backend_array_contract(self):
        return self.authoritative_array_contract

    @property
    def authoritative_array_contract(self):
        return dict(self._backend_array_contract)

    @property
    def runtime_compute_contract(self):
        return dict(self._runtime_compute_contract)

    @property
    def backend_dtype(self):
        return self._backend_array_contract["dtype"]

    @property
    def runtime_dtype(self):
        return self._runtime_compute_contract["dtype"]

    @property
    def runtime_compute_dtype(self):
        return self._runtime_compute_contract["runtime_compute_dtype"]

    @property
    def input_policy(self):
        return self._input_policy

    def _effective_input_policy(self):
        if self.backend == "cupy-rsoxs" and self.mixed_precision_mode is not None:
            return "strict"
        return self.input_policy

    @property
    def output_policy(self):
        return self._output_policy

    @property
    def PhysSize(self):
        """Edge length of each cubic voxel in nanometers."""
        return self._PhysSize

    @PhysSize.setter
    def PhysSize(self, val):
        self._assert_mutation_allowed("Morphology.PhysSize")
        if val < 0:
            raise ValueError('PhysSize must be greater than 0')
        self._PhysSize = float(val)

    @property
    def numMaterial(self):
        """Number of materials in the morphology."""
        return self._numMaterial

    def _refresh_backend_info(self):
        self._backend_info = get_backend_info(self.backend)

    def _refresh_backend_contract(self):
        self._backend_array_contract = resolve_backend_array_contract(
            self.backend,
            self._backend_options,
            resident_mode=self.resident_mode,
        )
        self._runtime_compute_contract = resolve_backend_runtime_contract(
            self.backend,
            self._backend_options,
        )

    def _assess_material_array(self, value, field_name, material_id):
        return assess_array_for_backend(
            value, backend_name=self._backend, field_name=field_name,
            material_id=material_id, backend_options=self._backend_options,
            resident_mode=self._resident_mode, contract=self._backend_array_contract,
        )

    def _collect_backend_assessment(self):
        self._normalize_material_contracts()
        return [
            self._assess_material_array(arr, field_name, material_id)
            for material_id, mat in self.materials.items()
            for field_name, arr in self._material_array_fields(mat).items()
        ]

    @staticmethod
    def _plan_requires_coercion(plan):
        return (
            plan.transfer != 'none'
            or plan.requires_dtype_cast
            or plan.requires_layout_copy
        )

    def _format_backend_input_error(self, plans, *, strict):
        header = (
            f"Morphology backend input normalization failed for backend {self.backend!r}."
            if not strict
            else (
                f"Morphology backend input normalization would require coercion under "
                f"input_policy='strict' for backend {self.backend!r} with "
                f"resident_mode={self.resident_mode!r}."
            )
        )
        if strict:
            namespace_label = "NumPy" if self._backend_array_contract["namespace"] == "numpy" else "CuPy"
            header += (
                f" Expected {self.resident_mode}-resident {namespace_label} inputs to be "
                f"ZYX-shaped, C-contiguous, {self.backend_dtype} arrays for each material field."
            )
            if self.input_policy != "strict" and self._effective_input_policy() == "strict":
                header += (
                    f" backend_options['mixed_precision_mode']={self.mixed_precision_mode!r} "
                    "overrides input_policy and behaves as strict."
                )
        details = []
        for plan in plans:
            material_label = "unknown" if plan.material_id is None else str(plan.material_id)
            details.append(
                f"- material {material_label} field {plan.field_name}: {plan.reason} "
                f"(from {plan.original_namespace}/{plan.original_dtype} "
                f"to {plan.target_namespace}/{plan.target_dtype}; transfer={plan.transfer})"
            )
        return "\n".join([header, *details])

    def refresh_backend_assessment(self):
        reports = self._collect_backend_assessment()
        self.input_compatibility_report = reports
        self._refresh_backend_contract()
        self._refresh_backend_info()
        return reports

    def normalize_materials_for_backend(self, report_attr='last_backend_coercion_report'):
        self._normalize_material_contracts()
        reports = self._collect_backend_assessment()
        unsupported = [plan for plan in reports if not plan.supported]
        if unsupported:
            raise TypeError(self._format_backend_input_error(unsupported, strict=False))

        promote_legacy_half = normalize_mixed_precision_mode_name(
            self._requested_backend_options.get("mixed_precision_mode")
        ) is not None
        if self._effective_input_policy() == 'strict':
            required = [
                plan for plan in reports
                if plan.original_namespace != 'missing' and self._plan_requires_coercion(plan)
            ]
            incompatible = [
                plan for plan in required
                if not (
                    promote_legacy_half and plan.original_dtype == "float16"
                    and plan.transfer == "none" and not plan.requires_layout_copy
                )
            ]
            if incompatible:
                raise TypeError(self._format_backend_input_error(incompatible, strict=True))
            if not required:
                setattr(self, report_attr, reports)
                self.input_compatibility_report = reports
                return self.input_compatibility_report

        # Prepare conversions before mutating bound materials.
        originals = {material_id: self._material_array_fields(mat) for material_id, mat in self.materials.items()}
        normalized = {material_id: {} for material_id in self.materials}
        for plan in reports:
            arr = originals[plan.material_id][plan.field_name]
            if arr is not None:
                normalized[plan.material_id][plan.field_name] = coerce_array_for_backend(arr, plan)
        q_replacements = {}
        for material_id, mat in self.materials.items():
            if mat.Q is not None:
                arrays = {name: normalized[material_id].pop(name) for name in mat.Q.named_arrays()}
                if any(arrays[name] is not arr for name, arr in mat.Q.named_arrays().items()):
                    q_replacements[material_id] = mat.Q.with_arrays(arrays)
        for material_id, fields in normalized.items():
            mat = self.materials[material_id]
            for name, arr in fields.items():
                setattr(mat, name, arr)
            if material_id in q_replacements:
                mat.Q = q_replacements[material_id]

        setattr(self, report_attr, reports)
        self.input_compatibility_report = self._collect_backend_assessment()
        return self.input_compatibility_report

    def _coerce_material_field(self, value, field_name, material_id):
        plan = assess_array_for_backend(
            value,
            backend_name=self._backend,
            field_name=field_name,
            material_id=material_id,
            backend_options=self._backend_options,
            resident_mode=self._resident_mode,
            contract=self._backend_array_contract,
        )
        self.last_backend_coercion_report.append(plan)
        if value is None:
            return None
        return coerce_array_for_backend(value, plan)

    # @numMaterial.setter
    # def numMaterial(self, val):
    #     if val < 0:
    #         raise ValueError('numMaterial must be greater than 0')
    #     self._numMaterial = int(val)
    #     # if we change the number of materials and we have an inputData object, we need to recreate it with the new number of materials
    #     if self.inputData:
    #         self.create_inputData()
    #     if self.OpticalConstants:
    #         self.update_optical_constants()

    def _effective_config_value(self, key, value):
        legacy_values = {"EwaldsInterpolation": (0, 1), "ReferenceFrame": (0, 1)}
        if self._legacy_backend and key in legacy_values and value == legacy_values[key][0]:
            replacement = legacy_values[key][1]
            self._requested_legacy_config[key] = value
            warn_redirect(key, str(value), str(replacement))
            return replacement
        self._requested_legacy_config.pop(key, None)
        return value

    @property
    def config(self):
        """Effective simulation configuration as a dictionary."""
        return {key: self.__dict__['_'+key] for key in self.config_default}

    @config.setter
    def config(self, dict1):
        self._assert_mutation_allowed("Morphology.config")
        for key in dict1:
            if key in self.config_default:
                self.__dict__['_'+key] = self._effective_config_value(key, dict1[key])
            else:
                warnings.warn(f'Key {key} not supported')

    @classmethod
    def load_morph_hdf5(
        cls,
        hdf5_file,
        create_cy_object=False,
        backend=None,
        backend_options=None,
        resident_mode=None,
        input_policy='coerce',
        output_policy='numpy',
        ownership_policy=None,
    ):
        """Read an Euler, Q or mixed file. Optional NRSS metadata restores run settings."""
        with h5py.File(hdf5_file, 'r') as f:
            if "Euler_Angles" not in f and Q_GROUP not in f:
                raise KeyError("Expected an Euler_Angles or NRSS_Q HDF5 morphology.")
            num_mat = check_NumMat(f, morphology_type=0, allow_q=True)
            phys_size = f["Morphology_Parameters/PhysSize"][()]
            metadata = read_metadata(f)
            materials = {}

            for material_id in range(1, num_mat + 1):
                record = metadata.get("materials", {}).get(str(material_id), {})
                optical_constants = read_optics(f, material_id, record.get("optical_table_sha256"))
                options = dict(
                    materialID=material_id, name=record.get("name"), energies=record.get("energy_grid_eV"),
                    opt_constants=optical_constants,
                )
                if f"{Q_GROUP}/Mat_{material_id}" in f:
                    options["Vfrac"], options["Q"] = read_q(f, material_id)
                else:
                    prefix = f"Euler_Angles/Mat_{material_id}"
                    options["Vfrac"] = f[f"{prefix}_Vfrac"][()]
                    if record.get("orientation") == "isotropic":
                        options["S"] = SFieldMode.ISOTROPIC
                    else:
                        options.update(S=f[f"{prefix}_S"][()], theta=f[f"{prefix}_Theta"][()],
                                       psi=f[f"{prefix}_Psi"][()])
                materials[material_id] = Material(**options)

        # Preserve an explicitly requested scan sequence even when the first
        # material carries a larger optical table or a different energy order.
        config = metadata.get("config", {})
        result = cls(
            num_mat, materials=materials, PhysSize=phys_size, config=config,
            create_cy_object=False, backend=backend,
            backend_options={**metadata.get("backend_options_effective", {}), **(backend_options or {})},
            resident_mode=resident_mode, input_policy=input_policy, output_policy=output_policy,
            ownership_policy=ownership_policy,
        )
        result.config = config
        if create_cy_object:
            result.prepare()
        return result

    def load_config(self, config_file):
        self.config = read_config(config_file)

    def load_matfile(self, matfile):
        return read_material(matfile)

    def prepare(self):
        return self._backend_runtime.prepare(self)

    def create_inputData(self):
        """Recreate the deprecated inputData view of the current configuration."""
        warn_redirect("method", "'create_inputData'", "morph.inputData")
        self.inputData = _LegacyInputDataProxy(self)
        if self.NumZYX is None and self.materials:
            self.NumZYX = self.materials[1].NumZYX

    def config_to_inputData(self):
        # The compatibility proxy reads the morphology's current configuration.
        warn_redirect("method", "'config_to_inputData'", "morph.config")

    def create_update_cy(self):
        """Prepare the runtime through a deprecated alias for ``prepare()``."""
        warn_redirect("method", "'create_update_cy'", "morph.prepare()")
        self.prepare()

    create_optical_constants = create_update_cy
    update_optical_constants = create_update_cy
    create_voxel_data = create_update_cy
    update_voxel_data = create_update_cy

    def write_to_file(self, fname, author='NIST'):
        """Write the historical Euler layout and lossless NRSS Q extensions."""
        self._normalize_material_contracts()
        euler = []
        q_materials = {}
        for material_id, material in self.materials.items():
            if material.Q is None:
                euler.append([
                    self._material_effective_field(material, field)
                    for field in ("Vfrac", "S", "theta", "psi")
                ])
            else:
                euler.append(None)
                q_materials[material_id] = material.Vfrac, material.Q
        tables = {i: optical_table(mat.opt_constants) for i, mat in self.materials.items()}
        metadata = self._morphology_metadata(tables, include_config=True)
        write_hdf5(
            euler, self.PhysSize, fname, self.MorphologyType, ordering="ZYX", author=author,
            q_materials=q_materials or None, metadata=metadata, optics=tables,
        )

    # TODO : function to write a config.txt file from config dict
    def write_config(self,):
        pass

    def write_constants(self, path=None):
        for i in range(1, self._numMaterial+1):
            write_opts(self.materials[i].opt_constants, i, path)

    def run(self, stdout=True, stderr=True, return_xarray=True, print_vec_info=False, validate=False):
        """Run the simulation and return its configured result as xarray by default."""
        return self._backend_runtime.run(
            self,
            stdout=stdout,
            stderr=stderr,
            return_xarray=return_xarray,
            print_vec_info=print_vec_info,
            validate=validate,
        )

    def scattering_to_xarray(self, return_xarray=True, print_vec_info=False):
        """Convert the most recent simulation result to xarray."""
        if self._backend_result is None:
            warnings.warn("You haven't run your simulation yet", stacklevel=2)
            return None
        scattering_data = self._backend_result.to_xarray()
        if return_xarray:
            return scattering_data
        self.scattering_data = scattering_data
        return None

    def _morphology_metadata(self, tables, *, include_config=False):
        materials = {}
        for i, material in self.materials.items():
            q = material.Q
            record = {
                "name": material.name,
                "orientation": q.optical_convention if q is not None else (
                    "isotropic" if self._material_is_explicit_isotropic(material) else "euler"
                ),
                "optical_table_sha256": optical_table_id(tables[i]),
            }
            if include_config:
                record["energy_grid_eV"] = material.energies
            materials[i] = record
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "nrss_version": __version__,
            "shape_ZYX": self.NumZYX,
            "voxel_pitch_nm": self.PhysSize,
            "solver": "compact_r2c",
            "beam": {"k_in": self._backend_options.get("k_in", [0, 0, 1]), "field_frame": "laboratory"},
            "detector": {
                "coordinate_system": self._backend_options.get("detector", {}).get("kind", "signed_reciprocal_grid"),
                "q_units": "nm^-1",
            },
            "averaging": {
                "degrees": self.EAngleRotation,
                "rule": "single_ray_field" if use_ray_geometry(self._backend_options) else "inclusive_equal_weights",
            },
            "materials": materials,
        }
        if include_config:
            metadata.update(
                config=self.config, backend_requested=self._requested_backend or "default",
                backend_options_requested=self._requested_backend_options,
                backend_options_effective=self._backend_options,
            )
        return metadata

    def _backend_provenance(self, *, ray_metadata=None, result_geometry=None):
        tables = {i: optical_table(mat.opt_constants) for i, mat in self.materials.items()}
        record = self._morphology_metadata(tables)
        options = {**self._backend_options, "energy_basis_mode": self._energy_basis_mode}
        if ray_metadata is not None:
            options["projection_convention"] = "physical"
            record["beam"].update(ray_metadata["beam"])
            record["detector"].update(coordinate_system=ray_metadata["detector"]["kind"])
            record["averaging"].update(rule=ray_metadata["angle_policy"])
            if "powder_axis" in ray_metadata:
                record["averaging"]["axis"] = ray_metadata["powder_axis"]
        observation = ("sample_rotation_angles" in options
                       or options.get("detector", {}).get("kind") == "fourier_section")
        encode_options = json_record if observation else lambda value: json.dumps(value, default=str, sort_keys=True)
        if result_geometry is not None:
            record["detector"].update(result_geometry)
        record["conventions"] = {
            name: options[name] for name in
            ("fourier_order", "chi_convention", "rotation_convention", "projection_convention")
        }
        return {
            "nrss_metadata": json_record(record),
            "backend": self.backend,
            "fourier_order": self._backend_options["fourier_order"],
            "chi_convention": self._backend_options["chi_convention"],
            "rotation_convention": self._backend_options["rotation_convention"],
            "projection_convention": options["projection_convention"],
            "backend_requested": self._requested_backend or "default",
            "legacy_config_requested": json.dumps(self._requested_legacy_config, sort_keys=True),
            "backend_options_requested": encode_options(self._requested_backend_options),
            "backend_options_effective": encode_options(options),
        }

    def check_materials(self, quiet=True):
        self._normalize_material_contracts()
        coerced_vfracs = []
        reference_shape = None

        # Check each material's properties
        for i, mat in self.materials.items():
            field_names = self._material_contract_field_names(mat)
            material_shape = None
            # Validate value ranges and types in one pass
            for name in field_names:
                arr = getattr(mat, name)
                if arr is None:
                    raise AssertionError(f'Material {i} {name} is not populated')

                plan = assess_array_for_backend(
                    arr,
                    backend_name=self.backend,
                    field_name=name,
                    material_id=i,
                    backend_options=self.backend_options,
                    resident_mode=self.resident_mode,
                )
                if not plan.supported:
                    raise AssertionError(plan.reason)

                validation_arr = arr
                xp = get_namespace_module(plan.original_namespace)
                if plan.original_namespace == "cupy" and str(arr.dtype) == "float16":
                    validation_arr = np.asarray(arr.get(), dtype=np.float16)
                    xp = np

                # Check for NaNs and float type in one operation
                if not np.issubdtype(validation_arr.dtype, np.floating):
                    raise AssertionError(f'Material {i} {name} is not of type float')
                
                if to_python_bool(xp.any(xp.isnan(validation_arr))):
                    raise AssertionError(f'NaNs are present in Material {i} {name}')

                field_shape = tuple(int(dim) for dim in validation_arr.shape)
                if material_shape is None:
                    material_shape = field_shape
                elif field_shape != material_shape:
                    raise AssertionError(
                        f'Material {i} field {name} shape {field_shape} does not match '
                        f'the material reference shape {material_shape}'
                    )
                
                # Check bounds for S and Vfrac
                if name in ('S', 'Vfrac'):
                    if not to_python_bool(xp.all((validation_arr >= 0) & (validation_arr <= 1))):
                        raise AssertionError(f'Material {i} {name} value(s) does not lie between 0 and 1')

            if mat.Q is not None:
                if mat.Q.shape != material_shape:
                    raise ValueError(f"Material {i} Q shape must match its Vfrac shape {material_shape}.")
                mat.Q.validate()

            if reference_shape is None:
                reference_shape = material_shape
            elif material_shape != reference_shape:
                raise AssertionError(
                    f'Material {i} Vfrac shape {material_shape} does not match '
                    f'the morphology reference shape {reference_shape}'
                )

            vfrac_plan = assess_array_for_backend(
                mat.Vfrac,
                backend_name=self.backend,
                field_name='Vfrac',
                material_id=i,
                backend_options=self.backend_options,
                resident_mode=self.resident_mode,
            )
            if vfrac_plan.original_namespace == "cupy" and str(mat.Vfrac.dtype) == "float16":
                coerced_vfracs.append(np.asarray(mat.Vfrac.get(), dtype=np.float16))
            else:
                coerced_vfracs.append(coerce_array_for_backend(mat.Vfrac, vfrac_plan))

        # Vectorized sum of volume fractions in backend-compatible space
        Vfrac_sum = coerced_vfracs[0]
        for arr in coerced_vfracs[1:]:
            Vfrac_sum = Vfrac_sum + arr

        sum_namespace = inspect_array(Vfrac_sum)['namespace']
        sum_xp = get_namespace_module(sum_namespace)
        if self.mixed_precision_mode == "reduced_morphology_bit_depth":
            closure_error = sum_xp.abs(Vfrac_sum - Vfrac_sum.dtype.type(1.0))
            assert to_python_bool(sum_xp.all(closure_error <= Vfrac_sum.dtype.type(1e-3))), (
                'Total material volume fractions do not satisfy the mixed-precision '
                'voxelwise closure budget of abs(sum_i Vfrac_i - 1) <= 1e-3'
            )
        else:
            assert to_python_bool(sum_xp.allclose(Vfrac_sum, 1)), 'Total material volume fractions do not sum to 1'

        if not quiet:
            print('All material checks have passed')

    @wraps(morphology_visualizer)
    def visualize_materials(self, *args,**kwargs):
        return morphology_visualizer(self, *args,**kwargs)
    visualize_materials.__doc__ = morphology_visualizer.__doc__


    def validate_all(self, quiet=True):
        return self._backend_runtime.validate_all(self, quiet=quiet)


class OpticalConstants:
    '''
    Optical constants for each energy in the NRSS material format.

    Attributes
    ----------

    energies : list or array
        List of energies
    opt_constants : dict
        Dictionary of optical constants, where each energy is a key in the dict
    name : str
        String identifying the element or material for these optical constants

    '''

    def __init__(self, energies, opt_constants=None, name='unknown'):
        self.energies = energies
        self.opt_constants = opt_constants
        self.name = name
        if self.name == 'vacuum':
            self.create_vacuum(energies)

    def __repr__(self):
        return f'OpticalConstants (Material : {self.name}, Number of Energies : {len(self.energies)})'

    @classmethod
    def calc_constants(cls, energies, reference_data, name='unknown'):
        """Interpolate the reference optical constants onto the requested energies."""
        deltabeta = dict()
        for energy in energies:
            dPara = np.interp(energy, reference_data['Energy'], reference_data['DeltaPara'])
            bPara = np.interp(energy, reference_data['Energy'], reference_data['BetaPara'])
            dPerp = np.interp(energy, reference_data['Energy'], reference_data['DeltaPerp'])
            bPerp = np.interp(energy, reference_data['Energy'], reference_data['BetaPerp'])
            deltabeta[energy] = [dPara, bPara, dPerp, bPerp]
        return cls(energies, deltabeta, name=name)

    @classmethod
    def load_matfile(cls, matfile, name='unknown'):
        """Load optical constants from a MaterialX.txt file."""
        energies, deltabeta = read_material(matfile)
        return cls(energies, deltabeta, name=name)

    def create_vacuum(self, energies):
        """Set delta and beta to zero at each requested energy."""
        deltabeta = dict()
        for energy in energies:
            deltabeta[energy] = [0.0, 0.0, 0.0, 0.0]
        self.energies = energies
        self.opt_constants = deltabeta


class Material(OpticalConstants):
    '''
    Object to hold the voxel-level data for an NRSS morphology. Inherits from
    the OpticalConstants class.

    Attributes
    ----------
    materialID : int
        Integer value denoting the material number. Used in CyRSoXS
    Vfrac : ndarray
        Volume fractions for a Material
    S : ndarray or SFieldMode
        Orientational order parameter field, or SFieldMode.ISOTROPIC for the
        explicit full-material isotropic contract
    theta : ndarray
        The second Euler angle (ZYZ convention)
    psi : ndarray
        The third Euler angle (ZYZ convention)
    NumZYX : tuple or list
        Dimensions of the Material arrays (NumZ, NumY, NumX)
    name : str
        Name of the Material (e.g. 'Polystyrene')

    '''

    _guarded_attributes = {
        "Vfrac",
        "Q",
        "S",
        "theta",
        "psi",
        "NumZYX",
        "energies",
        "opt_constants",
        "name",
    }

    def __init__(self, materialID=1, Vfrac=None, S=None, theta=None, psi=None,
                 NumZYX=None, energies=None, opt_constants=None, name=None, *, Q=None):
        """
        Create a material field bundle and optional optical-constant mapping.

        Parameters
        ----------
        materialID : int, default 1
            Integer material identifier used by NRSS.
        Vfrac : ndarray or None, default None
            Volume-fraction field for this material.
        S : ndarray or SFieldMode or None, default None
            Orientational order parameter field. Use
            ``SFieldMode.ISOTROPIC`` to declare an explicitly isotropic
            material contract.
        theta : ndarray or None, default None
            Second Euler angle field in the NRSS ZYZ convention.
        psi : ndarray or None, default None
            Third Euler angle field in the NRSS ZYZ convention.
        NumZYX : tuple[int, int, int] or None, default None
            Material array shape as ``(NumZ, NumY, NumX)``. If omitted and
            ``Vfrac`` is array-like, the shape is inferred from ``Vfrac``.
        energies : sequence[float] or None, default None
            Energy grid for the optical constants.
        opt_constants : dict or None, default None
            Optical constants keyed by energy.
        name : str or None, default None
            Optional material name. ``name="vacuum"`` is treated as an explicit
            isotropic convenience contract.

        Q : QField or None, default None
            Packed orientation tensor. Supply Q in place of S, theta and psi.
            Q and a named vacuum are mutually exclusive.

        Notes
        -----
        The isotropic formalism is important enough to document explicitly:

        - ``SFieldMode.ISOTROPIC`` means this material should be treated as
          fully isotropic.
        - Under this contract, ``theta`` and ``psi`` are ignored and are
          normalized to ``None``.
        - Using this contract correctly can dramatically reduce the memory
          footprint of the calculation and improve runtime, because NRSS does
          not need to carry full orientation fields for that material.
        - ``name="vacuum"`` automatically opts into this explicit isotropic
          contract. If conflicting ``S``, ``theta``, or ``psi`` values are
          provided, they are ignored with a warning.

        This isotropic contract is semantic, not just shorthand for filling
        orientation arrays with zeros.

        Runtime UI options such as the default multi-energy progress bar are
        configured on :class:`Morphology`, not on :class:`Material`. To disable
        the default ``cupy-rsoxs`` energy progress bar, construct the morphology
        with ``backend_options={"energy_progress_bar": False}``.
        """
        self._owner_morphology = None
        self._explicit_isotropic_contract = False
        self.materialID = materialID
        # Store arrays as-is, type conversion will happen when needed
        self.Vfrac = Vfrac
        self.S = S
        self.theta = theta
        self.psi = psi
        self.NumZYX = NumZYX
        self.name = name
        self.energies = energies
        self.opt_constants = opt_constants
        if self.NumZYX is None:
            try:
                self.NumZYX = Vfrac.shape
            except AttributeError:
                pass

        if (energies is None) & (opt_constants is not None):
            self.energies = list(opt_constants.keys())

        self.Q = Q
        self._normalize_named_vacuum_contract()
        super().__init__(self.energies, self.opt_constants, name=name)

    def __repr__(self):
        return f'Material (Name : {self.name}, ID : {self.materialID}, Shape : {self.NumZYX})'

    @staticmethod
    def _format_ignored_field_names(field_names):
        if len(field_names) == 1:
            return field_names[0]
        if len(field_names) == 2:
            return f"{field_names[0]} and {field_names[1]}"
        return ", ".join(field_names[:-1]) + f", and {field_names[-1]}"

    def _normalize_named_vacuum_contract(self):
        if self.__dict__.get("name") != "vacuum":
            return

        ignored_fields = []
        s_value = self.__dict__.get("S")
        if s_value is not None and not is_isotropic_s_field_mode(s_value):
            ignored_fields.append("S")

        for field_name in ("theta", "psi"):
            if self.__dict__.get(field_name) is not None:
                ignored_fields.append(field_name)

        if ignored_fields:
            ignored_field_names = self._format_ignored_field_names(tuple(ignored_fields))
            verb = "is" if len(ignored_fields) == 1 else "are"
            warnings.warn(
                f"Material {self.materialID} uses name='vacuum', so {ignored_field_names} "
                f"{verb} ignored and the explicit isotropic contract "
                "SFieldMode.ISOTROPIC will be used.",
                stacklevel=3,
            )

        object.__setattr__(self, "S", SFieldMode.ISOTROPIC)
        object.__setattr__(self, "theta", None)
        object.__setattr__(self, "psi", None)
        object.__setattr__(self, "_explicit_isotropic_contract", True)

    def __setattr__(self, key, value):
        owner = self.__dict__.get("_owner_morphology")
        if owner is not None and key in self._guarded_attributes:
            owner._assert_mutation_allowed(f"Material.{key}")
        if key == "Q" and value is not None:
            if not isinstance(value, QField):
                raise TypeError("Material Q must be a QField.")
            if any(getattr(self, field) is not None for field in ("S", "theta", "psi")) or self.name == "vacuum":
                raise ValueError("Q, Euler fields and explicit isotropic contracts are mutually exclusive.")
            for shape in (self.NumZYX, getattr(self.Vfrac, "shape", None)):
                if shape is not None and tuple(shape) != value.shape:
                    raise ValueError("Q and Vfrac must have the same ZYX shape.")
        elif getattr(self, "Q", None) is not None:
            if (key in {"S", "theta", "psi"} and value is not None) or (key == "name" and value == "vacuum"):
                raise ValueError("Q, Euler fields and explicit isotropic contracts are mutually exclusive.")
            if key in {"Vfrac", "NumZYX"}:
                shape = getattr(value, "shape", None) if key == "Vfrac" else value
                if shape is not None and tuple(shape) != self.Q.shape:
                    raise ValueError("Q and Vfrac must have the same ZYX shape.")
        super().__setattr__(key, value)
        if key in {"name", "S", "theta", "psi"}:
            self._normalize_named_vacuum_contract()
        if owner is not None and key in {"name", "S", "theta", "psi"}:
            owner._normalize_material_contract(self)

    @staticmethod
    def _copy_field(value):
        if value is None:
            return None
        if hasattr(value, 'copy'):
            try:
                return value.copy()
            except TypeError:
                pass
        return copy.copy(value)

    def __copy__(self):
        return Material(materialID=self.materialID,
                        Vfrac=self._copy_field(self.Vfrac),
                        S=self._copy_field(self.S),
                        theta=self._copy_field(self.theta),
                        psi=self._copy_field(self.psi),
                        NumZYX=self.NumZYX,
                        energies=self.energies,
                        opt_constants=self.opt_constants,
                        name=self.name,
                        Q=self._copy_field(self.Q))

    def copy(self):
        return copy.copy(self)
