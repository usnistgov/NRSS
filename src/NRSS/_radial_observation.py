"""Bind a radial tensor source to calibrated NRSS observations."""

from dataclasses import dataclass
import hashlib
import math
from numbers import Integral
from types import SimpleNamespace

import numpy as np

from ._beam import BeamFrame, unit_vector
from ._detector_geometry import DetectorGeometry, normalize_detector
from ._morphology_hdf5 import json_record, to_host
from .backends._cupy_observations import PosePlan
from .backends._cupy_powder import PowderOutput
from .backends._cupy_structure import (
    _Endpoints, _Response, _check_factors, _local_powers, _nodes,
)
from .backends.cupy_rsoxs import CupyRsoxsBackendRuntime
from .observations import axis_rotations


@dataclass
class _RadialRays:
    detector: DetectorGeometry
    fft_shape: tuple
    q_max: float | None
    voxel_nm = None
    omit_forward = False
    interpolation = "radial_born"
    invariant_axes = ()
    support_columns = ("valid", "outside_measurement")

    def tile_for_rays(self, q, outgoing, valid, omega, xp, *, span):
        return SimpleNamespace(span=span, out=outgoing.T, reason=(~valid).astype(xp.uint8))

    def metadata(self):
        return {"beam": self.detector.beam.metadata(), "detector": self.detector.metadata(),
                "q_unit": "nm^-1", "source_support": "physical_rays_without_fft_bounds"}


class _RadialSampler:
    def __init__(self, morphology, energies, max_bytes):
        self.morphology = morphology
        self.xp = morphology._xp
        self.columns = morphology._columns(energies)
        self.fixed_axis = morphology._fixed_axis
        self.max_bytes = max_bytes

    def start_energy(self, index):
        self.index = index

    def __call__(self, q):
        xp = self.xp
        (radii, inverse), unit = self.morphology._tensor_geometry(q)
        energy = slice(self.index, self.index+1)
        core, scalar, angular, fixed = self.columns
        if fixed is not None:
            fixed = tuple(array[:, energy] for array in fixed)
        c0, c2, euler = self.morphology._transforms(
            radii, core[:, energy], scalar[:, energy], angular[:, energy], fixed,
            self.max_bytes - len(q)*256,
        )
        c0, c2 = c0[0, 0, inverse], c2[0, 0, inverse]
        x, y, z = unit.T
        diag = c0 - c2 / 2
        scale = 1.5 * c2
        tensor = xp.stack((diag + scale*x*x, scale*x*y, scale*x*z,
                           diag + scale*y*y, scale*y*z, diag + scale*z*z))
        if euler is not None:
            xyz = (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)
            tensor += self.fixed_axis[xyz][:, None] * euler[0, 0, inverse]
        return tensor

    def annular_harmonics(self, rho, count, k, field):
        xp = self.xp
        rho = xp.asarray(rho)
        z = -rho**2 / (k + xp.sqrt(xp.maximum(k*k - rho**2, 0.)))
        e0 = xp.asarray(field)
        e1 = xp.asarray((-field[1],field[0],0.))
        q = rho[:, None]*e0
        q[:, 2] = z
        tensor = self(q)
        outgoing = q.T / k
        outgoing[2] += 1.
        from .backends._cupy_rays import _cross_powers, _polarized_field

        components = tuple(range(6))
        p, s, _ = _cross_powers(_polarized_field(tensor, components, e0, xp),
                               _polarized_field(tensor, components, e1, xp), outgoing, xp)
        terms = xp.stack(((p+s)/2,(p-s)/2,xp.zeros_like(p)),axis=1) * (k*k/(4*np.pi))**2
        return xp.broadcast_to(terms[:, None, :], (len(rho), count, 3))


def _detector(options):
    calibration = dict(options.get("detector", {}))
    shape = calibration.get("shape_yx")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape)):
        raise ValueError("A radial observation requires an explicit detector.shape_yx.")
    step = None
    if calibration.get("kind", "reciprocal") == "reciprocal":
        step = np.asarray(calibration.pop("step_nm_inv", None), dtype=float)
        if step.shape != (2,) or not (np.isfinite(step) & (step > 0)).all():
            raise ValueError("A radial reciprocal detector requires step_nm_inv=(dq_x, dq_y).")
        calibration.pop("shape_yx")
    beam = BeamFrame.build(options.get("k_in", (0., 0., 1.)), options.get("polarization"),
                           options.get("polarization_angle_deg", 0.))
    return DetectorGeometry.build(beam, (1, *shape), None, normalize_detector(calibration),
                                  reciprocal_step_xy=step)


def _identity(morph):
    morph._require_valid()
    cached = morph._identity_cache
    if cached is not None and cached[0] == morph._state.revision:
        return cached[1].copy()
    digest = hashlib.sha256(json_record({**morph._config, **morph.backend_options}).encode())
    data = morph.to_radial_profile()
    for key, value in data.items():
        digest.update(key.encode())
        if isinstance(value, morph._xp.ndarray):
            digest.update(str(value.shape).encode())
            digest.update(np.ascontiguousarray(to_host(value)))
        else:
            digest.update(json_record(value).encode())
    for table in morph._optics:
        for column in table:
            digest.update(np.ascontiguousarray(to_host(column)))
    identity = {"origin": "radial_profile_center", "source_sha256": digest.hexdigest(),
                "case_id": morph.case_ids[0], "tensor_units": "nm^3", "power_units": "nm^2",
                "normalization": "physical_volume_already_integrated"}
    morph._identity_cache = morph._state.revision, identity
    return identity.copy()


def capture(morph, host, *, max_bytes, factors, packed=True, fingerprint=True):
    morph._require_valid()
    xp = morph._xp
    if len(morph.case_ids) != 1:
        raise ValueError("Select a radial case with case(case_id) before preparing a measurement.")
    if host != "exterior":
        raise ValueError("Radial morphology uses host='exterior' from its input profile.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, Integral) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer.")
    options = morph.backend_options
    unsupported = set(options) - {
        "detector", "k_in", "polarization", "polarization_angle_deg", "powder",
        "powder_azimuth_samples", "powder_axis", "q_max", "result_layout", "result_q_grid_mode",
        "result_residency", "total_chi_wedge_deg", "chi_convention", "sample_rotation_axis",
        "sample_rotation_angles", "energy_progress_bar",
    }
    if unsupported:
        raise ValueError(f"Unsupported radial observation options {sorted(unsupported)}.")
    powder = options.get("powder")
    if morph._uses_fixed_euler and powder == "3d":
        raise ValueError("A fixed Euler radial axis supports fixed poses and 2D powder. 3D powder requires spherical covariance.")
    spin = powder == "2d" and (packed or morph._uses_fixed_euler)
    if (powder not in (None, "2d", "3d") or (packed and powder == "3d")
            or options.get("powder_axis", "beam") != "beam"):
        raise ValueError("A radial assembly supports fixed rays and normal beam-axis 2D powder.")
    layout = options.get("result_layout", "detector")
    if layout not in ("detector", "integrated", "i_only", "i_para_i_perp", "i_a"):
        raise ValueError(f"Unsupported radial observation layout {layout!r}.")
    detector = _detector(options)
    if spin and detector.beam.k_in != (0., 0., 1.):
        raise ValueError("An active radial powder measurement requires a +Z incident beam.")
    q_max = options.get("q_max")
    if q_max is not None and (not math.isfinite(q_max) or q_max <= 0.):
        raise ValueError("q_max must be finite and positive.")
    shape = (1, *detector.shape)
    if layout != "detector" and min(detector.shape) < 2:
        raise ValueError("A reduced radial observation needs a two-dimensional detector.")
    rays = _RadialRays(detector, shape, q_max)
    runtime = CupyRsoxsBackendRuntime()
    poses = None
    if ("sample_rotation_angles" in options) != ("sample_rotation_axis" in options):
        raise ValueError("Supply both sample_rotation_axis and sample_rotation_angles for radial poses.")
    if "sample_rotation_angles" in options:
        if layout != "detector" or powder is not None or "sample_rotation_axis" not in options:
            raise ValueError("Ordered radial poses require fixed detector layout and a rotation axis.")
        angles = tuple(map(float, options["sample_rotation_angles"]))
        if not angles or not np.isfinite(angles).all():
            raise ValueError("Ordered radial poses require finite angles in degrees.")
        axis = unit_vector(options["sample_rotation_axis"], "sample_rotation_axis")
        poses = PosePlan(rays, axis, angles, xp.asarray(axis_rotations(axis, np.deg2rad(angles))))
    energies = tuple(map(float, morph._config.get("Energies", ())))
    if not energies:
        raise ValueError("Supply config with the requested Energies before a radial observation.")
    distinct = tuple(dict.fromkeys(energies))
    nodes = options.get("powder_azimuth_samples", 180) if spin else 0
    if spin and (isinstance(nodes, bool) or not isinstance(nodes, Integral) or nodes < 3):
        raise ValueError("powder_azimuth_samples must be an integer of at least three.")
    with morph._stream(None) as stream:
        if stream is not None:
            morph.wait_on(stream)
            max_bytes = min(max_bytes, xp.cuda.runtime.memGetInfo()[0] // 3)
        output = PowderOutput.build(runtime, morph, xp, shape, energies, layout, {}, rays,
                                    sphere=(layout != "detector"), active=True)
        grid = {e: _nodes(xp, rays, output, poses, e, nodes=nodes,
                          byte_limit=max_bytes//len(distinct), result_index=energies.index(e)) for e in distinct}
        plan = _Endpoints(rays, grid)
        _check_factors(xp, plan, factors, partial=False)
        owned = sum(value.nbytes for node in grid.values() for value in vars(node).values()
                    if hasattr(value, "nbytes"))
        owned += sum(len(node.q)*(25 if node.n_angles else 9) for node in grid.values())
        owned += 24 * sum(math.prod(grid[e].shape) for e in energies)
        if max_bytes - owned < 4096:
            raise MemoryError("Radial observation exceeds max_bytes after reserving signed nodes and outputs.")
        sampler = _RadialSampler(morph, distinct, max_bytes - owned)
        powers = {e: _local_powers(xp, None, i, e, plan, route="radial_born", workspace=None, sampler=sampler)
                  for i, e in enumerate(distinct)}
        sampling = {"method": "radial_born", "precision": "complex128",
                    "coverage": "recorded_measurement_support", "spherical_covariance": not morph._uses_fixed_euler,
                    "origin": "radial_profile_center", "profile_arrays_copied_bytes": morph._copy_bytes,
                    "calibration_upload_bytes": morph._optics_upload_bytes, "knots": morph._data["phi"].shape[-1],
                    "optical_azimuth_samples": nodes}
        return _Response(runtime, morph, xp, energies, rays, output, poses, {}, grid, powers, owned, sampling,
                         _identity(morph) if fingerprint else {"origin": "radial_profile_center"})
