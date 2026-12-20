"""Bounded observation consumers of the compact Born basis."""
from dataclasses import dataclass, replace
import math

import numpy as np
import xarray as xr

from .._morphology_hdf5 import json_record
from ..observations import axis_rotations
from ._cupy_endpoints import collect_endpoints
from ._cupy_energy_basis import build_energy_basis
from ._cupy_powder_poses import _OUTPUT_POINTS, posed_ray_tiles
from ._cupy_rays import FourierRayPlan
from ._cupy_run import _reclaim_workspace, _try_basis


@dataclass
class CupyObservationResult:
    data: object
    dims: tuple
    coords: dict
    attrs: dict

    def to_backend_array(self):
        return self.data

    def to_xarray(self):
        from .cupy_rsoxs import _materialize_backend_array

        return xr.DataArray(_materialize_backend_array(self.data), dims=self.dims,
                            coords=self.coords, attrs=dict(self.attrs))

    def release(self):
        self.data = None


def _write_tile(destination, values):
    if isinstance(destination, np.ndarray):
        if destination.flags.c_contiguous:
            values.get(out=destination)
        else:
            destination[...] = values.get()
    else:
        destination[...] = values


@dataclass
class PosePlan:
    rays: FourierRayPlan
    axis: tuple
    angles: tuple
    rotations: object

    @classmethod
    def build(cls, runtime, morphology, cp, shape):
        options = morphology._backend_options
        rays = FourierRayPlan.build(morphology, runtime, shape)
        rays.components = tuple(range(6))
        rays.omit_forward = (rays.detector.beam_aligned and rays.detector.beam.k_in == (0., 0., 1.)
                             and rays.interpolation == "linear_intensity")
        axis, angles = options["sample_rotation_axis"], options["sample_rotation_angles"]
        return cls(rays, axis, angles, cp.asarray(axis_rotations(axis, np.deg2rad(angles))))

    @property
    def fft_shape(self):
        return self.rays.fft_shape

    @property
    def components(self):
        return self.rays.components

    @property
    def output_shape(self):
        return len(self.angles), *self.rays.detector.shape

    @property
    def support_shape(self):
        return len(self.angles), len(self.rays.support_columns)

    def tiles(self, energy, cp, *, fields=False):
        size = math.prod(self.rays.detector.shape)
        for start in range(0, size, _OUTPUT_POINTS):
            pixels = slice(start, min(size, start + _OUTPUT_POINTS))
            target = self.rays.detector.rays(energy, cp.arange(pixels.start, pixels.stop), cp)
            for poses, tile, electric in posed_ray_tiles(self.rays, self.rotations, cp, target, fields=fields):
                yield pixels, poses, tile, electric

    def endpoints(self, energies, cp, *, support_counts=None):
        sentinel = math.prod(self.fft_shape)
        energies = tuple(dict.fromkeys(energies))

        def donors():
            for energy in energies:
                for _, _, tile, _ in self.tiles(energy, cp):
                    for ids, _, _ in self.rays._indexed_corners(cp, tile, np.int64(sentinel)):
                        yield ids

        corners = 1 if self.rays.interpolation == "nearest" else 8
        visits = corners * len(energies) * len(self.angles) * math.prod(self.rays.detector.shape)
        return collect_endpoints(cp, sentinel, donors(), maximum_visits=visits)

    def project(self, basis, index, energy, cp, destination, counts):
        matrix = destination.reshape(len(self.angles), -1)
        labels = cp.arange(len(self.rays.support_columns), dtype=cp.uint8)
        for pixels, poses, tile, electric in self.tiles(energy, cp, fields=True):
            width = pixels.stop - pixels.start
            values = self.rays._project_tile(basis, index, energy, cp, tile, electric).reshape(-1, width)
            _write_tile(matrix[poses, pixels], values)
            reasons = tile.reason.reshape(-1, width)
            counts[poses] += (reasons[:, :, None] == labels).sum(axis=1)

    def result(self, morphology, data, counts, energies, padding):
        detector = self.rays.detector
        y, x = detector.axes()
        coords = {"energy": list(energies), "pose": np.arange(len(self.angles)),
                  "angle_deg": ("pose", np.asarray(self.angles), {"units": "degree"})}
        if detector.kind == "physical":
            dims = "energy", "pose", "detector_y", "detector_x"
            coords.update(detector_y=np.arange(y.size), detector_x=np.arange(x.size),
                          u_mm=("detector_x", x, {"units": "mm"}),
                          v_mm=("detector_y", y, {"units": "mm"}))
        else:
            dims = "energy", "pose", "qy", "qx"
            coords.update(qy=("qy", y, {"units": "nm^-1"}), qx=("qx", x, {"units": "nm^-1"}))
        origin = "phase_aligned_axial_mean" if self.rays.interpolation == "linear_amplitude" else "axial_mean"
        ray_metadata = {**self.rays.metadata(), "angle_policy": "ordered_specimen_poses",
                        "sample_rotation_axis_lab": self.axis, "forward_fourier_sample": origin,
                        "q_coordinates": "laboratory_detector_plane",
                        "support_counts": {"columns": self.rays.support_columns,
                                           "by_energy_pose": counts.tolist()}}
        if self.rays.omit_forward:
            ray_metadata["forward_origin"] = "omitted_dc_donor"
        attrs = {**morphology._backend_provenance(ray_metadata=ray_metadata), **(padding or {}),
                 "phys_size_nm": float(morphology.PhysSize),
                 "occupied_shape_zyx": tuple(morphology.NumZYX), "transform_shape_zyx": self.fft_shape,
                 "ray_geometry": json_record(ray_metadata)}
        return CupyObservationResult(data, dims, coords, attrs)

    def subset(self, span):
        return replace(self, angles=self.angles[span], rotations=self.rotations[span])


def run_observation(runtime, morphology, cp, *, return_xarray):
    recorder = runtime._segment_recorder(morphology, cp)
    morphology._backend_timings = {}
    runtime._update_kernel_reports(morphology)
    energies = tuple(map(float, morphology.Energies))
    virtual = runtime._virtual_padding_shape(morphology)
    logical = runtime._shape_tuple(morphology, virtual)
    padding = runtime._virtual_padding_metadata(morphology, virtual)
    plan = PosePlan.build(runtime, morphology, cp, logical)
    host = runtime._result_residency(morphology) == "host"
    dtype = np.dtype(np.float32)
    allocate = np.empty if host else cp.empty
    data = allocate((len(energies), *plan.output_shape), dtype=dtype)
    counts = cp.zeros((len(energies), *plan.support_shape), dtype=cp.int64)
    materials = recorder.measure(
        "A2", lambda: runtime._runtime_material_views(morphology, cp, required_components=plan.components),
    )
    window = recorder.measure(
        "C", lambda: runtime._window_tensor(
            morphology, cp, shape_override=virtual, separable=True, lateral_only=virtual is not None,
        ),
    )

    def evaluate(observation, energy_block, target, support):
        def build(tile):
            return recorder.measure("basis_build", lambda: build_energy_basis(
                runtime, morphology, cp, materials, tile, window, "compact_r2c", recorder.execution,
                shape_override=virtual, recorder=recorder, ray_plan=observation,
                dc_phase_aligned=observation.rays.interpolation == "linear_amplitude",
            ))

        basis = _try_basis(build, energy_block, cp)
        if basis is None:
            _reclaim_workspace(cp)
            if len(energy_block) > 1:
                half = len(energy_block) // 2
                evaluate(observation, energy_block[:half], target[:half], support[:half])
                evaluate(observation, energy_block[half:], target[half:], support[half:])
                return
            if len(observation.angles) > 1:
                half = len(observation.angles) // 2
                for span in (slice(0, half), slice(half, None)):
                    evaluate(observation.subset(span), energy_block, target[:, span], support[:, span])
                return
            raise RuntimeError("A single Born exposure exceeded GPU memory. Reduce the observation or grid size.")
        if recorder.execution is not None:
            recorder.execution.record_basis(basis)
            recorder.execution.record_tile("compact_r2c_pose_scan", energy_block)
        with recorder.range("D"):
            for index, energy in enumerate(energy_block):
                observation.project(basis, index, energy, cp, target[index], support[index])

    evaluate(plan, energies, data, counts)
    result = plan.result(morphology, data, cp.asnumpy(counts), energies, padding)
    output = result.to_xarray() if return_xarray else result
    seconds, segments, measurement = recorder.finalize()
    if recorder.selected_segments:
        morphology._backend_timings = {
            "measurement": measurement, "selected_segments": list(recorder.selected_segments),
            "segment_seconds": seconds, "segment_measurements": segments,
        }
        if recorder.execution is not None:
            morphology._backend_timings.update(execution=recorder.execution.as_dict(),
                                               sample_seconds=recorder.sample_seconds)
    runtime._update_kernel_reports(morphology)
    morphology._backend_result = result
    morphology.scatteringPattern = result
    morphology._simulated = True
    morphology._lock_results()
    return output
