"""Explicit compact samplers for finite structure-factor observations."""

from collections import Counter
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
import math
import time
from types import SimpleNamespace

import numpy as np

from ._cupy_structure import _trial_compact
from ._cupy_structure_fields import spatial_basis
from ._cupy_structure_fourier import BETA, WIDTH, _Sampler, _preweight


@contextmanager
def use_compact(mode="band", *, slab=16):
    """Force a private row-capture policy for one active measurement."""
    if mode not in ("native", "band", "band_slab", "auto") or slab not in (4, 16):
        raise ValueError("Unknown compact sampling policy or slab size.")
    planner = _Planner(mode, slab)
    token = _trial_compact.set(planner)
    try:
        yield planner.receipt
    finally:
        _trial_compact.reset(token)


class _Planner:
    def __init__(self, mode, slab):
        self.mode = mode
        self.slab = slab
        self.receipt = {"requested": mode}

    def __call__(self, cp, morph, endpoints, shape, available):
        started = time.perf_counter()
        rays = endpoints.rays
        grid = endpoints.grid
        lateral = np.array(rays.fft_shape[:0:-1]) * (rays.voxel_nm / (2 * np.pi))
        def exact_lateral(nodes):
            u = nodes.q[nodes.live, :2] * cp.asarray(lateral)
            return not nodes.n_angles and bool(cp.all(cp.abs(u - cp.rint(u)) < 3.e-11))

        native = rays.detector.beam_aligned and all(exact_lateral(nodes) for nodes in grid.values())
        mode = self.mode
        if mode == "compact":
            mode = "native" if native else "band"
        if mode == "auto":
            if native:
                mode = "native"
            elif rays.detector.kind == "physical" and all(not g.n_angles for g in grid.values()):
                mode = "band"
            else:
                return None
        if mode == "native" and not native:
            raise ValueError("Native compact sampling requires exact lateral FFT hits in each specimen pose.")
        ring = any(nodes.n_angles for nodes in grid.values())
        if mode != "native" and (rays.detector.kind != "physical" or (ring and mode != "band")):
            raise ValueError("Off-grid compact sampling requires a physical point panel or explicit band powder.")
        if ring and any(nodes.target_map is None or len(nodes.shape) != 2 for nodes in grid.values()):
            raise ValueError("Compact ring sampling requires normal-incidence physical powder.")
        if mode == "band_slab" and (morph.resident_mode != "host" or any(
            m.Q is not None or any(not isinstance(field, np.ndarray) or field.dtype != np.float32
                                   for field in morph._material_array_fields(m).values())
            for m in morph.materials.values()
        )):
            raise ValueError("Compact slab sampling requires host-resident float32 Euler or isotropic inputs.")
        self.receipt["eligibility_s"] = time.perf_counter()-started
        return _Compact(cp, morph, endpoints, shape, available, mode, self.slab, self.receipt)

    def record_fallback(self, provenance):
        self.receipt.update(route=provenance["method"], executor=provenance["executor"])


@lru_cache
def _plane_pack(cp):
    return cp.ElementwiseKernel(
        "raw float32 row, raw float64 pz, raw float64 py, raw float64 px, float64 mean, "
        "int32 ny, int32 nx, int32 my, int32 mx, int32 row_first, int32 global_first, bool native",
        "float32 plane",
        """
        const long long index = i;
        const int z = index / (static_cast<long long>(my) * mx);
        const int y = (index / mx % my + ny / 2) % my;
        const int x = (index % mx + nx / 2) % mx;
        plane = 0;
        if (y < ny && x < nx) {
            const float value = row[(static_cast<long long>(z + row_first) * ny + y) * nx + x];
            plane = native ? value : (value - mean) * pz[z + global_first] * py[y] * px[x];
        }
        """,
        "sf_compact_pack_planes",
    )


class _Compact(_Sampler):
    def __init__(self, cp, morph, endpoints, shape, available, mode, slab, receipt):
        self.cp = cp
        self.shape = tuple(shape)
        self.pitch = endpoints.rays.voxel_nm
        self.targets = endpoints.grid
        started = time.perf_counter()
        self.mode = mode
        self.ring_nodes = any(g.n_angles for g in self.targets.values())
        self.slab_inputs = mode == "band_slab"
        self.slab = min(slab, shape[0])
        self.route = "compact_" + (mode + "_kb2w8" if mode != "native" else "native_xy_depth")
        self.counts = Counter()
        self.profile = False
        self.receipt = receipt
        self.data = None
        self.rank = 0
        self.tile = 4096
        nz, ny, nx = shape
        if mode == "native":
            self.grid = (nz, *endpoints.rays.fft_shape[1:])
        else:
            self.grid = tuple(1 if n == 1 else 2*n for n in shape)
        mz, my, mx = self.grid
        self.widths = tuple(1 if n == 1 else WIDTH for n in self.grid)
        self.visits = math.prod(self.widths)
        # Each accepted launch ray is inside this propagation support. The
        # retained interval may also contain columns for rejected FFT-edge rays.
        lateral_limits = []
        for g in self.targets.values():
            lateral = g.q[g.live,:2]
            if len(lateral):
                lateral_limits.append(cp.asnumpy(cp.max(cp.abs(lateral),axis=0)))
        lateral = np.maximum.reduce(lateral_limits) if lateral_limits else np.zeros(2)
        ux, uy = lateral * self.pitch*np.array([mx,my])/(2*np.pi)
        halo = 0 if mode=="native" else WIDTH//2
        self.bx = min(mx//2, math.ceil(ux)+halo)
        self.by = min(my//2, math.ceil(uy)+halo)
        self.yn = min(my, 2*self.by+1)
        self.spectrum_shape = (self.yn,self.bx+1,mz)
        slots = math.prod(self.spectrum_shape)
        voxel_count = (self.slab if self.slab_inputs else nz)*ny*nx
        # Upper bounds from runtime_material_views: staged Vfrac and fields,
        # one raw Euler input set during precompute, and one live capture row.
        materials = tuple(morph.materials.values())
        iso = sum(morph._material_is_explicit_isotropic(m) for m in materials)
        anisotropic = len(materials)-iso
        max_rank = iso + 8*anisotropic
        source = 4*voxel_count*(iso + 8*anisotropic + 3)
        retained = 8*max_rank*slots
        # Slab real input, complex output, axes packing and conservative
        # cuFFT allowance. Axial input/output and work may overlap.
        slab_points = self.slab*my*mx
        fft = 48*slab_points + 24*slots
        scratch = 32*2**20
        if mode == "native":
            scratch += 16*max_rank*self.tile + 8*self.tile*nz
        estimate = source + retained + fft + scratch
        receipt.update(route=self.route, budget_bytes=available, preflight_bytes=estimate,
                       stage_upper_bytes=dict(spatial_inputs_and_row=source, retained=retained,
                                              fft_and_workspace=fft, gather_and_projection=scratch),
                       occupied_zyx=shape, numerical_zyx=self.grid, spectrum_shape=self.spectrum_shape,
                       slab=self.slab, slab_inputs=self.slab_inputs, ring_nodes=self.ring_nodes,
                       counters=self.counts,
                       estimate_s=time.perf_counter()-started)
        if estimate > available:
            raise ValueError(f"{self.route} needs at most {estimate} modeled bytes for the "
                             f"source, transforms and one tile. Available: {available}.")
        self.compact_gather, self.native_gather = _gather_kernels(cp)
        self.pack_planes = _plane_pack(cp)
        self.y_indices = cp.arange(-self.by, self.yn-self.by) % my
        self.kernel_normalizer = float(np.i0(BETA))
        weights = ((np.ones(1),)*3 if mode == "native" else
                   tuple(_preweight(n, m, width, BETA)
                         for n, m, width in zip(shape, self.grid, self.widths, strict=True)))
        self.preweights = tuple(cp.asarray(axis) for axis in weights)
        self.logical_shape = endpoints.rays.fft_shape

    def _plane_fft(self, row, mean, columns, *, first, row_first, count):
        cp = self.cp
        nz, ny, nx = self.shape
        mz, my, mx = self.grid
        native = self.mode == "native"
        args = tuple(map(np.int32, (ny, nx, my, mx, row_first, first)))
        packed = cp.empty((count, my, mx), dtype=cp.float32)
        self.pack_planes(row, *self.preweights, mean, *args, native, packed)
        planes = cp.fft.rfft2(packed, axes=(-2, -1))
        indices = cp.arange(first,first+count)
        if not native:
            indices = (indices - nz//2) % mz
        columns[:, :, indices] = planes[:, self.y_indices, :self.bx+1].transpose(1, 2, 0)
        self.counts.update(xy_slabs=1, rfft2_planes=count)

    def _axial_fft(self, columns):
        self.counts["axial_fft_columns"] += math.prod(self.spectrum_shape[:2])
        return self.cp.fft.fft(columns,axis=-1)

    def _transform(self, row, mean):
        nz = self.shape[0]
        columns = self.cp.zeros(self.spectrum_shape,dtype=self.cp.complex64)
        for first in range(0,nz,self.slab):
            self._plane_fft(row,mean,columns,first=first,row_first=first,count=min(self.slab,nz-first))
        if self.mode != "native":
            columns = self._axial_fft(columns)
        return columns.reshape(-1)

    def _allocate(self, rank, *, initialize=False):
        self.rank = rank
        self.means = self.cp.zeros(rank, dtype=self.cp.float64)
        allocate = self.cp.zeros if initialize else self.cp.empty
        self.data = allocate((rank, math.prod(self.spectrum_shape)), dtype=self.cp.complex64)

    def build_slab_source(self, runtime, morph, energies, host_column, recorder):
        cp = self.cp
        nz, ny, nx = self.shape

        def view(first, stop):
            sliced = copy(morph)
            sliced.NumZYX = (stop-first,ny,nx)
            sliced.materials = {}
            for i, material in morph.materials.items():
                item = SimpleNamespace(**vars(material))
                for name,value in morph._material_array_fields(material).items():
                    setattr(item,name,value[first:stop])
                    self.counts["staged_input_bytes"] += getattr(item,name).nbytes
                sliced.materials[i] = item
            return sliced

        def mean_row(index, row, rank):
            if self.data is None:
                self._allocate(rank,initialize=True)
            if rank != self.rank:
                raise ValueError("Compact row rank changed between source slabs.")
            self.means[index] += row.sum(dtype=cp.float64)
            self.counts["mean_row_slabs"] += 1

        def fft_row(index, row, rank):
            if rank != self.rank:
                raise ValueError("Compact row rank changed between source slabs.")
            self._plane_fft(row,self.means[index],self.data[index].reshape(self.spectrum_shape),
                            first=first,row_first=0,count=stop-first)
            self.counts["transformed_row_slabs"] += 1

        # First pass obtains the same full-volume real-row means as the retained route.
        # The second pass places exactly the corresponding residual on the logical grid.
        reference = None
        for capture in (mean_row,fft_row):
            for first in range(0,nz,self.slab):
                stop = min(nz,first+self.slab)
                basis = spatial_basis(runtime,view(first,stop),cp,energies,host_column,recorder,capture=capture)
                if reference is None:
                    reference = basis
                elif not bool(cp.array_equal(basis.coefficients,reference.coefficients)):
                    raise ValueError("Compact optical coefficients changed between source slabs.")
            if capture is mean_row and self.rank:
                self.means /= nz*ny*nx
        if self.rank:
            for spectrum in self.data:
                columns = spectrum.reshape(self.spectrum_shape)
                columns[...] = self._axial_fft(columns)
            self.counts["transformed_rows"] = self.rank
        return reference

    def _fourier_rows(self, data, means, q):
        cp = self.cp
        qzyx = cp.ascontiguousarray(q[:, ::-1], dtype=cp.float64)
        rank = len(data)
        results = cp.empty((rank, len(q)), dtype=cp.complex128)
        launch = (((len(q)+3)//4, rank), (128,))
        stride = np.int64(data.shape[1])
        if self.mode == "native":
            mx, my = self.grid[2], self.grid[1]
            dims = cp.asarray((mx,my))
            lateral = cp.ascontiguousarray(cp.rint(q[:, :2]*dims*(self.pitch/(2*np.pi))), dtype=cp.int32)
            depth = cp.ascontiguousarray(q[:, 2]*self.pitch)
            self.native_gather(*launch, (data, lateral, depth, results, stride,
                              *map(np.int32, (len(q), *self.grid, self.by, self.bx+1))))
            self.counts["native_depth_terms"] += len(q)*rank*self.shape[0]
        else:
            first, weights = self._layout(qzyx)
            args = (data, first, weights, results, stride,
                    *map(np.int32, (len(q), *self.grid, *self.widths)))
            self.compact_gather(*launch, (*args, np.int32(self.by), np.int32(self.bx+1)))
            self.counts["stencil_visits"] += len(q)*rank*self.visits
            turn = qzyx * (self.pitch/(2*np.pi))
            integer = cp.rint(turn)
            residual = turn-integer
            sizes = cp.asarray(self.shape)
            signs = cp.where(((integer.astype(cp.int64)*(sizes-1)) % 2) == 0, 1., -1.)
            mean_box = cp.prod(signs*sizes*cp.sinc(sizes*residual)/cp.sinc(residual), axis=1)
        even = cp.asarray([n%2 == 0 for n in self.shape])
        # Native depth already has the exact occupied center.
        if self.mode == "native":
            even[0] = False
        results *= cp.exp((-1j*self.pitch/2)*cp.sum(qzyx*even, axis=1))
        if self.mode != "native":
            results += means[:, None] * mean_box
        self.counts.update(gather_tiles=1, gathered_row_rays=len(q)*rank)
        return results

    def capture(self, index, buffer, rank):
        cp = self.cp
        if self.rank == 0:
            self._allocate(rank)
        mean = self.means[index:index+1]
        mean[...] = 0 if self.mode == "native" else buffer.mean(dtype=cp.float64)
        self.data[index] = self._transform(buffer, mean[0])
        self.counts["transformed_rows"] += 1

    def bind(self, coefficients):
        self.coefficients = coefficients.astype(self.cp.complex128)
        self.receipt["rank"] = self.rank
        self.receipt["retained_transform_bytes"] = 0 if self.data is None else self.data.nbytes
        self.provenance = dict(method=self.route, executor=self.mode, occupied_zyx=self.shape,
                               logical_zyx=self.logical_shape, numerical_zyx=self.grid, row_policy=("two_pass_source_slabs" if self.slab_inputs else "build_each_real_row_once"),
                               ring_nodes=self.ring_nodes, rows=self.rank, precision="float32 FFT, complex128 gather and mix",
                               origin="voxel_center", widths=None if self.mode == "native" else self.widths,
                               beta=None if self.mode == "native" else BETA, spectrum_shape=self.spectrum_shape,
                               mean="raw_depth" if self.mode == "native" else "analytic_finite_box",
                               coverage="recorded_measurement_support",
                               kernel="xy_rfft_signed_depth" if self.mode == "native" else "registered_kb_v1",
                               cupy=self.cp.__version__)

    def start_energy(self, index):
        self.index = index
        self.counts["optical_energies"] += 1

    def tensor_tile(self, q, span, live):
        if self.rank == 0:
            return self.cp.zeros((6,len(q)), dtype=self.cp.complex128)
        rows = self._fourier_rows(self.data, self.means, q)
        self.counts["late_optical_mix"] += 1
        return self.coefficients[self.index] @ rows


@lru_cache
def _gather_kernels(cp):
    from pathlib import Path

    source = Path(__file__).with_name("_cupy_structure_fourier.cu").read_text()
    module = cp.RawModule(code=source, options=("-std=c++17",),
                          name_expressions=["gather_band<float>", "gather_depth<float>"])
    return module.get_function("gather_band<float>"), module.get_function("gather_depth<float>")
