"""Private dense Fourier form-factor trial for finite physical detector panels."""

from collections import Counter
from contextlib import contextmanager
from functools import lru_cache, partial
import math
from pathlib import Path
import time

import numpy as np

from ._cupy_structure import _trial_sampler


METHOD = "kb2w8"
RATIO = 2.0
WIDTH = 8
BETA = 18.4


@lru_cache
def _kernels(cp):
    module = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(),
                          options=("-std=c++17",), name_expressions=["gather<float>"])
    pack = cp.ElementwiseKernel(
        "raw R field, raw double pz, raw double py, raw double px, double mean, "
        "int32 nz, int32 ny, int32 nx, int32 oz, int32 oy, int32 ox, int32 mz, int32 my, int32 mx",
        "T padded",
        """
        const int lz = i / (my * mx), ly = i / mx % my, lx = i % mx;
        const int z = (lz + oz) % mz;
        const int y = (ly + oy) % my, x = (lx + ox) % mx;
        padded = (z < nz && y < ny && x < nx)
            ? (field[(z * ny + y) * nx + x] - mean) * pz[z] * py[y] * px[x] : 0;
        """,
        "sf_fourier_centered_real_row",
    )
    return module.get_function("gather<float>"), pack


@lru_cache
def _preweight(n, m, w, beta):
    if beta is None or w == 1:
        return np.ones(n)
    roots, weights = np.polynomial.legendre.leggauss(64)
    nodes = roots * (w/2)
    kernel = np.i0(beta * np.sqrt(1-roots**2)) / np.i0(beta)
    phase = (2*np.pi/m) * np.multiply.outer(np.arange(n)-n//2, nodes)
    denominator = np.cos(phase) @ (weights * kernel * (w/2))
    if np.any(denominator <= 0):
        raise ValueError("Fourier trial kernel has a nonpositive preweight denominator.")
    return 1/denominator



@contextmanager
def use_sampler(*, mode="dense", method=METHOD, precision="mixed", schedule="reuse",
                fused=True, z_only=False, mean_split=True, profile=False, receipt=None):
    """Force the measured trial locally. Default NRSS callers retain exact."""
    if (mode, method, precision, schedule, fused, z_only, mean_split) != (
        "dense", METHOD, "mixed", "reuse", True, False, True,
    ):
        raise ValueError("This trial supports one dense, mixed-precision finite panel method.")
    result = {} if receipt is None else receipt
    token = _trial_sampler.set(partial(_Sampler, profile=profile, receipt=result))
    try:
        yield result
        if "route" not in result:
            raise ValueError("The requested observation never entered finite physical point sampling.")
    finally:
        _trial_sampler.reset(token)


class _Sampler:
    def __init__(self, cp, basis, plan, available, exact_route, *, profile, receipt):
        if plan.rays.detector.kind != "physical" or any(g.n_angles for g in plan.grid.values()):
            raise ValueError("The dense Fourier trial requires a finite physical point panel.")
        self.cp = cp
        self.rows = basis.values
        self.shape = self.rows.shape[1:]
        self.rank = len(self.rows)
        self.profile = profile
        self.counts = Counter()
        self.times = Counter()
        self.route = "fourier_dense_" + METHOD
        self.pitch = plan.rays.voxel_nm
        grid = tuple(1 if n == 1 else 2*math.ceil(n*RATIO/2) for n in self.shape)
        self.grid = grid
        self.widths = tuple(1 if n == 1 else WIDTH for n in self.shape)
        self.spectrum_shape = (grid[0],grid[1],grid[2]//2+1)
        self.visits = math.prod(self.widths)
        self.provenance = dict(method=self.route, executor="dense_r2c", precision="float32 FFT, complex128 mix",
                               occupied_zyx=self.shape, logical_zyx=plan.rays.fft_shape, numerical_zyx=grid,
                               widths=self.widths, beta=BETA, rows=self.rank, origin="voxel_center",
                               mean="analytic_finite_box", coverage="recorded_measurement_support",
                               kernel="registered_kb_v1", cupy=cp.__version__)
        slots = math.prod(self.spectrum_shape)
        retained = 8*self.rank*slots
        workspace = 4*math.prod(grid) + 32*slots + 2**20
        per_ray = max(256,self.rank*32+192)
        self.tile = min(4096,(available-retained-workspace)//per_ray)
        if self.tile < 1:
            raise ValueError(f"Fourier row transforms and one tile need "
                             f"{retained+workspace+per_ray} bytes. Available: {available}.")
        receipt.update(route=self.route,exact_route=exact_route,mode="dense",method=METHOD,schedule="reuse",
                       precision="mixed",fused=True,shape=self.shape,logical_shape=grid,widths=self.widths,
                       pitch=self.pitch,budget_bytes=available,rank=self.rank,preflight_bytes=retained+workspace,
                       max_tile=self.tile,retained_transform_bytes=retained,full_logical_real_allocation=True,
                       counters=self.counts,profiled_seconds=self.times)
        with self._stage("setup"):
            self.gather,self.pack = _kernels(cp)
            self.coefficients = basis.coefficients.astype(cp.complex128)
            self.means = self.rows.mean(axis=(1,2,3),dtype=cp.float64)
            weights = [_preweight(n,m,w,BETA) for n,m,w in zip(self.shape,grid,self.widths,strict=True)]
            receipt["preweight_max_per_axis"] = [float(v.max()) for v in weights]
            self.preweights = tuple(cp.asarray(v) for v in weights)
            self.kernel_normalizer = float(np.i0(BETA))
        self.data = self._transform()
    @contextmanager
    def _stage(self, name):
        if not self.profile:
            yield
            return
        self.cp.cuda.Device().synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.cp.cuda.Device().synchronize()
            self.times[name] += time.perf_counter()-start


    def _transform(self):
        cp = self.cp
        # Place integer-centered occupied rows on the periodic logical grid.
        offsets = tuple(n//2 for n in self.shape)
        shape_args = tuple(map(np.int32, (*self.shape, *offsets, *self.grid)))
        out = cp.empty((self.rank, *self.spectrum_shape), dtype=cp.complex64)
        with self._stage("source_transforms"):
            for i, row in enumerate(self.rows):
                staging = cp.empty(self.grid, dtype=cp.float32)
                self.pack(row, *self.preweights, self.means[i], *shape_args, staging)
                out[i] = cp.fft.rfftn(staging, axes=(0,1,2))
                del staging
                self.counts["rfft3_rows"] += 1
            self.counts["transform_builds"] += 1
        return out.reshape(self.rank,math.prod(self.spectrum_shape))

    def start_energy(self,index):
        self.index=index
        self.counts["optical_energies"] += 1

    def _layout(self,qzyx):
        from cupyx.scipy.special import i0

        cp=self.cp
        u=qzyx*cp.asarray(self.grid)*(self.pitch/(2*np.pi))
        first,weights=[],[]
        for axis,w in enumerate(self.widths):
            coordinate=u[:,axis]
            if w == 1:
                first.append(cp.rint(coordinate).astype(cp.int32))
                weights.append(cp.ones((len(u),1),dtype=cp.float64))
                continue
            low=cp.floor(coordinate).astype(cp.int32)+(1-w//2)
            delta=coordinate[:,None]-(low[:,None]+cp.arange(w))
            first.append(low)
            weights.append(i0(BETA*cp.sqrt(cp.maximum(0.,1-(2*delta/w)**2)))/self.kernel_normalizer)
        return cp.stack(first,axis=1),cp.concatenate(weights,axis=1)

    def _sample(self,q):
        cp=self.cp
        if self.rank == 0:
            self.counts["zero_rank_tiles"] += 1
            return cp.zeros((6,len(q)),dtype=cp.complex128)
        with self._stage("node_planning"):
            qzyx=cp.ascontiguousarray(q[:,::-1],dtype=cp.float64)
            first,weights=self._layout(qzyx)
        with self._stage("gather"):
            sampled=cp.empty((self.rank,len(q)),dtype=cp.complex128)
            self.gather(((len(q)+3)//4,self.rank),(128,),
                        (self.data,first,weights,sampled,np.int64(self.data.shape[1]),
                         *map(np.int32,(len(q),*self.grid,*self.widths))))
            # Even occupied counts retain a half voxel of phase at continuous q.
            phase=cp.exp((-1j*self.pitch/2)*cp.sum(qzyx*cp.asarray([n%2 == 0 for n in self.shape]),axis=1))
            sampled*=phase
            turn=qzyx*(self.pitch/(2*np.pi))
            integer=cp.rint(turn)
            residual=turn-integer
            ns=cp.asarray(self.shape)
            signs=cp.where(((integer.astype(cp.int64)*(ns-1))%2)==0,1.,-1.)
            # The fluctuation went through the FFT. Restore the raw finite mean.
            box=cp.prod(signs*ns*cp.sinc(ns*residual)/cp.sinc(residual),axis=1)
            sampled+=self.means[:,None]*box
        with self._stage("late_optical_mix"):
            tensor=self.coefficients[self.index]@sampled
        self.counts.update(gather_tiles=1,rays=len(q),stencil_visits=len(q)*self.visits*self.rank,
                           late_optical_mix=1)
        return tensor

    def __call__(self, q):
        """Return six signed complex channels in the untouched solver's ordering."""
        if len(q) <= self.tile:
            return self._sample(q)
        output = self.cp.empty((6, len(q)), dtype=self.cp.complex128)
        for start in range(0, len(q), self.tile):
            span = slice(start, start+self.tile)
            output[:, span] = self._sample(q[span])
        return output
