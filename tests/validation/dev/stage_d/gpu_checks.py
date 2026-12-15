"""Compare calibrated public GPU results to an independent signed NumPy FFT."""
import argparse
import ctypes
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.ndimage import map_coordinates

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology

from shapes import ENERGIES, HC, X, Y, Z, LAYERS, lamellar_sites, oracle, plate, rot


class NvmlMemory(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in ("total", "free", "used")]


class Peak:
    def __init__(self, uuid):
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        assert self.nvml.nvmlInit_v2() == 0
        assert self.nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self.handle)) == 0

    def used(self):
        memory = NvmlMemory()
        assert self.nvml.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)) == 0
        return memory.used

    def __enter__(self):
        self.samples = [self.used()]
        self.stop = Event()
        self.thread = Thread(target=self.sample)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.wait(.002):
            self.samples.append(self.used())

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.samples.append(self.used())


def materials(fields, contrasts, director=None):
    occupancy = sum(fields)
    materials = {}
    for i, (phi, contrast) in enumerate(zip(fields, contrasts), start=1):
        n = np.sqrt(1 + contrast * np.array([1., .82]))
        optics = {energy: [1-nn.real, nn.imag, 1-nn.real, nn.imag] for energy, nn in zip(ENERGIES, n)}
        orientation = {"S": SFieldMode.ISOTROPIC}
        if director is not None:
            optics = {energy: values[:2] + [0., 0.] for energy, values in optics.items()}
            orientation = {"S": np.ones_like(phi), "theta": np.full_like(phi, np.arccos(director[2])),
                           "psi": np.full_like(phi, np.arctan2(director[1], director[0]))}
        materials[i] = Material(i, phi, opt_constants=optics, **orientation)
    i = len(fields)+1
    materials[i] = Material(i, 1-occupancy, name="vacuum", energies=ENERGIES)
    return materials


def new_morph(fields, contrast, spacing, options=None, director=None, *, angles=(0, 0, 0)):
    kwargs = {} if options is None else {"backend_options": options}
    config = {"Energies": ENERGIES, "WindowingType": 0, "RotMask": 0, "EAngleRotation": angles}
    return Morphology(len(fields)+1, materials(fields, contrast, director), config=config,
                      PhysSize=spacing, create_cy_object=False, **kwargs)


def public_run(morph):
    result = morph.run(stdout=False, stderr=False)
    cp.cuda.get_current_stream().synchronize()
    return result


def timed(morph):
    start = perf_counter()
    output = public_run(morph)
    cold_public_s = perf_counter()-start
    warmed = []
    for _ in range(3):
        start = perf_counter()
        output = public_run(morph)
        warmed.append(perf_counter()-start)
    morph._set_private_backend_timing_segments(("energy",))
    peak = Peak(os.environ["CUDA_VISIBLE_DEVICES"])
    host_before = cp.get_default_pinned_memory_pool().n_free_blocks()
    cp.get_default_memory_pool().free_all_blocks()
    with peak:
        instrumented = public_run(morph)
    timing = dict(first_s=cold_public_s, warm_s=warmed, sampled_device_bytes=max(peak.samples)-peak.samples[0],
                  sample_count=len(peak.samples), pool_used=cp.get_default_memory_pool().used_bytes(),
                  pool_reserved=cp.get_default_memory_pool().total_bytes(),
                  pinned_pool_free_blocks_before=host_before, route=morph.backend_timings["execution"],
                  output_shape=output.shape)
    return instrumented, timing


def centered_fft(field):
    fft = np.fft.fftn(field)
    # Match the historical nearest-neighbor DC repair before shifting phase.
    fft[0, 0, 0] = np.mean([fft[idx] for idx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                                 (0, -1, 0), (0, 0, 1), (0, 0, -1))]).real
    fft = np.fft.fftshift(fft)
    for axis, n in enumerate(field.shape):
        dims = [1, 1, 1]
        dims[axis] = n
        phasor = np.exp(2j*np.pi*(n-1)/(2*n)*(np.arange(n)-n//2))
        fft *= phasor.reshape(dims)
    return fft


def project_oracle(outgoing, k, power, e, director):
    if director is None:
        dipole = 1-(outgoing@e)**2
    else:
        dipole = (e@director)**2 * (1-(outgoing@director)**2)
    return power*dipole*(k*k/(4*np.pi))**2


def compare(fields, contrast, spacing, angles, options, q, s, e, director=None, pad=None):
    morph = new_morph(fields, contrast, spacing, options, director, angles=angles)
    output, info = timed(morph)
    morph.release_runtime()
    if pad is not None:
        widths = [((target-n)//2, target-n-(target-n)//2) for target, n in zip(pad, fields[0].shape)]
        fields = [np.pad(f, widths) for f in fields]
    grids = [centered_fft(field.astype(float)) for field in fields]
    shape = np.array(fields[0].shape)
    for i, E in enumerate(ENERGIES):
        k = E*2*np.pi/HC
        coord = q[i][..., ::-1] * (spacing*shape/(2*np.pi)) + shape//2
        coord = np.where(abs(coord-np.rint(coord))<2e-10, np.rint(coord), coord)
        vec = s+q[i]/k
        coeff = np.asarray(contrast)*(1 if i==0 else .82)
        fft = sum(c*v for c, v in zip(coeff, grids))
        method = options.get("interpolation", "linear_intensity")
        if method == "linear_intensity":
            power_input, order = abs(fft)**2, 1
        else:
            power_input, order = fft, int(method != "nearest")
        interp = map_coordinates(power_input, np.moveaxis(coord, -1, 0), order=order,
                                 mode="constant", cval=np.nan, prefilter=False)
        power = interp if method == "linear_intensity" else abs(interp)**2
        expected = project_oracle(vec, k, power, e, director)
        observed = output.values[i]
        np.testing.assert_array_equal(np.isfinite(observed), np.isfinite(expected))
        good = np.isfinite(expected)
        err = observed[good]-expected[good]
        l2 = np.linalg.norm(err) / np.linalg.norm(expected[good])
        peak = abs(err).max() / expected[good].max()
        assert l2 <= 5e-5 and peak <= 3e-4, (method, l2, peak)
        info.setdefault("accuracy", []).append(dict(energy_eV=E, l2=l2, peak=peak, valid=int(good.sum())))
    info["geometry"] = json.loads(output.attrs["ray_geometry"])
    return output, info


def grating_fields(h, shape, slant=False):
    z, y, x = [h*(np.arange(n)-(n-1)/2) for n in shape]
    xx = ((x+20) % 40)-20
    within = (abs(y)<40)[None, :, None] & (abs(x)<100)[None, None, :]
    zz = (z+16)[:, None, None]
    xz = xx[None, None, :]
    fields = []
    for lo, hi, d1, d2, height, z0 in LAYERS:
        shift = (-.8 + .1*zz) if slant else 0
        t = zz-z0
        mask = (t>0)&(t<height)&(xz>lo+d1*t+shift)&(xz<hi+d2*t+shift)
        fields.append((mask & within).astype(np.float32))
    return fields


def grating_trials(results):
    contrast = (.03+.009j, .023+.015j)
    h, shape = 2., (26, 44, 100)
    fields = grating_fields(h, shape, True)
    for angle, method in ((-16., "nearest"), (16., "linear_intensity"), (16., "linear_amplitude")):
        u, v, s = rot(Y, angle).apply((X, Y, Z))
        uu, vv, nn = rot(Y, angle+6).apply((X, Y, Z))
        Ny, Nx = (7, 81)
        cx, cy = (40.4, 3.2)
        pitch = (1.8, 2.2)
        xy = np.stack(np.meshgrid((np.arange(Nx)-cx)*pitch[0], (np.arange(Ny)-cy)*pitch[1]), axis=-1)
        detector = dict(kind="physical", shape_yx=(Ny, Nx), pointing="following", distance_mm=150,
                        center_px=(cx, cy), pitch_mm=pitch, arm_axis_lab=tuple(Y), arm_angle_deg=6.)
        q = [plate(s, uu, vv, 150*nn, xy, E) for E in ENERGIES]
        for pad in (None, (50, 60, 180)):
            options = dict(k_in=s, detector=detector, interpolation=method)
            if pad is not None:
                options["virtual_3d_pad_to"] = pad
            _, info = compare(fields, contrast, h, (0, 0, 0), options, q, s, u, pad=pad)
            results[f"td21-{angle:g}-{method}-{pad}"] = info


def lamellar_trials(results, reference):
    for h, axis, angle, kind, tensor, wave in [
        (3., X, 23., "following", False, True), (1.5, X, 23., "following", False, True),
        (1.5, Y, -23., "following", False, True), (1.5, Y, 23., "fixed", True, True),
        (1.5, Y, 23., "fixed", False, False),
    ]:
        director = np.array([.8, .48, .36]) if tensor else None
        if tensor:
            director /= np.linalg.norm(director)
        R = rot(axis, angle)
        u, v, s = R.apply((X, Y, Z))
        n = int(72/h)
        xyz, values = lamellar_sites(h, X, wave)
        field = np.zeros((n, n, n), dtype=np.float32)
        coord = np.rint(xyz[:, ::-1]/h + (n-1)/2).astype(int)
        field[tuple(coord.T)] = np.clip(values/h**3, 0., 1.)
        detector = dict(kind="physical", shape_yx=(43, 43), distance_mm=150., pitch_mm=(2.2, 2.2), pointing=kind)
        q_axis = (np.arange(43)-21)*2.2
        xy = np.stack(np.meshgrid(q_axis, q_axis), axis=-1)
        a, b, c = (u, v, s) if kind == "following" else (X, Y, Z)
        queries = [plate(s, a, b, 150*c, xy, E) for E in ENERGIES]
        chi = (.04+.017j,)
        opts = dict(k_in=s, detector=detector, interpolation="linear_amplitude")
        output, info = compare([field], chi, h, (0, 0, 0), opts, queries, s, u, director)
        # Independent continuum difference, excluding DC repair and its interpolation stencil.
        for i, (E, q) in enumerate(zip(ENERGIES, queries)):
            F = ((reference.lamellar(q) if wave else reference.sphere(q)) / h**3)
            k = E*2*np.pi/HC
            expected = project_oracle(s+q/k, k, abs(F*chi[0]*(1 if i == 0 else .82))**2, u, director)
            good = np.isfinite(output.values[i]) & (np.linalg.norm(q, axis=-1) > .19)
            error = np.linalg.norm(output.values[i][good]-expected[good])/np.linalg.norm(expected[good])
            info["accuracy"][i]["continuum_outside_dc_l2"] = error
        results[f"td22-{h}-{tuple(axis)}-{angle:g}-{kind}-{tensor}-{wave}"] = info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--omitted-control", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.omitted_control:
        fields = grating_fields(2., (26, 44, 100))
        morph = new_morph(fields, (.03+.009j, .023+.015j), 2., angles=(0, 15, 180))
        _, results["omitted_options"] = timed(morph)
        morph.release_runtime()
    else:
        grating_trials(results)
        lamellar_trials(results, oracle(args.reference))
    args.output.write_text(json.dumps(results, indent=2)+"\n")
