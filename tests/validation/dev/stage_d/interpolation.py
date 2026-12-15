"""TD20. Independent complex point samples and square-pixel intensity quadrature."""
import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


SHAPE = np.array((40, 32, 28))  # XYZ throughout the oracle
VOXEL = 2.
STEP = 2 * np.pi / (SHAPE * VOXEL)
ENERGIES = (284.8, 310.)
X, Y, Z = np.eye(3)


def rays(energy, axis, degrees, ab):
    k = 2 * np.pi * energy / 1239.84197
    u, v, s = Rotation.from_rotvec(np.deg2rad(degrees)*axis).apply((X, Y, Z))
    a, b = np.moveaxis(ab, -1, 0)
    z = -k + np.sqrt(k*k-a*a-b*b)
    q = a[..., None]*u + b[..., None]*v + z[..., None]*s
    return q, s + q/k, k, u


class Object:
    """Sum of separable modulated boxes, stored as literal centered samples."""

    def __init__(self, variant):
        primary = np.array((9., 5., -2.)) * STEP
        terms = [(1., primary, SHAPE, np.zeros(3))]
        if variant != "isolated":
            lengths = np.array((28, 20, 18))
            shift = np.array((5, -3, 2))
            terms = [
                (1., primary, lengths, shift),
                (.54j, primary + STEP * [.47, -.36, .51], lengths, -shift),
                (2e-4, -primary/5, lengths, shift),
            ]
        translate = np.array((-1, 2, 1)) if variant == "translated" else np.zeros(3)
        self.terms = []
        for c, freq, lengths, shift in terms:
            factors, indices = [], []
            for n, L, G, i, move in zip(SHAPE, lengths, freq, shift + translate, translate):
                coords = np.arange(n) - (n-1)/2
                mask = abs(coords-i) <= (L-1)/2
                indices.append(coords[mask] * VOXEL)
                factors.append(np.exp(1j*G*(coords[mask]-move)*VOXEL))
            self.terms.append((c, indices, factors))

    def direct(self, q):
        amp = np.zeros(q.shape[:-1], complex)
        for c, coords, values in self.terms:
            factors = [
                np.exp(-1j*a[..., None]*r) @ f for a, r, f in zip(np.moveaxis(q, -1, 0), coords, values)
            ]
            amp += c * np.prod(factors, axis=0)
        return amp / np.prod(SHAPE)

    def fft(self, pad):
        shape = SHAPE * pad
        array = np.zeros(shape, complex)
        for c, coords, values in self.terms:
            origin = (shape - 1) / 2
            idx = [np.rint(r / VOXEL + o).astype(int) for r, o in zip(coords, origin)]
            array[np.ix_(*idx)] += c * np.einsum("i,j,k->ijk", *values)
        result = np.fft.fftshift(np.fft.fftn(array)) / np.prod(SHAPE)
        for axis, n in enumerate(shape):
            broadcast = [1, 1, 1]
            broadcast[axis] = n
            phase = np.exp(2j*np.pi*(np.arange(n)-n//2)*(n-1)/(2*n))
            result *= phase.reshape(broadcast)
        return result


def project(amp, out, k, e):
    return abs(amp)**2 * (1-(out @ e)**2) * (k*k/(4*np.pi))**2


def sample(spectrum, q, out, k, e, method):
    shape = np.array(spectrum.shape)
    logical = q / (2*np.pi/(VOXEL*shape)) + shape//2
    valid = np.all((logical >= 0) & (logical <= shape-1), axis=-1)
    logical = np.where(valid[..., None], logical, 0)
    lo = np.floor(logical).astype(int)
    hi = np.minimum(lo+1, shape-1)
    f = logical-lo
    if method == "nearest":
        picked = np.where(f < .5, lo, hi)
        val = project(spectrum[tuple(np.moveaxis(picked, -1, 0))], out, k, e)
    else:
        val = np.zeros(q.shape[:-1], complex if method == "amplitude" else float)
        for i, j, l in product((0, 1), repeat=3):
            choices = np.array((i, j, l))
            indices = np.where(choices, hi, lo)
            amp = spectrum[tuple(np.moveaxis(indices, -1, 0))]
            values = amp if method == "amplitude" else project(amp, out, k, e)
            val += np.prod(np.where(choices, f, 1-f), axis=-1)*values
        if method == "amplitude":
            val = project(val, out, k, e)
    return np.where(valid, val, np.nan)


def parent_trial(obj, q, k):
    """Parent two-z-endpoint rule. Exact parent XY addresses occur on its FFT grid."""
    lo = np.floor(q[..., 2]/STEP[2])
    f = q[..., 2]/STEP[2]-lo
    total = np.zeros(q.shape[:-1])
    for nz, weight in ((lo, 1-f), (lo+1, f)):
        endpoint = np.stack((q[..., 0], q[..., 1], nz * STEP[2]), axis=-1)
        a, b, z = np.moveaxis(endpoint, -1, 0)
        off_shell = (k*k-a*a)**2 + (a*b)**2 + (a*(k+z))**2
        total += weight*abs(obj.direct(endpoint)/(4*np.pi))**2*off_shell
    return total


def metrics(data, ref, ab):
    valid = np.isfinite(data) & np.isfinite(ref)
    data, ref, ab = data[valid], ref[valid], ab[valid]
    pt = ref.max()
    if pt <= 0:
        raise ValueError("The control has no signal")
    delta = data - ref
    def features(image):
        flux = image.sum()
        centroid = (image @ ab / flux) if flux > 0 else np.full(2, np.nan)
        # Equivalent circular FWHM from the area above the measured half-maximum.
        width = np.sqrt(np.count_nonzero((image > 0) & (image >= image.max()/2))/np.pi)*2
        return flux, centroid, width
    flux, center, width = features(data)
    flux0, center0, width0 = features(ref)
    outer = np.linalg.norm((ab-ab[np.argmax(ref)])/STEP[:2], axis=1) > 1.25
    return dict(L2=np.linalg.norm(delta)/np.linalg.norm(ref), max_peak=np.max(abs(delta))/pt,
                peak_ratio=data.max()/pt, missed=int(data.max() < pt/2),
                flux_bias=flux/flux0-1, centroid_nm_inv=np.linalg.norm(center-center0),
                fwhm_pixel_area_bias=width-width0,
                sidelobe_flux_bias=(data[outer].sum()-ref[outer].sum())/flux0)


def finite_pixels(obj, energy, axis, degrees, ab, order):
    nodes, w = np.polynomial.legendre.leggauss(order)
    total = np.zeros(ab.shape[:-1])
    for i, j in product(range(order), repeat=2):
        q, out, k, e = rays(energy, axis, degrees, ab + STEP[:2] * np.array((nodes[i], nodes[j]))/2)
        total += w[i]*w[j]*project(obj.direct(q), out, k, e)/4
    return total


def anisotropy(pair):
    return (pair[0]-pair[1]) / max(pair.sum(), 1e-40)


def measure(call):
    tracemalloc.start()
    start = perf_counter()
    result = call()
    elapsed = perf_counter()-start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak


def evaluate(folder):
    rows = []
    maps = {}
    base = np.stack(np.meshgrid(np.arange(6, 13), np.arange(2, 9)), axis=-1)
    for variant in ("isolated", "interference", "translated"):
        obj = Object(variant)
        spectra = {pad: measure(lambda: obj.fft(pad)) for pad in (1, 2, 4)}
        for energy, (axis, degrees), offset_direction in product(
            ENERGIES, ((Y, 0), (X, -13), (Y, 19)), ((1, 0), (0, 1), (1, 1)),
        ):
            for phase in range(17):
                xy = (base + np.array(offset_direction)*phase/16)*STEP[:2]
                # Equal-radius samples along the frame horizontal and vertical for A.
                radius = np.linalg.norm(xy[3, 3])
                ab = np.concatenate((xy.reshape(-1, 2), [[radius, 0], [0, radius]]))
                q, out, k, e = rays(energy, axis, degrees, ab)
                point, pt_time, pt_mem = measure(lambda: project(obj.direct(q), out, k, e))
                pixel, px_time, px_mem = measure(lambda: finite_pixels(obj, energy, axis, degrees, ab, 6))
                trials = {
                    "nearest": (1, "nearest"), "linear_intensity": (1, "intensity"),
                    "linear_amplitude": (1, "amplitude"), "pad2_amplitude": (2, "amplitude"),
                    "pad4_amplitude": (4, "amplitude"),
                }
                results = {name: measure(lambda: sample(spectra[pad][0], q, out, k, e, method))
                           for name, (pad, method) in trials.items()}
                if degrees == 0:
                    name = "parent_endpoint" if phase in (0, 16) else "parent_extension"
                    results[name] = measure(lambda: parent_trial(obj, q, k))
                common = dict(object=variant, energy_eV=energy, tilt_axis="x" if np.array_equal(axis, X) else "y",
                              degrees=degrees, dx=offset_direction[0], dy=offset_direction[1], offset_16=phase)
                for name, (result, runtime, peak) in results.items():
                    _, fft_s, fft_peak = spectra[trials[name][0]] if name in trials else (None, 0, 0)
                    for truth, reference, ref_s, ref_peak in (("point", point, pt_time, pt_mem),
                                                               ("pixel", pixel, px_time, px_mem)):
                        rows.append(dict(**common, method=name, oracle=truth, **metrics(result[:-2], reference[:-2], ab[:-2]),
                                         a_error=anisotropy(result[-2:])-anisotropy(reference[-2:]),
                                         a_reference=anisotropy(reference[-2:]), a_channel_sum=reference[-2:].sum(),
                                         query_s=runtime, query_peak_bytes=peak, fft_s=fft_s, fft_peak_bytes=fft_peak,
                                         oracle_s=ref_s, oracle_peak_bytes=ref_peak))
                if variant == "isolated" and phase == 8 and energy == ENERGIES[0] and offset_direction == (1, 1):
                    maps[degrees] = [z[:-2].reshape(base.shape[:2]) for z in
                                     (point, pixel, results["nearest"][0], results["linear_intensity"][0],
                                      results["linear_amplitude"][0], results["pad4_amplitude"][0])]
    with (folder/"td20.csv").open("w", newline="") as out:
        csv_writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    nearest = [r for r in rows if r["method"] == "nearest" and r["oracle"] == "point"]
    assert any(r["missed"] for r in nearest), "The nearest-neighbor missed-mode control did not trigger"
    obj = Object("interference")
    ab = np.array([[.54, .39], [.57, .43], [.65, .40]])
    low = finite_pixels(obj, ENERGIES[0], Y, 19, ab, 6)
    high = finite_pixels(obj, ENERGIES[0], Y, 19, ab, 12)
    np.testing.assert_allclose(low, high, rtol=5e-5, atol=1e-12)
    with (folder/"td20-pixel-quadrature.txt").open("w") as out:
        print("6x6 and 12x12 Gauss–Legendre pixel intensities", low, high, file=out)
    np.savez_compressed(folder/"td20-maps.npz", **{str(k): v for k, v in maps.items()})
    return rows, maps


def plot(folder, maps):
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 15})
    values = maps[19]
    peak = np.max(values)
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), layout="constrained")
    for ax, val, title in zip(axes.flat, values, ("Exact point", "Finite pixel", "Nearest",
                                                "Linear intensity", "Linear amplitude", "4× padded amplitude")):
        image = ax.imshow(val/peak, vmin=0, vmax=1, origin="lower", cmap="magma",
                          extent=(6*STEP[0], 13*STEP[0], 2*STEP[1], 9*STEP[1]))
        ax.set(xlabel="Transverse u (nm$^{-1}$)", ylabel="Transverse v (nm$^{-1}$)", title=title)
    fig.colorbar(image, ax=axes, label="Intensity / common maximum")
    fig.suptitle("Isolated Fourier mode at a half-pixel offset • 284.8 eV • +19° y tilt")
    fig.savefig(folder/"td20-interpolation.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, maps = evaluate(args.output)
    plot(args.output, maps)
