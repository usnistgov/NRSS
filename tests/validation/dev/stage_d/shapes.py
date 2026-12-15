"""TD21 and TD22 independent shape, ray, and discretization comparisons."""
import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


X, Y, Z = np.eye(3)
ENERGIES = (284.8, 310.)
PERIOD = 40.
ORDERS = np.arange(-4, 5) * (2*np.pi/PERIOD)
STEPS = (2., 1., .5, .25)
LAYERS = ((-9., 9., .125, -.125, 24., 0.), (-6., 6., .25, -.25, 8., 24.))
SLANTED = ((-10., 8., .21, -.04, 24., 0.), (-4.96, 7.04, .33, -.17, 8., 24.))
ROCKING = np.arange(-30., 31., 3.)
HC = 1239.84197


def oracle(path):
    spec = spec_from_file_location("packet_geometry", path)
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference


def write_table(folder, filename, rows):
    with (folder/filename).open("w", newline="") as stream:
        table = csv.DictWriter(stream, rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def rot(axis, angle):
    return Rotation.from_rotvec(np.deg2rad(angle)*np.asarray(axis))


def shell(s, u, v, ab, energy):
    k = energy*2*np.pi/HC
    a, b = np.moveaxis(ab, -1, 0)
    w = np.sqrt(k*k-a*a-b*b)-k
    return a[..., None]*u+b[..., None]*v+w[..., None]*s


def plate(s, u, v, center, xy, energy):
    p = center + xy[..., 0, None]*u + xy[..., 1, None]*v
    o = p / np.linalg.norm(p, axis=-1, keepdims=True)
    return (energy*2*np.pi/HC)*(o-s)


def matched_xy(q, u, v, s, distance, energy):
    k = energy*2*np.pi/HC
    return distance*np.stack((q @ u, q @ v), axis=-1)/(k+q @ s)[..., None]


def stack_exact(reference, q, layers, weights, reverse=False):
    qx, qy, qz = np.moveaxis(q, -1, 0)
    phase = 1
    if reverse:
        qz, phase = -qz, np.exp(-1j*32*qz)
    amp = sum(w*reference.trapezoid(qx, qz, *layer) for w, layer in zip(weights, layers))
    pitch = np.sum(np.exp(-1j * qx[..., None] * PERIOD*np.arange(-2, 3)), axis=-1)
    return amp * pitch * (80*np.sinc(80*qy/(2*np.pi))) * phase


def cross_section(spacing, layer, reverse=False):
    left, right, l_slope, r_slope, h, z0 = layer
    x = np.arange(-12+spacing/2, 12, spacing)
    z = np.arange(spacing/2, h, spacing)
    xx, zz = np.meshgrid(x, z)
    inside = (xx > left+l_slope*zz)&(xx < right+r_slope*zz)
    z = z0+zz[inside]
    return np.stack((xx[inside], 32-z if reverse else z), axis=1)


def stack_direct(q, spacing, layers, weights, reverse=False):
    orig_shape = q.shape[:-1]
    qx, qy, qz = q.reshape(-1, 3).T
    qxz = np.array([qx, qz]).T
    amp = np.zeros(qx.shape, complex)
    for w, layer in zip(weights, layers):
        sites = cross_section(spacing, layer, reverse)
        for lo in range(0, len(qx), 256):
            region = slice(lo, lo+256)
            amp[region] += w * np.exp(-1j * (qxz[region] @ sites.T)).sum(axis=1) * spacing**2
    array_factor = np.exp(-1j * qx[:, None]*(PERIOD * np.arange(-2, 3))).sum(axis=1)
    y = np.arange(-40+spacing/2, 40, spacing)
    y_factor = np.exp(-1j * qy[:, None]*y).sum(axis=1) * spacing
    return (amp*array_factor*y_factor).reshape(orig_shape)


def residual(actual, exact):
    denom = np.linalg.norm(exact)
    return float(np.linalg.norm(actual-exact)/denom), float(abs(actual-exact).max()/abs(exact).max())


def grating(reference, folder):
    a = np.r_[ORDERS, .5*ORDERS[-1]+.073, 1e-12]
    b = np.r_[np.zeros(len(ORDERS)), .014, 1e-12]
    ab = np.stack((a, b), axis=1)
    panel_angles = np.arange(-32., 33., 2.)
    records, maps = [], []
    np.testing.assert_allclose(stack_exact(reference, np.zeros((1, 3)), LAYERS, (1, 1)), 176000)
    for energy, (variant, layers, weights, reverse) in product(
        ENERGIES, (("stack", LAYERS, (1, 1), False), ("slant", SLANTED, (1, .8+.3j), False),
                   ("reversed", SLANTED, (1, .8+.3j), True)),
    ):
        for angle in ROCKING:
            u, v, s = rot(Y, angle).apply((X, Y, Z))
            recip = shell(s, u, v, ab, energy)
            physical = plate(s, u, v, 150*s, matched_xy(recip, u, v, s, 150, energy), energy)
            np.testing.assert_allclose(physical, recip, atol=2e-15)
            if variant == "slant" and energy == ENERGIES[0] and angle == 0:
                original = stack_exact(reference, recip, layers, weights)
                for indexes, sign in (([0, 1, 2], (1, 1, -1)), ([2, 1, 0], (1, 1, 1))):
                    assert residual(stack_exact(reference, recip[:, indexes]*sign, layers, weights),
                                    original)[0] > .1
            # A rigid arm mounted about laboratory +y, with uniform physical pixels.
            arm = rot(Y, angle + 8.)
            U, V, N = arm.apply((X, Y, Z))
            offsets = np.stack((panel_angles*2.1, np.full(len(panel_angles), .3)), axis=1)
            mounted = plate(s, U, V, 150*N, offsets, energy)
            for kind, q in (("reciprocal", recip), ("mounted", mounted)):
                exact = stack_exact(reference, q, layers, weights, reverse)
                for spacing in STEPS:
                    start = perf_counter()
                    observed = stack_direct(q, spacing, layers, weights, reverse)
                    elapsed = perf_counter()-start
                    l2, peak = residual(observed, exact)
                    for p, (q_xyz, aa, bb) in enumerate(zip(q, exact, observed)):
                        records.append(dict(variant=variant, energy_eV=energy, rocker_deg=angle, detector=kind,
                                            voxel_nm=spacing, pixel=p, qx=q_xyz[0], qy=q_xyz[1], qz=q_xyz[2],
                                            exact_re=aa.real, exact_im=aa.imag, sampled_re=bb.real, sampled_im=bb.imag,
                                            relative_l2=l2, peak_normalized=peak, direct_s=elapsed))
                    if variant == "slant" and energy == ENERGIES[0] and spacing == STEPS[-1]:
                        maps.append((angle, kind, exact.copy(), observed.copy()))
    write_table(folder, "td21-rocking.csv", records)
    for variant in ("stack", "slant", "reversed"):
        fine = max(row["relative_l2"] for row in records if row["voxel_nm"] == STEPS[-1] and row["variant"] == variant)
        coarse = max(row["relative_l2"] for row in records if row["voxel_nm"] == STEPS[0] and row["variant"] == variant)
        assert fine < coarse and fine < .015, (variant, fine, coarse)
    return maps


def lamellar_sites(step, axis, wave):
    coords = np.arange(-36+step/2, 36, step)
    z, y, x = np.meshgrid(coords, coords, coords, indexing="ij", sparse=True)
    active = x*x+y*y+z*z <= 36**2
    iz, iy, ix = np.nonzero(active)
    xyz = np.stack((coords[ix], coords[iy], coords[iz]), axis=1)
    phi = np.ones(len(xyz))
    if wave:
        g = 2*np.pi/12
        phase = (xyz @ axis)*g
        phi.fill(.5)
        for j in range(1, 22, 2):
            c = np.sin(np.pi*j/2)/(np.pi*j)*np.exp(-.5*(.9*j*g)**2)
            phi += 2*c*np.cos(j*phase)
    return xyz, phi*step**3


def sphere_direct(q, step, axis, wave):
    sites, phi = lamellar_sites(step, axis, wave)
    return np.array([np.exp(-1j * (sites @ pixel)) @ phi for pixel in q])


def vector_factor(q, s, e, energy, director=None):
    out = s + q / (energy*2*np.pi/HC)
    if director is None:
        return 1-(out @ e)**2
    return (e @ director)**2 * (1-(out @ director)**2)


def lamellar(reference, folder):
    axis_values = np.linspace(-.66, .66, 23)
    cuts = np.concatenate((axis_values[:, None]*[1, 0], axis_values[:, None]*[0, 1],
                           [[.49, -.08], [-.33, .29], [.61, .19]]))
    grid = np.linspace(-.68, .68, 103)
    ab = np.stack(np.meshgrid(grid, grid), axis=-1)
    records, maps = [], {}
    director = np.array([.8, .48, .36])
    director /= np.linalg.norm(director)
    for axis, angle in ((X, 0), (X, -23), (X, 23), (Y, -23), (Y, 23), (Y, -37), (Y, 37)):
        R = rot(axis, angle)
        u, v, s = R.apply((X, Y, Z))
        e = u
        wave_axis = R.inv().apply(X)
        rotated_director = R.inv().apply(director)
        label = ("x" if np.array_equal(axis, X) else "y", angle)
        for energy, model in product(ENERGIES, ("sphere", "lamellar", "tensor")):
            fun = reference.sphere if model == "sphere" else reference.lamellar
            wave = model != "sphere"
            kwargs = {} if not wave else {"u": wave_axis}
            a = director if model == "tensor" else None
            a_inv = rotated_director if a is not None else None
            for kind in ("following", "fixed"):
                if kind == "following":
                    q = shell(s, u, v, cuts, energy)
                    qi = shell(Z, X, Y, cuts, energy)
                else:
                    mount = rot(Y, 8)
                    U, V, N = mount.apply((X, Y, Z))
                    q = plate(s, U, V, 150*N, 75*cuts, energy)
                    qi = plate(Z, *R.inv().apply((U, V)), 150*R.inv().apply(N), 75*cuts, energy)
                np.testing.assert_allclose(qi, R.inv().apply(q), atol=2e-15)
                f = vector_factor(q, s, e, energy, a)
                fi = vector_factor(qi, Z, X, energy, a_inv)
                truth = fun(q)
                truth_rot = fun(qi, **kwargs)
                np.testing.assert_allclose(truth*f, truth_rot*fi, atol=2e-8, rtol=1e-10)
                for spacing in (3., 1.5, .75):
                    start = perf_counter()
                    voxels = sphere_direct(qi, spacing, wave_axis, wave)
                    l2, peak = residual(voxels*fi, truth*f)
                    time = perf_counter()-start
                    for pixel, (aa, bb) in enumerate(zip(abs(truth)**2*f, abs(voxels)**2*fi)):
                        records.append(dict(tilt_axis=label[0], degrees=angle, detector=kind, model=model,
                                            energy_eV=energy, voxel_nm=spacing, pixel=pixel, exact=aa,
                                            voxels=bb, relative_amp_l2=l2, peak_amp_residual=peak, direct_s=time))
                if energy == ENERGIES[0]:
                    if kind == "following":
                        q_grid = shell(s, u, v, ab, energy)
                    else:
                        q_grid = plate(s, U, V, 150*N, ab*75, energy)
                    maps[(*label, model, kind)] = abs(fun(q_grid))**2*vector_factor(q_grid, s, e, energy, a)
    write_table(folder, "td22-cuts.csv", records)
    focused = lambda ax, ang: maps[ax, ang, "lamellar", "following"]
    np.testing.assert_allclose(focused("x", 0), focused("x", 23), atol=.001, rtol=1e-10)
    # Evaluate away from the dominating forward beam.
    outside = abs(ab[..., 0])>.32
    assert residual(focused("y", 23)[outside], focused("x", 0)[outside])[0] > .1
    assert residual(maps["x", 23, "tensor", "following"][outside],
                    maps["x", 0, "tensor", "following"][outside])[0] > .1
    return maps


def plots(folder, grating_maps, sphere_maps):
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 15})
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 10.8), layout="constrained")
    for i, kind in enumerate(("reciprocal", "mounted")):
        rows = [(t, a, b) for t, key, a, b in grating_maps if key == kind]
        t, exact, voxels = zip(*rows)
        exact, voxels = np.asarray(exact), np.asarray(voxels)
        peak = abs(exact).max()
        data = np.log10(np.maximum(abs(exact)**2 / peak**2, 1e-8))
        image = axes[i, 0].imshow(data.T, origin="lower", aspect="auto", cmap="magma",
                                  vmin=-8, vmax=0, extent=(min(t), max(t), 0, data.shape[1]-1))
        axes[i, 0].set(title=f"{kind.title()} detector", xlabel="Rocking angle (°)", ylabel="Sample index")
        fig.colorbar(image, ax=axes[i, 0], label="log₁₀ normalized intensity")
        for color, column in zip(("xkcd:bright red", "xkcd:bright blue", "xkcd:frog green"), (2, 5, 8)):
            err = abs(voxels[:, column]-exact[:, column])/peak
            axes[i, 1].semilogy(t, err, marker=".", color=color, label=f"Sample {column}")
        axes[i, 1].set(xlabel="Rocking angle (°)", ylabel="Complex amplitude residual / peak")
        axes[i, 1].legend(frameon=False)
    fig.suptitle("Slanted finite grating • 284.8 eV • 0.25 nm voxels")
    fig.savefig(folder/"td21-rocking.png", dpi=100)
    plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(19.2, 10.8), layout="constrained", sharex=True, sharey=True)
    cases = (("x", 0), ("x", 23), ("y", -23), ("y", 23))
    panels = (("lamellar", "following"), ("tensor", "following"), ("lamellar", "fixed"))
    peak = max(m.max() for m in sphere_maps.values())
    for i, (model, detector) in enumerate(panels):
        for j, (axis, angle) in enumerate(cases):
            values = sphere_maps[axis, angle, model, detector]
            image = axes[i, j].imshow(np.log10(np.maximum(values/peak, 1e-7)), origin="lower",
                                      extent=(-.68, .68, -.68, .68), cmap="magma", vmin=-7, vmax=0)
            if i == 0:
                axes[i, j].set_title(f"{angle:+d}° about {axis}")
            if i == 2:
                axes[i, j].set_xlabel("Panel u setting (nm$^{-1}$ equivalent)")
            if j == 0:
                axes[i, j].set_ylabel(f"{model.title()}, {detector}\nPanel v setting")
    fig.colorbar(image, ax=axes, label="log₁₀ intensity / common maximum")
    fig.suptitle("Lamellar sphere under beam and detector rotations • 284.8 eV")
    fig.savefig(folder/"td22-lamellar.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = oracle(args.reference)
    grating_maps = grating(reference, args.output)
    sphere_maps = lamellar(reference, args.output)
    plots(args.output, grating_maps, sphere_maps)
