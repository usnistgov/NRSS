"""Run a fixed-panel tilt scan and intrinsic Fourier sections of one specimen."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from NRSS import SFieldMode
from NRSS.morphology import Material, Morphology
from NRSS.observations import pose_q

ENERGY = 285.
PITCH = 2.
OCCUPIED = (17, 31, 49)
LOGICAL = (68, 31, 98)
STOP_MM = .75
SLAB_HALF_WIDTH = .035
EDGES = np.linspace(-.38, .38, 77)


def materials():
    z, y, x = np.indices(OCCUPIED, dtype=np.float32)
    blade = np.abs(x - 10 - .5*z) < 2.5
    short_blade = (np.abs(x - 34 + .25*z) < 3.) & (z < 12.)
    fraction = (.8 * (blade | short_blade) * np.exp(-((y-17)/9)**2)).astype(np.float32)
    return {
        1: Material(1, fraction, SFieldMode.ISOTROPIC, energies=[ENERGY],
                    opt_constants={ENERGY: [.01, .002, .01, .002]}),
        2: Material(2, 1-fraction, name="vacuum", energies=[ENERGY]),
    }


def expose(fields, **options):
    m = Morphology(2, fields, PhysSize=PITCH, backend_options={
        "virtual_3d_pad_to": LOGICAL, "interpolation": "linear_amplitude", **options,
    }, config={"Energies": [ENERGY], "EAngleRotation": [0., 1., 0.], "WindowingType": 0})
    try:
        return m.run(stdout=False, stderr=False)
    finally:
        m.release_runtime()


def measured_xz(stack, edges=EDGES):
    """Average uniform-weight hits in a signed specimen qy slab, keeping the counts."""
    shape = (len(edges)-1, len(edges)-1)
    summed, hits = np.zeros(shape), np.zeros(shape, dtype=np.int64)
    u, v = np.meshgrid(stack.u_mm, stack.v_mm)
    unblocked = np.hypot(u, v) >= STOP_MM
    for index in range(stack.sizes["pose"]):
        q = pose_q(stack, pose_index=index)
        image = stack.isel(energy=0, pose=index).values
        select = unblocked & np.isfinite(image) & (np.abs(q[..., 1]) <= SLAB_HALF_WIDTH)
        points = q[select]
        step, *_ = np.histogram2d(points[:, 2], points[:, 0], bins=(edges, edges), weights=image[select])
        count, *_ = np.histogram2d(points[:, 2], points[:, 0], bins=(edges, edges))
        summed += step
        hits += count.astype(np.int64)
    mean = np.full(shape, np.nan)
    np.divide(summed, hits, out=mean, where=hits > 0)
    return mean, hits


def main(output):
    fields = materials()
    degrees = np.linspace(-65., 65., 53)
    stack = expose(fields, sample_rotation_axis=(0., 1., 0.), sample_rotation_angles=degrees,
                   polarization=(0., 1., 0.), detector=dict(kind="physical", pointing="fixed",
                   distance_mm=100., pitch_mm=(.75, .35), shape_yx=(19, 93)))
    assert np.array_equal(stack.angle_deg, degrees)
    measured, hits = measured_xz(stack)
    assert (hits > 0).any() and (hits == 0).any()
    assert np.array_equal(np.isfinite(measured), hits > 0)
    # Mask a large-qz point inaccessible to these rays even though the
    # intrinsic section can sample it.
    assert hits[-1, hits.shape[1]//2] == 0
    q = (EDGES[1:] + EDGES[:-1]) / 2
    xz = expose(fields, detector=dict(kind="fourier_section", plane="xz", qx=q, qz=q, quantity="tensor"))
    xy = expose(fields, detector=dict(kind="fourier_section", plane="xy", qx=q, qy=q, quantity="scalar_power"))
    # Pack real and imaginary parts separately for a portable lossless tensor export.
    tensor = xz.values
    output.mkdir(parents=True, exist_ok=True)
    path = output / "born_observations.npz"
    np.savez_compressed(path, energy=xz.energy.values, qx=q, qz=q, component=xz.component.values,
                        tensor_real=tensor.real, tensor_imag=tensor.imag,
                        tensor_attrs=json.dumps(xz.attrs), measured_xz=measured, hits=hits,
                        xy_power=xy.values, xy_qy=xy.qy.values, edges=EDGES, poses=degrees,
                        u_mm=stack.u_mm.values, v_mm=stack.v_mm.values, detector=stack.values,
                        ray_geometry=stack.attrs["ray_geometry"])
    with np.load(path, allow_pickle=False) as data:
        reconstructed = np.empty_like(tensor)
        reconstructed.real, reconstructed.imag = data["tensor_real"], data["tensor_imag"]
        np.testing.assert_array_equal(reconstructed, tensor)
        saved_section = json.loads(json.loads(data["tensor_attrs"].item())["fourier_section"])
        assert saved_section["origin"] == "occupied_voxel_center"

    step = 2*np.pi / (np.asarray(LOGICAL) * PITCH)
    signed_range = np.c_[-(np.asarray(LOGICAL)//2)*step, ((np.asarray(LOGICAL)-1)//2)*step]
    order_qx = .14
    info = dict(energy_eV=ENERGY, occupied_zyx=OCCUPIED, logical_zyx=LOGICAL,
                dq_zyx_nm_inv=step.tolist(), axes_range_zyx_nm_inv=signed_range.tolist(),
                mask_fraction=float((~np.isfinite(stack.values)).mean()),
                empty_regrid_fraction=float((hits == 0).mean()),
                order_qx_nm_inv=order_qx,
                order_distance_from_x_bin=float(abs(order_qx/step[-1] - round(order_qx/step[-1]))),
                section_origin=saved_section["origin"],
                section_origin_index_zyx=saved_section["origin_index_zyx"],
                pose_calibration=json.loads(stack.attrs["ray_geometry"])["detector"])
    (output / "sampling.json").write_text(json.dumps(info, indent=2) + "\n")

    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 15})
    fig, axs = plt.subplots(2, 3, figsize=(19.2, 10.8), layout="constrained")
    arrays = [stack.isel(energy=0, pose=i).values for i in (0, len(degrees)//2, len(degrees)-1)]
    extent = [stack.u_mm[0].item(), stack.u_mm[-1].item(),
              stack.v_mm[0].item(), stack.v_mm[-1].item()]
    panel_peak = np.nanmax(stack.values)
    for ax, image, theta in zip(axs[0], arrays, degrees[[0, len(degrees)//2, -1]]):
        p = ax.imshow(image, extent=extent, origin="lower", aspect="auto", cmap="magma",
                      norm=LogNorm(panel_peak*1e-5, panel_peak))
        ax.set(title=f"{theta:+.1f}° about Y", xlabel="u (mm)", ylabel="v (mm)")
    fig.colorbar(p, ax=axs[0], label="Detector intensity (NRSS ray units)")
    k = 2*np.pi*ENERGY/1239.84197
    tensor_power = (k*k/(4*np.pi))**2 * np.abs(xz.sel(component="xx").values[0])**2
    intrinsic_peak = max(np.nanmax(tensor_power), np.nanmax(xy.values))
    labels = [("Measured XZ", "$q_z$"), ("Intrinsic XZ", "$q_z$"), ("Intrinsic XY", "$q_y$")]
    for ax, image, (title, ordinate), peak in zip(
        axs[1], (measured, tensor_power, xy.values[0]), labels,
        (np.nanmax(measured), intrinsic_peak, intrinsic_peak),
    ):
        p = ax.pcolormesh(EDGES, EDGES, image, cmap="magma", norm=LogNorm(peak*1e-5, peak))
        ax.set(title=title, xlabel="$q_x$ (nm$^{-1}$)", ylabel=f"{ordinate} (nm$^{{-1}}$)")
        fig.colorbar(p, ax=ax, label="NRSS ray units" if title == "Measured XZ" else "Scalar power (nm²)")
    fig.suptitle(f"Fixed-panel tilt scan · {ENERGY:.1f} eV · laboratory $E$ along Y", fontsize=19)
    fig.savefig(output / "pose_and_intrinsic.png", dpi=100)
    plt.close(fig)
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
