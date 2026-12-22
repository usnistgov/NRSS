"""Geometry of the opt-in Born observation results."""
import json

import numpy as np

def axis_rotations(axis, radians):
    """Active right-handed rotations, applied as row-vector inverse maps."""
    x, y, z = axis
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)), dtype=np.float64)
    angle = np.asarray(radians, dtype=np.float64)[:, None, None]
    cosine = np.cos(angle)
    return cosine * np.eye(3) + (1 - cosine) * np.outer(axis, axis) + np.sin(angle) * cross


def pose_q(result, *, energy_index=0, pose_index=0, rows=slice(None), columns=slice(None)):
    """Reconstruct specimen XYZ q in nm⁻¹ for selected pixels of one exposure.

    Indices are positional. Pixel selections can be integers, slices or
    1D integer arrays. The result has shape (selected rows, columns, 3).
    Non-propagating rays have NaN coordinates. Use the original intensity
    mask for limits imposed by the specimen Fourier grid or q_max.
    """
    if "pose" not in result.dims or "ray_geometry" not in result.attrs:
        raise ValueError("pose_q requires an NRSS ordered pose scan.")
    from .reduction import _saved_detector

    geometry = json.loads(result.attrs["ray_geometry"])
    detector = _saved_detector(result)
    ny, nx = detector.shape
    iy = np.atleast_1d(np.arange(ny)[rows])
    ix = np.atleast_1d(np.arange(nx)[columns])
    pixels = (iy[:, None] * nx + ix).ravel()
    q, _, valid, _ = detector.rays(float(result.energy[energy_index]), pixels, np)
    rotation = axis_rotations(geometry["sample_rotation_axis_lab"],
                              [np.deg2rad(float(result.angle_deg[pose_index]))])[0]
    return np.where(valid[:, None], q @ rotation, np.nan).reshape(iy.size, ix.size, 3)


def regrid_pose_qxz(result, *, qx_edges_nm_inv, qz_edges_nm_inv, exposure_weights=None):
    """Accumulate accepted specimen rays in qx–qz bins.

    Exposure weights are nonnegative and follow the recorded pose order,
    including repeated angles. Interior edges belong to the upper bin and the
    final edge is inclusive. Empty bins carry zero sum and weight and NaN mean.
    """
    import xarray as xr

    edges = tuple(np.asarray(value, dtype=np.float64) for value in (qx_edges_nm_inv, qz_edges_nm_inv))
    if any(e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or not np.all(np.diff(e) > 0.) for e in edges):
        raise ValueError("Supply strictly increasing finite qx and qz bin edges in nm^-1.")
    from .reduction import _saved_detector

    if "pose" not in result.dims or "angle_deg" not in result.coords or "ray_geometry" not in result.attrs:
        raise ValueError("Regridding requires a calibrated NRSS ordered pose scan.")
    detector = _saved_detector(result)
    dims = ("detector_y", "detector_x") if detector.kind == "physical" else ("qy", "qx")
    values = np.asarray(result.transpose("energy", "pose", *dims))
    if values.shape[2:] != detector.shape:
        raise ValueError("The recorded calibration shape does not match the pose panel.")
    exposures = np.ones(values.shape[1]) if exposure_weights is None else np.asarray(exposure_weights, dtype=float)
    if exposures.shape != (values.shape[1],) or not np.all(np.isfinite(exposures) & (exposures >= 0.)):
        raise ValueError("Supply one finite nonnegative exposure weight per ordered pose.")
    x, z = edges
    nx, nz = len(x)-1, len(z)-1
    shape = (values.shape[0], nz, nx)
    numerator = np.zeros(shape)
    weight = np.zeros(shape)
    count = np.zeros(shape, dtype=np.int64)
    for energy, stack in enumerate(values):
        for pose, view in enumerate(stack):
            if exposures[pose] == 0.:
                continue
            q = pose_q(result, energy_index=energy, pose_index=pose)
            ix = np.searchsorted(x, q[..., 0], side="right") - 1
            iz = np.searchsorted(z, q[..., 2], side="right") - 1
            ix[q[..., 0] == x[-1]] = nx-1
            iz[q[..., 2] == z[-1]] = nz-1
            live = np.isfinite(view) & (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
            ids = iz[live]*nx + ix[live]
            numerator[energy] += (np.bincount(ids, weights=view[live], minlength=nx*nz)
                                  * exposures[pose]).reshape(nz, nx)
            samples = np.bincount(ids, minlength=nx*nz).reshape(nz, nx)
            weight[energy] += samples*exposures[pose]
            count[energy] += samples
    mean = np.divide(numerator, weight, out=np.full(shape, np.nan), where=weight > 0.)
    dims = ("energy", "qz", "qx")
    return xr.Dataset(
        data_vars=dict(I=(dims, mean), numerator=(dims, numerator), valid_weight=(dims, weight),
                       sample_count=(dims, count)),
        coords=dict(energy=result.energy, qx=("qx", (x[:-1]+x[1:])/2, {"units": "nm^-1"}),
                    qz=("qz", (z[:-1]+z[1:])/2, {"units": "nm^-1"}),
                    qx_lower=("qx", x[:-1]), qx_upper=("qx", x[1:]),
                    qz_lower=("qz", z[:-1]), qz_upper=("qz", z[1:])),
        attrs=dict(coordinate_frame="specimen", intensity_measure=detector.metadata()["intensity_measure"]),
    )


def _coordinate_axis(value, name):
    axis = np.asarray(value, dtype=np.float64)
    if (axis.ndim != 1 or not axis.size or not np.isfinite(axis).all()
            or not (np.all(axis[:-1] < axis[1:]) or np.all(axis[:-1] > axis[1:]))):
        raise ValueError(f"{name} must be a nonempty, finite, strictly monotone 1D coordinate array.")
    return tuple(axis.tolist())


def normalize_fourier_section(settings):
    """Normalize intrinsic sample coordinates before any beam or GPU setup."""
    from ._beam import unit_vector

    detector = dict(settings)
    plane = detector.get("plane")
    quantity = detector.get("quantity")
    if quantity not in ("tensor", "scalar_power", "field_power", "tensor_power"):
        raise ValueError("A Fourier section requires quantity='tensor', 'scalar_power', 'field_power' or 'tensor_power'.")
    keys = {"kind", "plane", "quantity"}
    if plane == "affine":
        position = np.asarray(detector.get("origin_q"), dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("origin_q must be a finite XYZ point in nm^-1.")
        detector["origin_q"] = tuple(position.tolist())
        u, v = (unit_vector(detector.get(key), key) for key in ("u", "v"))
        if abs(np.dot(u, v)) > 1e-12:
            raise ValueError("Affine Fourier axes u and v must be orthogonal.")
        detector["u"], detector["v"] = u, v
        axes = ("qu", "qv")
        keys.update(("origin_q", "u", "v"))
    elif plane in ("xy", "xz", "yz"):
        axes = tuple("q" + c for c in plane)
        held = next("q" + c for c in "xyz" if c not in plane)
        value = np.asarray(detector.get(held, 0.), dtype=np.float64)
        if value.ndim != 0 or not np.isfinite(value):
            raise ValueError(f"{held} must be a finite scalar offset in nm^-1.")
        detector[held] = float(value)
        keys.add(held)
    else:
        raise ValueError("A Fourier section requires plane='xy', 'xz', 'yz' or 'affine'.")
    keys.update(axes)
    for key in axes:
        detector[key] = _coordinate_axis(detector.get(key), key)
    if quantity == "field_power":
        detector["field_xyz"] = unit_vector(detector.get("field_xyz"), "field_xyz")
        keys.add("field_xyz")
    if unknown := sorted(detector.keys() - keys):
        raise ValueError(f"Unsupported Fourier section option(s): {', '.join(unknown)}.")
    return detector
