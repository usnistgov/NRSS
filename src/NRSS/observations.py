"""Geometry of the opt-in Born observation results."""
import json

import numpy as np

from ._beam import BeamFrame
from ._detector_geometry import DetectorGeometry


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
    geometry = json.loads(result.attrs["ray_geometry"])
    beam = geometry["beam"]
    frame = BeamFrame(tuple(beam["k_in"]), tuple(beam["u_lab"]), tuple(beam["v_lab"]),
                      tuple(beam["electric_field_lab"]), beam["field_angle_deg"], beam["field_source"])
    cal = geometry["detector"]
    ny, nx = cal["shape_yx"]
    detector = DetectorGeometry(
        cal["kind"], (ny, nx), tuple(cal["pitch_xy"]), tuple(cal["center_px_xy"]),
        cal["center_mm_lab"], tuple(cal["u_lab"]), tuple(cal["v_lab"]), tuple(cal["normal_lab"]),
        frame, cal["intensity_measure"] == "per_pixel_solid_angle", cal["pointing"],
    )
    iy = np.atleast_1d(np.arange(ny)[rows])
    ix = np.atleast_1d(np.arange(nx)[columns])
    pixels = (iy[:, None] * nx + ix).ravel()
    q, _, valid, _ = detector.rays(float(result.energy[energy_index]), pixels, np)
    rotation = axis_rotations(geometry["sample_rotation_axis_lab"],
                              [np.deg2rad(float(result.angle_deg[pose_index]))])[0]
    return np.where(valid[:, None], q @ rotation, np.nan).reshape(iy.size, ix.size, 3)
