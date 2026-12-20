Oblique incidence and calibrated detectors
==========================================

NRSS uses right-handed laboratory XYZ coordinates with morphology arrays
stored in ZYX order. The sample-to-detector beam direction at normal
incidence is +Z, which is 90° from the sample plane. The standard run keeps
the optimized reciprocal detector and its existing interpolation.

Set ``k_in`` in ``Morphology(backend_options=...)`` to use an oblique beam.
NRSS normalizes it independently of photon energy. The default incident
electric field lies in the XZ plane and has positive X projection. A right-hand
tilt about Y adds a Z field component. A tilt about X leaves the default field
along X. Supply a transverse ``polarization`` XYZ vector for exactly grazing
directions with nonzero X projection. ``polarization_angle_deg`` rotates the
default or supplied field right-handed about the incoming direction.

The calibrated ray solver uses one incident field. An intentional single
``EAngleRotation`` angle is honored when no explicit field angle is supplied.
For a multi-angle ``EAngleRotation`` schedule in
``[StartAngle, IncrementAngle, EndAngle]`` order, the ray solver warns and
uses the horizontal default, with any explicitly selected field and angle.

A beam-following reciprocal panel is the default at oblique incidence.
Its columns and rows sample transverse reciprocal coordinates at the FFT
pitch. Ewald depth and coverage are evaluated separately for each energy.
The coordinate names ``qx`` and ``qy`` index the panel's u and v directions,
which the geometry metadata gives in laboratory XYZ.

An example physical panel with a positive 6° arm angle about laboratory Y
and a fractional reference pixel is configured as follows.

.. code-block:: python

   options = {
       "k_in": (0.390731, 0.0, 0.920505),
       "detector": {
           "kind": "physical",
           "shape_yx": (256, 320),
           "pointing": "following",
           "distance_mm": 150,
           "pitch_mm": (0.085, 0.10),
           "center_px": (158.4, 126.8),
           "arm_axis_lab": (0, 1, 0),
           "arm_angle_deg": 6,
           "tilt_deg": (0.4, -0.3),
           "roll_deg": 1.0,
           "offset_mm": (0.1, -0.4, 0),
       },
   }

The arm rotates the reference point and panel axes together, then the local
tilts rotate around u and the resulting v, followed by roll about the resulting
normal. ``offset_mm`` translates the reference point in laboratory XYZ.
Use ``pointing="fixed"`` to reference the mount to +Z. An independently
calibrated panel can supply ``center_mm``, ``u_lab``, and ``v_lab``. The
panel normal u × v must point away from the sample.

Physical results have dimensions ``energy, detector_y, detector_x`` with
auxiliary offsets ``u_mm`` and ``v_mm``. Reconstruct a pixel ray by
normalizing the vector from the sample to
``center_mm + u_mm * u_lab + v_mm * v_lab``. The ``ray_geometry`` JSON
attribute contains the calibrated basis, effective polarization and
interpolation, and per-energy counts of supported and masked samples.
The requested and effective options also round trip through morphology HDF5.

The ray solver projects intensity onto the plane transverse to the unit
outgoing ray. It defaults to ``linear_intensity``, with ``nearest`` and
``linear_amplitude`` available for explicit studies. The amplitude option
rephases to the voxel-grid center before interpolating complex samples.
With physical Fourier ordering, it replaces the forward coefficient by
the mean of the signed axial neighbors in that same phase convention.
The replacement suppresses the uniform unwindowed contribution. The
``ray_geometry`` record identifies it as ``phase_aligned_axial_mean``.
A singleton depth axis is treated as a thin sheet. Samples outside Fourier
support or the full-magnitude ``q_max`` cutoff are NaN. The result retains
its calibrated detector extent.

Intensity is per solid angle. ``pixel_counts=True`` multiplies by the
per-pixel solid angle evaluated at the center of each pixel. Pixel
integration and instrument response require additional modeling.
Calibrated physical and non-beam-aligned reciprocal panels support
``detector``, ``integrated``, ``i_only``, ``i_para_i_perp`` and ``i_a``.
The reduced layouts sample uniform scattering angles and map them to
physical q, with chi measured from the beam u axis toward v.

For a beam-aligned reciprocal panel the azimuth increases from u toward v.
Sector reductions center on the effective incident field within that plane
and record the angle relative to u in ``sector_polarization_offset_deg``.

Reduced q windows select output samples after interpolation. The solver
keeps the required donor rays and radial knots on both sides of the cutoff.

For a saved panel, preserve ``ray_geometry`` and integrate with NRSS.

.. code-block:: python

   import xarray as xr
   from NRSS.reduction import anisotropy, integrate_detector

   with xr.open_dataarray("panel.nc") as panel:
       polar = integrate_detector(panel)
   effective = anisotropy(polar)
   detector_frame = anisotropy(polar, frame="detector")

For an ordinary registered ``EAngleRotation`` result the sector offset is
zero. Choose ``sector_mean`` for explicit intervals in the reported chi axes.
