Born observations
=================

Ordered specimen tilts
----------------------

Use a fixed laboratory panel with a signed, right-handed sequence of active
specimen rotations about its voxel midpoint. The order of the input angles,
including duplicates and a one-angle schedule, is preserved along the
``pose`` dimension. The incident wave and electric field stay fixed in the lab.
``polarization=(0., 1., 0.)`` is S for an incidence plane in laboratory XZ.
One exposure produces one intensity sample per energy and pixel. For a single
field specify neutral ``EAngleRotation=[0., 1., 0.]``, in
``[StartAngle, IncrementAngle, EndAngle]`` order. Powder and reduced result
layouts have separate execution paths.

Set ``sample_rotation_axis`` and ``sample_rotation_angles`` in
``Morphology(..., backend_options=...)``. A physical panel reports fixed
``u_mm`` and ``v_mm``. A reciprocal panel reports laboratory transverse
``qx`` and ``qy``. Use ``NRSS.observations.pose_q`` with a selected
energy, pose and pixel region to reconstruct body-frame XYZ q in nm⁻¹.
Physical panels can report per-solid-angle intensity or multiply once by the
calibrated pixel solid angle through ``pixel_counts=True``.

A measured regrid only covers the sampled rays. Keep the finite, unblocked
pixels, select a narrow signed-q slab, and store the hit count or exposure
weight per bin. Keep empty or inaccessible bins masked. An intensity average
within a bin can also average distinct outgoing directions and projections.

Intrinsic sections
------------------

Set ``detector=dict(kind="fourier_section", plane="xz", qx=qx, qz=qz,
qy=0., quantity="tensor")`` to sample the specimen's complex susceptibility
in signed nm⁻¹ coordinates. XY and YZ sections accept the corresponding
axes and held coordinate. An affine plane takes ``origin_q``, orthonormal
directions ``u`` and ``v``, and coordinate vectors ``qu`` and ``qv``.
Coordinates can increase or decrease and may be nonuniform. The gather
interpolates complex amplitudes with Fourier sign ``exp(-i q·r)``. The
origin is the midpoint of the input voxel centers, including any vacuum
supplied in the input. Virtual padding refines the donor grid while
preserving that origin. The ``fourier_section`` metadata records
``origin="occupied_voxel_center"``, ``origin_index_zyx`` in logical voxel
indices and ``pad_offsets_zyx``.

The six components ``xx, xy, xz, yy, yz, zz`` are in nm³ and contain the
raw excess at the origin. For scalar optics, ``scalar_power`` gives
:math:`|k^2 T_{xx}/(4\pi)|^2`. ``field_power`` gives (k²/(4π))² ‖T e‖² for a chosen unit
``field_xyz``. ``tensor_power`` gives (k²/(4π))² ‖T‖² with the Frobenius
norm. The three powers are in nm². There is no exit-direction projection
for a section. A physical scan uses its own ray projection and forward
stencil, which can depend on the logical grid.

Support and padding
-------------------

The voxel pitch sets the Nyquist scale. The logical grid sets the donor
spacing, 2π/(N·pitch) on each axis, without adding specimen information.
Use ``virtual_z_pad_to`` or ``virtual_3d_pad_to=(Nz, Ny, Nx)`` to refine
that grid. Hold the panel calibration fixed for convergence comparisons.
For a section, odd padding increments formerly registered the
specimen to the logical box midpoint. Results saved with
``origin="logical_voxel_center"`` retain that convention. Manually padding
the input declares a new specimen grid. To compare such a literal grid
with virtual padding, translate each signed complex donor to the same
origin before interpolating. At an exact bin this multiplies the literal
amplitude by :math:`\exp(i\,q\cdot d(s-s_{\mathrm{logical}}))`, where the
two centers are in logical voxel indices. Regenerate an off-grid result
from its input when only interpolated values survive. Match the window on
both grids. Native Hann applies along ZYX, and virtual Hann applies along
the logical lateral axes at the occupied offsets.
A peak exactly on one donor says little about the neighboring width or
integrated intensity. Sample both sides of an expected order and compare
the peak, area and weak shoulders on the same physical support. The
``q_max`` cap applies to the magnitude of the requested three-dimensional
q including any held offset. A singleton observation axis has support at
zero along that axis within 2×10⁻¹⁰ logical bins and cannot resolve variation
along the absent dimension.

Continuous depth
----------------

Set ``backend_options={"depth_sampling": "continuous"}`` for a native
beam-following reciprocal panel with a +Z incident wave and +X
polarization. Use ``WindowingType=0`` and neutral
``EAngleRotation=[0., 1., 0.]`` in ``[StartAngle, IncrementAngle, EndAngle]``
order. The option uses the physical Fourier and projection conventions.
It supports isotropic, Euler and Q materials and the host and device
detector result layouts.

The evaluator reuses transverse transforms of the occupied layers and
sums their complex amplitudes at the actual Ewald depth for each energy.
The detector powers use the voxel-sum and exit-projection conventions of
the reciprocal panel. The exact-forward and evanescent pixels are
reported as NaN. The other propagating pixels retain the raw axial sum.
Padding, image windows, explicit calibration or interpolation, q caps,
poses, powder and reduced layouts are outside this option's domain.
Runtime memory for the spectra scales with the number of compact real
rows times occupied depth and transverse R2C size.

Run ``python docs/source/examples/continuous_depth.py /path/to/film.npz``
for a small two-energy comparison and a saved record of the exact sampling.

Examples
--------

Run the fixed-panel CD-SAXS migration example with
``python docs/source/examples/born_observations.py /path/to/output`` from a
configured checkout. It writes the physical frames, a masked XZ regrid with
hit counts, separate intrinsic XY and XZ sections, and a sampling report.
Morphology HDF5 preserves the observation settings and uses datasets for
long coordinate vectors. The example saves paired real and imaginary
arrays for a lossless complex result round trip.

.. literalinclude:: ../examples/born_observations.py
   :language: python

Finite coherent assemblies
--------------------------

Pass a finite arrangement of identical, equally oriented motifs as
`structure_factor` and declare the uniform `structure_host`. Each site
uses the same incident laboratory field. NRSS computes the contrast inside
the voxel box relative to that host. The default motif anchor is the
geometric center of voxel centers. The resulting signal is per site.

.. code-block:: python

   from NRSS import structure as sf

   packing = sf.triangular(spacing_nm=20.93, repeats=(12, 12))
   options = dict(structure_factor=packing, structure_host=2,
                  powder="2d", powder_axis="beam", result_layout="i_para_i_perp")

The fixed and ordered detector measurements use signed physical rays. Beam
powder uses the three polarization terms of each source ray and applies the
positional weight before averaging. A point grid can miss narrow diffraction
peaks. The same-node snapshot preserves point sampling and masks.

.. code-block:: python

   packings = [sf.triangular(spacing_nm=d, repeats=(12, 12))
               for d in (19.5, 20.93, 22.0)]
   with sf.prepare(morph, host=2, for_factors=packings) as response:
       first = response.apply(packings[0])
       response.save("cube_response.h5")

   with sf.load("cube_response.h5") as response:
       another = response.apply(packings[1])

The snapshot owns the prepared response. A subsequent morphology edit or
runtime release leaves that snapshot usable. Applying a factor takes place at
the recorded rays, with zero new morphology transforms or optical
projections. Table declarations with insufficient support raise an error.
Active rays require one incident field and a rectangular untapered motif.
The continuous-depth and intrinsic section diagnostics remain available
through ordinary observation calls.

Integrated transverse annuli
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``sf.annuli`` to describe reciprocal-space edges in nm⁻¹ and a pair of
opposite wedges about each sector axis. The wedge azimuth is measured
from the incident electric field. The same declaration works for a direct
run through the ``structure_annuli`` backend option, for a saved response,
or for a sweep delivered through ``sf.stream``.

.. code-block:: python

   annuli = sf.annuli([0.30, 0.38, 0.48], wedge_deg=70, wedge_azimuth_deg=25)
   with sf.prepare(morph, host=2, annuli=annuli) as response:
       response.save("annuli.h5")

   with sf.load("annuli.h5") as response:
       result = response.apply(packings[0])

Annular replay uses saved optical harmonics on refined positional sampling
grids and reports the refinement drift. It supports normal incidence, a
single laboratory field and forward exit. A calibrated physical detector
can clip the annulus. ``support_fraction`` is the accepted fraction of the
full requested annulus or wedge. ``transverse_area_nm_inv2`` gives the
accepted area at each energy. ``I``,
``I_para`` and ``I_perp`` are means over the supported transverse area.
The dimensionless ``integral`` includes the voxel volume squared and the
transverse area. Detector solid-angle counts use a separate measurement.

``requested_area_nm_inv2`` is the full transverse annulus or wedge.
``instrument_area_nm_inv2`` includes forward exit and the calibrated
detector footprint. ``transverse_area_nm_inv2`` also applies the numerical
and requested q limits, and ``support_fraction`` divides this area by
the full requested area. ``A`` uses the difference over the sum of the
two sector means. The asymmetry of the integrated powers can differ
when the clipped sectors subtend unequal areas.

Radial structure tables retain their features by integrating across the
declared knots. Tables using full |q| map the knots separately for each
energy. Extend incomplete tables or request an explicit unity tail.

Prepared annuli replay on the CPU by default, including after loading a
response from disk. On a configured CUDA host, pass ``replay="cupy"`` to
``apply`` or ``iter_apply`` to use the visible GPU for positional replay.
The returned xarray result is in host memory in either case.

Native radial morphology
------------------------

Use ``NRSS.radial.RadialMorphology.from_radial_v1(payload, optics=...)`` for a
spherical composition profile. Radii are absolute nm, and ``phi`` and ``Qrr``
are float64 arrays indexed by case, material and radius. The first radius
bounds the core. The last radius bounds the shell. The fractions must sum to
one for volume-fraction profiles. The declared isotropic exterior supplies the
optical contrast. Supply calibrated energy in eV and complex indices with the
passive sign ``1 - δ + iβ``. Select a case with ``.case(case_id)`` before a
detector observation. ``form_tensor`` returns complex nm³ tensors in
``(case, energy, q_node, 3, 3)`` order on signed XYZ q in nm⁻¹.

For radial order, ``Qrr`` describes the orientation distribution relative to
the local radius. To assign a fixed optic axis add
``euler_order=dict(theta=0.6, S=0.65, material_ids=("particle",))``
to the constructor. The optional ``psi`` gives the azimuth in radians.
The direction is ``(sin(theta)*cos(psi), sin(theta)*sin(psi), cos(theta))``.
By default ``psi=0`` and the optic axis lies in XZ. The scalar ``S`` ranges
from −0.5 to 1 and applies to the core and shell fractions of the selected
materials. Use zero ``Qrr`` for those materials. The exterior stays isotropic.
Fixed Euler order supports fixed and ordered detector poses, normal 2D
powder and signed external orders. For annuli and isolated 3D orientation
averages use spherically covariant order.

To specify orientations about each local radius, pass
``radial_order=dict(theta_r=0.6, S=0.65, material_ids=("shell",))``.
Supply the cone angle in radians from 0 to π/2 and the ordered fraction
``S`` from 0 to 1. The order applies to the selected shell samples only,
including when a selected material also occurs in the core or exterior.
The ordered fraction contributes to the complex optical trace at any angle,
including the magic angle where the radial moment vanishes. A fixed core
and a local shell can coexist with disjoint material selections. Use zero
intrinsic ``Qrr`` wherever either option describes an occupied material.

Use ``to_radial_profile()`` to export ``radial-morph/2`` with local order.
``from_radial_v1()`` accepts the versioned mapping. The version 1 export
remains available for profiles without local order. After editing borrowed
arrays, call ``mark_modified()`` on the edit stream. A failed validation
blocks the model and its case views until the fields pass revalidation.
Prepared responses keep their captured powers.

Supply a calibrated physical panel or an explicit reciprocal ``shape_yx``
and ``step_nm_inv=(dq_x,dq_y)``. The detector masks the forward pixel. The
complex tensor retains the physical forward value. Knot spacing controls the
radial profile interpolation. Detector sampling and the physical resolution
of an observed peak are separate constraints. In reduced output, ``q_max``
selects common output bins. A native interpolation donor can lie above the
cap, and a strict structure-factor table must cover it. Specify physical
``|q|`` or transverse ``rho`` for the table as appropriate for its data.

Prepare or stream finite packings with ``host="exterior"``. A saved response
can be loaded on CPU, and changing positions under the same observation reuses
its optical powers. Changing the motif, optics, energy or detector nodes
requires recapture. Reprepare earlier archives if loading reports that their
capped native donors or calibrated direct-beam support cannot be verified.
The response describes the recorded method, support
and source. For ideal orders supply explicit lattice vectors in nm. A radial
profile has no implicit periodic cell. A changed spacing moves the signed
reciprocal orders and requires new optical evaluations.

Compact and refined powder observations
---------------------------------------

For Cartesian finite assemblies, ``sf.prepare(..., sampling="compact")``
selects exact lateral Fourier hits with signed depth when all rays qualify.
For supported physical detector panels it can instead gather the retained
lateral Fourier band. Use ``sampling="compact_slab"`` on a fixed physical
detector with host-resident float32 Euler or isotropic fields when the source
needs bounded slab memory. An active one-shot uses the matching backend
option ``structure_sampling``. Exact signed evaluation is the default.

``bank.apply(packing, positional_samples=8192, replay="cupy")`` evaluates
positions at a separate angular order while interpolating the captured optical
powers on complete normal-incidence physical 2D powder rings. Set optical
order with ``powder_azimuth_samples`` during acquisition. Use
``resolution="check"`` to compare the requested grid against independently
refined positional grids based on the pair phase and optical bandwidth.
The check compares all signed harmonics and sector powers. Use
``resolution="strict"`` to refuse an unresolved result. A
held Cartesian bank can test positional convergence. Independent finer
optical data are needed to establish Cartesian optical convergence.
A spherically covariant optical source has exact optical harmonics.
Annular evaluations refine radial and angular quadrature separately and use
physical transverse area.

For measured pose stacks use ``NRSS.observations.regrid_pose_qxz`` with
explicit qx and qz bin edges in nm⁻¹. Optional exposure weights follow the
recorded pose order. Inspect the intensity numerator and accepted weight
before using the returned mean. Empty bins have zero accepted weight and
a masked mean.

The runnable example in ``docs/source/examples/radial_structure.py`` combines
native radial tensors, fixed Euler and local cone order, finite packing, saved replay,
positional refinement, annuli and ideal orders. Pass ``--cartesian`` to also
exercise the compact CuPy route.
