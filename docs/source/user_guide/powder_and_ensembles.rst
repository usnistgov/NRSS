Powder averaging and particle ensembles
========================================

Set ``powder="2d"`` in ``Morphology(..., backend_options=...)`` for a
uniform orientation average around the incident beam. Choose a single
incident polarization with ``polarization_angle_deg`` or ``polarization``.
``EAngleRotation`` uses ``[StartAngle, IncrementAngle, EndAngle]`` order.
Use identical endpoints when specifying a powder average. The default
``powder="none"`` uses the configured discrete field sweep.

Beam-axis averaging projects two coherent responses and their cross term
onto one forward detector grid per energy. The GPU integrates their three
azimuthal harmonics over the source rings. ``powder_azimuth_samples`` lets
you refine that quadrature. With ``RotMask=0`` an incomplete source ring is
missing. ``RotMask=1`` averages the finite sampled angles and records that
coverage convention in the result. The source grid, detector shape, Ewald
support and energy also limit which angles can be observed. The detector
layout applies its mask after evaluating the average at each ray.

At oblique incidence, set ``powder_axis="sample_normal"`` to rotate
the sample about its fixed normal in laboratory coordinates. The normal
defaults to +Z. Pass ``powder_normal=(nx, ny, nz)`` for another axis.
The solver gathers the Fourier tensor in the rotated body frame, including
the corresponding incident and outgoing vectors. The default of 360
equally spaced poses can be changed with ``powder_azimuth_samples``.
At incidence along the normal, the equivalent beam-axis integral applies.

Set ``powder="3d"`` for a uniform distribution of proper rotations of a
reciprocal Born scatterer in a homogeneous isotropic host. Gauss–Legendre
quadrature in the cosine of polar angle and uniform azimuth sample the
direction of q in the body frame. ``powder_sphere_order`` sets the
Gauss–Legendre order, with twice that many azimuths. The default order is
16. The roll about q can be integrated analytically for this reciprocal
electric tensor. The solver marks full shells outside the signed Fourier
support as missing. Detector output interpolates a physical shell grid.
``powder_shell_step_nm_inv`` refines that grid. Reduced results with a
common q axis evaluate directly on those physical shells. Refine the
spatial transform and direction quadrature independently for narrow
features or high q.

All modes support the detector, integrated, all-chi I, sector and I/A
layouts. Sector layouts use the finite weights of the actual chi bins.
Anisotropy is formed after calculating the two sector means.

Number-weighted particle mixtures
---------------------------------

Run each particle with ``result_layout="i_para_i_perp"`` on a common
physical q and energy grid. Keep the same intensity, wedge and q
conventions across particles. If the all-chi mean is needed, provide it
as a separate ``I`` channel from a matching ``i_only`` result.

.. code-block:: python

   import numpy as np
   from NRSS.ensemble import stack_particle_sectors, reweight_particle_sectors

   # models contains three configured morphologies with matching grids.
   results = [model.run() for model in models]
   sectors = stack_particle_sectors(results, diameter_nm, intensity_units="a.u.")
   distributions = np.array([[3., 5., 1.], [1., 2., 5.]])
   mixtures = reweight_particle_sectors(sectors, distributions)
   anisotropy = mixtures.A
   missing_fraction = mixtures.unsupported_number_fraction

Pass counts or number fractions in particle order. The function normalizes
each weight vector, adds per-particle intensities, and then calculates
``A``. Per-particle intensities already include their size dependence.
Any positive weight on missing sector data leaves both mixed sectors
missing at that point. ``unsupported_number_fraction`` gives the
uncovered fraction of the requested population.

Use ``device="gpu"`` on both functions to retain particle sectors and
batched results on the device across distributions. Call
``mixtures.as_numpy()`` when a downstream operation needs host arrays.

Forward scattering
------------------

The 2D and 3D powder solvers omit exact forward scattering for
physical-order linear intensity. Interpolation uses the remaining
positive donor weights, while the angular quadrature retains its own
weights. A supported positive-q sample with zero power still contributes
to the weight of its sector. Exact zero remains labeled and missing
where the native grid includes it.
