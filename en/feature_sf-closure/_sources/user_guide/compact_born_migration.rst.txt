Migrating to the compact Born solver
====================================

The usual in-memory workflow still returns an xarray detector array.
Construct ``Morphology`` from ``Material`` objects and call ``morph.run()``.
The default solver uses a compact real Fourier basis across the requested
energies. At normal incidence the default detector is reciprocal, arrays are
in ZYX order, and vector components are in right-handed lab XYZ order.
The ordinary default is ``powder="none"``. Use the native NRSS integrator
when you want to reduce an existing detector stack.

Run the examples with a compatible NVIDIA driver and CUDA 13 toolkit.

.. code-block:: bash

   uv sync --locked --python 3.12 --group docs
   CUDA_VISIBLE_DEVICES=0 uv run --locked python docs/source/examples/migrate_compact_born.py

The :download:`worked examples <../examples/migrate_compact_born.py>` build
a small asymmetric specimen, run the public API and assert numerical
relationships. They print runtime metadata, coordinate counts, mask counts
and error measurements in JSON.

On a managed system, pass the path of its Python 3.12 executable to
``uv sync --python`` to use the system's cryptographic providers. The Glados
qualification used ``/usr/bin/python3.12``.

Fourier and azimuth conventions
-------------------------------

Physical Fourier order now puts positive reciprocal axes in the direction
of increasing voxel indices. Centered chi follows the detector's positive
u axis toward positive v. The reciprocal rotation convention rotates
physical coordinates, including rectangular detector grids. This can
change a spectrum or its azimuth relative to a historical calculation.

.. literalinclude:: ../examples/migrate_compact_born.py
   :language: python
   :pyobject: ordinary_and_historical

Preserve the three explicit historical options when replaying an archived
convention. Deprecated backend names and execution selectors redirect to
the installed CuPy solver and emit warnings. For old workflows that built
separate input, optical or voxel objects, use ``morph.config`` and
``morph.prepare()``. The alias and explicit historical convention replay
above compare the same installed solver. Use the archived version and data
if the objective is to reproduce the original historical executable.

Field representations and updates
---------------------------------

Euler input uses the ZYZ convention with ``theta`` and ``psi`` in radians.
For a uniaxial director u and aligned fraction S, the equivalent population
tensor is :math:`Q=S(3uu^T-\mathbf{1})/2`, with ``f_A=S``. A general Q field
stores five components and can describe a distribution of orientations.
It also needs a declared optical convention. Ensemble optics use the
average squared indices. Population optics apply the fraction separately
when computing the isotropic response. The two can differ near optical
matching. Q and the optical convention survive an NRSS HDF5 round trip.

.. literalinclude:: ../examples/migrate_compact_born.py
   :language: python
   :pyobject: orientation_and_updates

A supported ``update_S`` replaces the Euler S field while retaining fractions
and angles. Update a Q material with ``update_Q``. Replace optical constants
by assigning the full energy-to-constant mapping, in the order
``[DeltaPara, BetaPara, DeltaPerp, BetaPerp]``. Each index is
:math:`n=1-\delta+i\beta`. For a single run, NRSS combines the same compact
spatial Fourier basis with different optical coefficients as energy changes.
After releasing runtime storage, a subsequent call rebuilds the basis.
The examples compare S and optical edits after release with fresh
morphologies on identical grids.

Managing runtime and prepared responses
----------------------------------------

Use ``update_S`` when varying just the Euler S field. It detaches the current
result, and the next solve rebuilds the affected optical basis. To drop
morphology-owned runtime storage between solves while keeping shared GPU
kernels, FFT plans and allocator reservations available, pass
``preserve_cache=True``.

.. code-block:: python

   for next_s in s_fields:
       morph.update_S(1, next_s)
       panel = morph.run()
       morph.release_runtime(preserve_cache=True)
       consume(panel)
   morph.release_runtime()

Use ``release_runtime()`` for full cleanup before another large GPU job.
Reserved GPU memory may stay high between warm releases. Caller-held results
and prepared responses have their own lifetimes and can keep allocations live.

For several packings of the same optical specimen, reuse a prepared response
through the public structure API. Prepare a new response after editing S.

.. code-block:: python

   from NRSS import structure as sf

   with sf.prepare(morph, host=2) as bank:
       for packing in packings:
           consume(bank.apply(packing))

Tilted beams and a calibrated detector
--------------------------------------

Set ``k_in`` in laboratory XYZ and configure the physical panel with
``detector``. The two examples tilt the incidence about X and Y and rotate
the panel arm independently. Use explicit transverse polarization at
grazing incidence where the default projection is singular.
``EAngleRotation`` uses ``[StartAngle, IncrementAngle, EndAngle]`` in
degrees. Calibrated ray geometry uses one incident field. An explicit
field angle or a single-angle schedule controls it. ``powder="2d"`` and
``powder="3d"`` require a single-angle schedule.

.. literalinclude:: ../examples/migrate_compact_born.py
   :language: python
   :pyobject: calibrated_panels

Physical panels return lab-calibrated pixel coordinates in
``(energy, detector_y, detector_x)``. Inspect ``ray_geometry`` to recover
the arm, panel frame, interpolation and per-energy support. The default
physical panel intensity is per solid angle. ``pixel_counts=True``
multiplies by each pixel's solid angle. See :doc:`cupy_rsoxs_oblique_detector`
for panel construction. The solver computes reciprocal Born scattering by
an electric tensor in an isotropic host. Propagation through the specimen,
multiple scattering and instrument response require separate modeling.

Sector intensities, powder and particle populations
---------------------------------------------------

Use ``result_layout="i_para_i_perp"`` for two sector means centered parallel
and perpendicular to the field, with fractional weights at azimuth-bin
edges. Keep a common physical q grid, energy list and sector definition
when combining results. ``i_a`` pairs full-circle mean intensity with
:math:`A=(I_\parallel-I_\perp)/(I_\parallel+I_\perp)`. Full-circle I uses
all covered chi. Sector means need not span the full circle. Compare both
sector intensities and their support before interpreting A, especially
when the optical contrast nearly vanishes. If both sectors are dark,
A is undefined.

The Fourier grid and Ewald geometry determine whether a ray is supported.
``q_max`` applies a physical magnitude cutoff. ``result_q_grid_mode="union"``
can expose per-energy gaps as NaN, and ``"intersection"`` restricts the
radial range across energies. ``RotMask`` governs how incomplete 2D powder
rings contribute. A missing channel also invalidates a positively weighted
particle mixture. These controls act at different steps. A finite zero
is an intensity measurement on supported coordinates.

.. literalinclude:: ../examples/migrate_compact_born.py
   :language: python
   :pyobject: direct_sectors_and_mixtures

The 2D beam powder integrates a full turn about one beam axis. The 3D
powder covers all proper sample rotations. Its analytic contraction
integrates the roll for each fixed q direction. The directional
quadrature, shell spacing and voxelization still need convergence
checks. The 3D default is Gauss–Legendre order 16 with 32 azimuths.
For example, order 48 uses 4,608 directions. Refine order, physical shell
spacing and voxel size independently. Three orthogonal beam averages
cover discrete circles and may miss narrow directional features.

Particle weights are number weights. Preserve per-particle intensities
on a common scale, average each sector, then form A. Use a matching
``i_only`` result when you also need the full-circle mean. The example
assigns an unsupported value to one particle and checks its contribution
to the missing fraction. See :doc:`powder_and_ensembles` and
:doc:`cupy_rsoxs_result_q_grids` for convergence and coordinate details.

Performance and memory
----------------------

The measured TD31 acceleration applies to high-order 3D powder cases
using reused shell Gram matrices on Quadro RTX 8000 GPUs. It batches
more shells in each assembly block with the same quadrature. Eligibility
depends on optical rank, energy count, sphere directions and memory
headroom. Small blocks remain available for recovery. The expanded-block
scratch estimate is bounded by the smaller of 256 MiB and one quarter of
available memory. A whole-device peak also includes model fields, Fourier
endpoints, transform workspaces, allocator reservations and results.

Direct reductions reduce result storage when raw detector images are
unnecessary. Restrict q to the scientific range, process poses serially
and call ``release_runtime()`` between specimens whose volumes would
otherwise coexist. Refine with the actual optics, q support and energy
list before using an order in a capacity-limited run. See
:doc:`cupy_rsoxs_memory` for other memory controls.
