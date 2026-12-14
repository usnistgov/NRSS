Native detector reduction
=========================

Set ``backend_options={"result_layout": "integrated"}`` on a morphology to
return an xarray with ``energy``, ``chi``, and ``q``. The CuPy backend reduces
the solver output directly. Use ``result_layout="i_only"`` for azimuthally
averaged intensity, ``"i_para_i_perp"`` for both sectors, or ``"i_a"`` for
azimuthally averaged intensity and anisotropy.

Use ``NRSS.reduction.integrate_detector`` for a detector panel already stored
as an xarray. Supply regular ``qy`` and ``qx`` coordinates in inverse nm
and energies in eV.

.. code-block:: python

   from NRSS.reduction import anisotropy, integrate_detector

   polar = integrate_detector(scattering)
   intensity = polar.mean("chi")
   ratio = anisotropy(polar, half_width_deg=20)

The default radial coordinate is detector-plane ``q_perp`` for a single
morphology slice and detector-corrected ``|q|`` for 3D volumes. For a stack,
the corrected grid defaults to the intersection of energy supports. The
union option retains the other ranges with NaNs outside each energy's
support. Per-energy corrected source bins are recorded as ``q_abs``.
Use ``radial="q_perp"`` to compare to detector-plane references. Angular
sector means use overlap with the reported chi bins.
