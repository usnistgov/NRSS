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

Signed coordinates
------------------

Input volume arrays use ZYX order. At normal incidence the detector faces
the side of increasing Z. The solver applies the negative-exponent Fourier
transform at ``q = k_out - k_in``; the detector coordinates increase along
positive X and Y. Display a detector panel with the origin at the lower
left to show these axes.

Chi is sampled at the 360 reported bin centers from −179.5° to +179.5°.
Zero follows detector +qx, and positive chi turns toward detector +qy.
The E-angle solver rotates each projection in reciprocal coordinates around
the zero FFT bin on the full logical grid, including virtual padding. It
then averages the projections in the polarization reference. The angle list
is ordered ``[StartAngle, IncrementAngle, EndAngle]``. Sector means center
on the resulting detector +qx
direction. Edge weights are fractions of the chi bins, including across
the seam.

The default ``rotation_convention="reciprocal"`` accounts for different qx
and qy spacing on rectangular grids. With ``fourier_order="legacy_igor"``,
the default is ``rotation_convention="legacy_pixel"``. Set
``rotation_convention`` explicitly to choose the rotation rule independently
of the Fourier and chi selections. Results record all three rules.

``backend_options={"fourier_order": "legacy_igor"}`` selects the historical
all-axis frequency inversion and the historical 0° to 359° azimuthal
samples. The independently selectable ``chi_convention`` values are
``"centered"`` and ``"legacy_igor"``.

Diffuse forward sample
----------------------

Corrected ordinary intensity in physical Fourier order reports the exact
forward sample as missing. Cartesian and radial interpolation omit that
donor and normalize the remaining positive weights. A positive common
radius can use the first valid native radius if its other bracket endpoint
is zero. The original coordinate labels remain available.

Detector arrays record this treatment with ``forward_origin="suppressed"``.
For reciprocal detectors with an exact zero on both axes,
``NRSS.reduction.integrate_detector`` uses that metadata to recover the
same low-q convention from saved data.
