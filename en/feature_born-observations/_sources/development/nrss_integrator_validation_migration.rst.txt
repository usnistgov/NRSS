Native reduction validation
===========================

Maintained tests use NRSS to reduce both simulated detector panels and
reference panels. The analytic disk and Bragg tests check the detector-plane
q coordinates against their independent references. The 3D sphere and
Bragg tests use detector-corrected q. The fixed 70 nm sphere control
also compares signed detector pixels to direct NumPy sums over the
voxel occupancy and checks the radial coordinate independently.

CoreShell and MWCNT keep their historical experimental and simulation
arrays with their original provenance. Their detector-plane reduction
and wedge definitions remain explicit in the validation helpers.


The native CoreShell curve is interpolated at the original reference q
coordinates for comparison. The comparison checks the finite sample mask
and uses the original numerical limits. The underlying reference files,
sample positions and source provenance are preserved.
