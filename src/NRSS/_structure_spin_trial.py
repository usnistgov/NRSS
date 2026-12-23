"""Independent positional sampling on complete beam-axis optical rings."""

import json
import math
from numbers import Integral

import numpy as np
import xarray as xr

from . import structure
from ._morphology_hdf5 import json_record
from ._structure_annuli import _extent, _periodic_interpolation


_COHERENT = {"unity", "coordinates", "lattice", "table", "hardsphere"}
_RADIAL = {"unity", "table", "hardsphere"}


def angular_terms(xp, power, order):
    """Express measured column powers in the common-field spin basis."""
    x, y, z = power.reshape(3, -1, order)
    beta = xp.arange(order, dtype=xp.float64) * (2 * np.pi / order)
    c, s = xp.cos(2 * beta), xp.sin(2 * beta)
    return xp.stack(((x + y) / 2, ((x - y) * c + z * s) / 2,
                     ((x - y) * s - z * c) / 2))


def _harmonic_drift(xp, actual, reference):
    """Compare measured sectors and bound the signed off-axis error."""
    if not bool(xp.isfinite(actual).all() & xp.isfinite(reference).all()):
        raise ValueError("The positional comparison contains nonfinite harmonics.")
    a, b, c = actual
    aa, bb, cc = reference
    sector_scale = 2 / np.pi
    channels = xp.stack((aa, aa + sector_scale*bb, aa - sector_scale*bb))
    measured = xp.stack((a, a + sector_scale*b, a - sector_scale*b))
    peaks = xp.max(abs(channels), axis=1, keepdims=True)
    resolved = (peaks > 0) & (abs(channels) > 1e-4*peaks)
    if not bool(resolved[0].any()):
        if bool((actual != 0).any()):
            raise ValueError("The positional comparison disagrees with a zero reference.")
        return 0., 0., False
    relative = xp.where(resolved, abs(measured-channels), 0.) / xp.where(resolved, abs(channels), 1.)
    off_axis = abs(a-aa) + xp.hypot(b-bb, c-cc)
    relative_off_axis = xp.where(resolved[0], off_axis, 0.) / xp.where(resolved[0], abs(aa), 1.)
    live = resolved[1] & resolved[2] & (aa > 0.)
    if bool((live & (a <= 0.)).any()):
        raise ValueError("A resolved reference sector has no positive measured denominator.")
    denom = xp.where(live, a, 1.)
    ref_denom = xp.where(live, aa, 1.)
    drift = sector_scale * xp.hypot(b/denom - bb/ref_denom, c/denom - cc/ref_denom)
    return max(float(relative.max()), float(relative_off_axis.max())), float(xp.where(live, drift, 0.).max()), True


class RingSpin:
    def __init__(self, nodes, power, count, shift, xp):
        self.xp = xp
        order = int(nodes["n_angles"])
        q = np.asarray(nodes["q"]).reshape(-1, order, 3)
        selected = np.unique(nodes["target_map"][nodes["target_live"]])
        target_index = np.zeros(len(q), dtype=np.int64)
        target_index[selected] = np.arange(len(selected))
        def canonical(name, default):
            value = nodes.get(name)
            return (default if value is None else value)[selected]

        q = q[selected]
        power = xp.asarray(power.reshape(3, -1, order)[:, selected].reshape(3, -1))
        self.rho = xp.asarray(canonical("ring_rho", np.hypot(nodes["q"][::order, 0], nodes["q"][::order, 1])))
        self.abs_q = xp.asarray(canonical("ring_q", np.hypot(np.hypot(nodes["q"][::order, 0],
                                                                     nodes["q"][::order, 1]), nodes["q"][::order, 2])))
        radius = np.linalg.norm(q[:, 0, :2], axis=1)
        farthest = radius.argmax() if len(radius) else None
        if farthest is not None and radius[farthest] == 0:
            raise ValueError("Spin replay needs a nonzero ring to establish the angular origin.")
        e0 = np.array([1., 0.]) if farthest is None else q[farthest, 0, :2] / radius[farthest]
        e1 = np.array([-e0[1], e0[0]])
        beta = np.arange(order, dtype=np.float64) * (2 * np.pi / order)
        xy = radius[:, None, None] * (np.cos(beta)[:, None] * e0 + np.sin(beta)[:, None] * e1)
        if (not np.allclose(q[:, :, :2], xy, rtol=0, atol=3e-12)
                or not np.allclose(q[:, :, 2], q[:, :1, 2], rtol=0, atol=3e-12)
                or np.any(q[:, :, 2] > 3e-12)):
            raise ValueError("Spin replay requires complete uniform source rings in the signed specimen frame.")
        if not bool(xp.isfinite(power).all()):
            raise ValueError("Spin replay cannot interpolate an incomplete optical ring.")

        terms = angular_terms(xp, power, order)
        self.mean = terms.mean(axis=-1)
        self.order, self.count = order, count
        self.radial_q = xp.asarray(q[:, 0, :])
        self.shape = tuple(nodes["shape"])
        self.index = xp.asarray(target_index[nodes["target_map"]])
        self.live = xp.asarray(nodes["target_live"])
        chi = xp.asarray(nodes["chi"])
        self.cos_chi, self.sin_chi = xp.cos(2 * chi), xp.sin(2 * chi)
        self.omega = None if nodes["target_omega"] is None else xp.asarray(nodes["target_omega"])
        self.rings = len(radius)
        beta = (xp.arange(count, dtype=xp.float64) + shift) * (2 * np.pi / count)
        xy = xp.cos(beta)[:, None] * xp.asarray(e0) + xp.sin(beta)[:, None] * xp.asarray(e1)
        self.q = xp.empty((self.rings, count, 3), dtype=xp.float64)
        self.q[:, :, :2] = self.rho[:, None, None] * xy
        self.q[:, :, 2] = self.radial_q[:, 2, None]
        self.optics = _periodic_interpolation(xp, terms, count, shift)

    def harmonics(self, factor):
        xp = self.xp
        if factor.kind in _RADIAL:
            settings = dict(factor.parameters)
            radius = self.rho if settings.get("radial") == "rho" else self.abs_q
            return self.mean * structure._radial_weights(factor.kind, settings, radius, xp)
        w = structure._weights(factor, self.q.reshape(-1, 3), xp).reshape(self.rings, self.count)
        return (self.optics * w).mean(axis=-1)

    def panel(self, factor):
        return self.synthesize(self.harmonics(factor))

    def synthesize(self, harmonics):
        if not self.rings:
            return self.xp.full(self.shape, self.xp.nan)
        a, b, c = harmonics[:, self.index]
        result = a + b * self.cos_chi + c * self.sin_chi
        if self.omega is not None:
            result *= self.omega
        return self.xp.where(self.live, result, self.xp.nan).reshape(self.shape)


class SpinReplay:
    """Evaluate the trigonometric interpolant of the bank's measured optical nodes."""

    def __init__(self, bank, *, count, shift=0., xp=np, max_bytes=256 * 2**20, resolution="unchecked"):
        bank._live()
        if not isinstance(max_bytes, Integral) or isinstance(max_bytes, bool) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer.")
        if resolution not in ("unchecked", "check", "strict"):
            raise ValueError("Choose split resolution 'unchecked', 'check', or 'strict'.")
        geometry = json.loads(bank._meta["attrs"].get("ray_geometry", "{}"))
        detector = geometry.get("detector", {})
        beam = geometry.get("beam", {})
        if (detector.get("kind") != "physical" or beam.get("k_in") != [0., 0., 1.]
                or bank._plan is not None
                or bank._meta["partial"] or bank._meta["variables"]
                or (bank._meta.get("sampling") or {}).get("coverage") != "recorded_measurement_support"
                or not bank._payloads or any(
                    not p.get("n_angles") or p["target_map"] is None or len(p["shape"]) != 2
                    for p in bank._payloads
                )):
            raise ValueError("Spin replay requires a complete normal-incidence physical detector bank.")
        if (not isinstance(count, Integral) or isinstance(count, bool)
                or count < max(p["n_angles"] for p in bank._payloads)
                or not math.isfinite(shift) or not 0 <= shift < 1):
            raise ValueError("Use a fine angular order at least as large as the optical order and a shift in [0, 1).")
        samples = sum(len(np.unique(p["target_map"][p["target_live"]]))
                      for p in bank._payloads) * int(count)
        # Allow simultaneous q, optical/interpolation, positional, FFT and product
        # buffers, including one bounded positional evaluator chunk.
        estimate = bank.describe()["retained_bytes"] + 208 * samples + 40 * 2**20
        headroom = max_bytes if xp is np else min(max_bytes, xp.cuda.runtime.memGetInfo()[0] // 3)
        if estimate > headroom:
            raise ValueError(f"Spin replay estimates {estimate} bytes against a {headroom}-byte workspace cap.")
        self.bank = bank
        self.xp = xp
        self.estimate = estimate
        self.max_bytes = max_bytes
        self.resolution = resolution
        self.count, self.shift = count, shift
        self.energies = tuple(bank._meta["energies"])
        field = np.asarray(beam.get("electric_field_lab", []))
        if field.shape != (3,) or not np.isclose(np.linalg.norm(field), 1., rtol=0, atol=3e-12):
            raise ValueError("Spin replay cannot establish the recorded lab electric field.")
        self.rings = {}
        for e, p in zip(dict.fromkeys(self.energies), bank._payloads, strict=True):
            first_xy = p["q"][::p["n_angles"], :2]
            if not np.allclose(first_xy, np.linalg.norm(first_xy, axis=1)[:, None] * field[:2],
                               rtol=0, atol=3e-12):
                raise ValueError("Spin replay source angles do not use the recorded lab electric field.")
            self.rings[e] = RingSpin(p, p["power"], count, shift, xp)

    def _diagnose(self, factor, baseline):
        sampling = self.bank._meta.get("sampling") or {}
        closed_optical = sampling.get("spherical_covariance", False)
        optical = ("passed" if closed_optical else "unresolved") if self.resolution != "unchecked" else "unchecked"
        optical_reason = ("Spherical covariance gives exact optical harmonics." if closed_optical
                          else "Independent optical refinement was not supplied.")
        extent = math.hypot(*_extent(factor)[:2])
        phase_span = max((float(ring.rho.max()) * extent for ring in self.rings.values() if ring.rings), default=0.)
        report = dict(state="unchecked", positional="unchecked", optical=optical, optical_reason=optical_reason,
                      max_positional_phase_span=phase_span, positional_alias_risk=self.count < 2*phase_span,
                      max_relative_I_drift=None, max_absolute_A_drift=None, probes=[])
        if self.resolution == "unchecked":
            return report
        report["required_rings"] = [self.rings[e].rings for e in self.energies]
        report["energies_eV"] = self.energies
        if not any(report["required_rings"]):
            report.update(positional="unresolved", positional_reason="The bank contains no contributing rings.")
        elif factor.kind in _RADIAL:
            if not all(bool(self.xp.isfinite(h).all()) for h in baseline.values()):
                raise ValueError("The recorded rings contain nonfinite harmonics.")
            report.update(positional="passed", max_relative_I_drift=0., max_absolute_A_drift=0.,
                          positional_reason="The structure factor is constant in angle on each required ring.")
        else:
            try:
                optical_order = max(ring.order for ring in self.rings.values())
                # The pair phase and the measured optical interpolant both
                # contribute angular frequencies to their product. Compare two
                # independently offset odd grids above these scales.
                trial_order = max(65, optical_order + math.ceil(2 * phase_span) + 16) | 1
                fine_order = (trial_order + max(12, trial_order // 4)) | 1
                if fine_order > 32768:
                    raise ValueError("The optical bandwidth and positional phase require too many reference angles.")
                overhead = self.estimate - self.bank.describe()["retained_bytes"]
                references = []
                for count, shift in ((trial_order, .317), (fine_order, .743)):
                    test = SpinReplay(self.bank, count=count, shift=shift, xp=self.xp,
                                      max_bytes=self.max_bytes-overhead)
                    references.append({e: ring.harmonics(factor) for e, ring in test.rings.items()})
                    report["probes"].append({"positional_order": count, "origin_fraction": shift})
                    del test
                first, refined = references
                error_I, error_A, ref_I, ref_A = 0., 0., 0., 0.
                resolved = False
                for energy, h in refined.items():
                    if not h.size:
                        continue
                    di, da, signal = _harmonic_drift(self.xp, baseline[energy], h)
                    ri, ra, _ = _harmonic_drift(self.xp, first[energy], h)
                    error_I, error_A = max(di, error_I), max(da, error_A)
                    ref_I, ref_A = max(ri, ref_I), max(ra, ref_A)
                    resolved |= signal
                if not resolved:
                    raise ValueError("The positional reference has no resolved intensity on the contributing rings.")
            except (MemoryError, ValueError, OverflowError) as error:
                report.update(positional="unresolved", positional_reason=str(error))
            else:
                converged = ref_I <= .001 and ref_A <= .0004
                passed = converged and error_I + ref_I <= .005 and error_A + ref_A <= .002
                reason = ("Compared H0, Hc, Hs and sector powers with independently refined positional grids."
                          if converged else "The independent positional grids did not converge.")
                report.update(positional="passed" if passed else "unresolved", max_relative_I_drift=error_I,
                              max_absolute_A_drift=error_A, reference_relative_I_drift=ref_I,
                              reference_absolute_A_drift=ref_A, positional_reason=reason)
        report["state"] = "passed" if report["positional"] == optical == "passed" else "unresolved"
        if self.resolution == "strict" and report["state"] != "passed":
            raise ValueError(f"Split powder resolution remains unresolved. {json_record(report)}")
        return report

    def _evaluate(self, factor):
        self.bank._live()
        factor = structure._decode(factor)
        if factor.kind not in _COHERENT:
            raise ValueError("Spin replay requires a registered coherent scalar factor.")
        harmonics = {energy: ring.harmonics(factor) for energy, ring in self.rings.items()}
        panels = {energy: ring.synthesize(harmonics[energy]) for energy, ring in self.rings.items()}
        provenance = dict(method="fine_product", positional_order=int(self.count),
                          positional_origin_fraction=self.shift, optical_order=[self.rings[e].order for e in self.energies],
                          optical_interpolant="trigonometric", resolution=self._diagnose(factor, harmonics))
        return panels, json_record(provenance)

    def apply(self, factor):
        factor = structure._decode(factor)
        panels, provenance = self._evaluate(factor)
        xp = self.xp
        result = xp.stack([panels[e] for e in self.energies])
        attrs = dict(self.bank._meta["attrs"], structure_factor=json_record(factor.record()), spin_replay=provenance)
        coords = {name: xr.Variable(dims, data.copy(), attrs=dict(meta))
                  for name, (dims, data, meta) in self.bank._coords.items()}
        return xr.DataArray(result if xp is np else xp.asnumpy(result),
                            dims=self.bank._meta["dims"], coords=coords, attrs=attrs)
