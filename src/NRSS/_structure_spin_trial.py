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
        if factor.kind in _RADIAL:
            report.update(positional="passed", max_relative_I_drift=0., max_absolute_A_drift=0.,
                          positional_reason="The structure factor is constant in angle on each required ring.")
        else:
            larger = 2 * self.count
            error_I, error_A = 0., 0.
            try:
                overhead = self.estimate - self.bank.describe()["retained_bytes"]
                for count, shift in ((self.count, .5), (larger, 0.)):
                    test = SpinReplay(self.bank, count=count, shift=shift, xp=self.xp,
                                      max_bytes=self.max_bytes-overhead)
                    for energy, ring in test.rings.items():
                        a, b, _ = baseline[energy]
                        aa, bb, _ = ring.harmonics(factor)
                        if not a.size:
                            continue
                        xp = self.xp
                        sector = 2*b/np.pi
                        other_sector = 2*bb/np.pi
                        intensities = xp.stack((a, a+sector, a-sector))
                        refined = xp.stack((aa, aa+other_sector, aa-other_sector))
                        reference_peak = xp.max(xp.abs(refined), axis=1, keepdims=True)
                        resolved = (reference_peak > 0.) & (xp.abs(refined) > 1e-4*reference_peak)
                        drift = xp.where(resolved, abs(intensities-refined), 0.) / xp.where(resolved, abs(refined), 1.)
                        error_I = max(error_I, float(drift.max()))
                        live = resolved[1] & resolved[2] & (a > 0.) & (aa > 0.)
                        aa_drift = abs(sector/xp.where(live, a, 1.) - other_sector/xp.where(live, aa, 1.))
                        error_A = max(error_A, float(xp.where(live, aa_drift, 0.).max()))
                    report["probes"].append({"positional_order": count, "origin_fraction": shift})
                    del test
            except (MemoryError, ValueError) as error:
                report.update(positional="unresolved", positional_reason=str(error))
            else:
                passed = error_I <= .005 and error_A <= .002
                report.update(positional="passed" if passed else "unresolved", max_relative_I_drift=error_I,
                              max_absolute_A_drift=error_A,
                              positional_reason="Compared all required rings at a half-step and doubled order.")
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
