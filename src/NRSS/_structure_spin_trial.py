"""Fixed-detector split angular replay experiment for complete 2D spin rings."""

import json
import math
from numbers import Integral

import numpy as np
import xarray as xr

from . import structure
from ._morphology_hdf5 import json_record
from ._structure_annuli import _periodic_interpolation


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
        power = xp.asarray(power)
        q = np.asarray(nodes["q"]).reshape(-1, order, 3)
        radius = np.linalg.norm(q[:, 0, :2], axis=1)
        farthest = radius.argmax()
        if radius[farthest] == 0:
            raise ValueError("Spin replay needs a nonzero ring to establish the angular origin.")
        e0 = q[farthest, 0, :2] / radius[farthest]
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
        self.index = xp.asarray(nodes["target_map"])
        self.live = xp.asarray(nodes["target_live"])
        chi = xp.asarray(nodes["chi"])
        self.cos_chi, self.sin_chi = xp.cos(2 * chi), xp.sin(2 * chi)
        self.omega = None if nodes["target_omega"] is None else xp.asarray(nodes["target_omega"])
        self.rings = len(radius)
        beta = (xp.arange(count, dtype=xp.float64) + shift) * (2 * np.pi / count)
        xy = xp.cos(beta)[:, None] * xp.asarray(e0) + xp.sin(beta)[:, None] * xp.asarray(e1)
        self.q = xp.empty((self.rings, count, 3), dtype=xp.float64)
        self.q[:, :, :2] = xp.asarray(radius)[:, None, None] * xy
        self.q[:, :, 2] = self.radial_q[:, 2, None]
        self.optics = _periodic_interpolation(xp, terms, count, shift)

    def harmonics(self, factor):
        xp = self.xp
        if factor.kind in _RADIAL:
            return self.mean * structure._weights(factor, self.radial_q, xp)
        w = structure._weights(factor, self.q.reshape(-1, 3), xp).reshape(self.rings, self.count)
        return (self.optics * w).mean(axis=-1)

    def panel(self, factor):
        a, b, c = self.harmonics(factor)[:, self.index]
        result = a + b * self.cos_chi + c * self.sin_chi
        if self.omega is not None:
            result *= self.omega
        return self.xp.where(self.live, result, self.xp.nan).reshape(self.shape)


class SpinReplay:
    """Evaluate the trigonometric interpolant of the bank's measured optical nodes."""

    def __init__(self, bank, *, count, shift=0., xp=np, max_bytes=256 * 2**20):
        bank._live()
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
        samples = sum(len(p["q"]) // p["n_angles"] for p in bank._payloads) * int(count)
        # Allow simultaneous q, optical/interpolation, positional, FFT and product
        # buffers, including one bounded positional evaluator chunk.
        estimate = bank.describe()["retained_bytes"] + 208 * samples + 40 * 2**20
        headroom = max_bytes if xp is np else min(max_bytes, xp.cuda.runtime.memGetInfo()[0] // 3)
        if estimate > headroom:
            raise ValueError(f"Spin replay estimates {estimate} bytes against a {headroom}-byte workspace cap.")
        self.bank = bank
        self.xp = xp
        self.estimate = estimate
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

    def apply(self, factor):
        self.bank._live()
        factor = structure._decode(factor)
        if factor.kind not in _COHERENT:
            raise ValueError("Spin replay requires a registered coherent scalar factor.")
        xp = self.xp
        panels = {e: ring.panel(factor) for e, ring in self.rings.items()}
        result = xp.stack([panels[e] for e in self.energies])
        attrs = dict(self.bank._meta["attrs"])
        attrs["structure_factor"] = json_record(factor.record())
        attrs["spin_replay"] = json_record(
            dict(method="fine_product", positional_order=int(self.count), positional_origin_fraction=self.shift,
                 optical_order=[self.rings[e].order for e in self.energies], optical_interpolant="trigonometric")
        )
        coords = {name: xr.Variable(dims, data.copy(), attrs=dict(meta))
                  for name, (dims, data, meta) in self.bank._coords.items()}
        return xr.DataArray(result if xp is np else xp.asnumpy(result),
                            dims=self.bank._meta["dims"], coords=coords, attrs=attrs)
