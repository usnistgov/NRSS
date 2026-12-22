"""Finite coherent assembly specifications in Cartesian nanometres."""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class _Factor:
    kind: str
    parameters: tuple

    def record(self):
        return {"kind": self.kind, **dict(self.parameters)}

    def evaluate(self, q_xyz_nm_inv):
        """Return dimensionless per-site weights at signed Cartesian q."""
        q = np.asarray(q_xyz_nm_inv, dtype=np.float64)
        if q.ndim == 0 or q.shape[-1] != 3 or not np.isfinite(q).all():
            raise ValueError("Supply finite signed q with trailing dimension three.")
        return _weights(self, q.reshape(-1, 3), np).reshape(q.shape[:-1])


def _factor(kind, **parameters):
    return _Factor(kind, tuple(parameters.items()))


def _points(values, width, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != width or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain a nonempty N × {width} array of finite coordinates.")
    return tuple(map(tuple, array.tolist()))


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def _counts(repeats, count):
    if isinstance(repeats, Integral):
        repeats = (repeats,)
    result = tuple(repeats)
    if len(result) != count or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1 for n in result):
        raise ValueError("Supply one positive integer repeat count per lattice vector.")
    return tuple(map(int, result))


def _rotate(vectors, azimuth_deg):
    angle = math.radians(float(azimuth_deg))
    if not math.isfinite(angle):
        raise ValueError("azimuth_deg must be finite.")
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(vectors) @ ((c, s, 0.), (-s, c, 0.), (0., 0., 1.))


def unity():
    """Bypass the structure factor and retain the ordinary Born route."""
    return _factor("unity")


def from_coordinates(*, xy_nm=None, xyz_nm=None, projection=None):
    """Place identical motifs at explicit Cartesian sites with a common anchor."""
    if xy_nm is not None and xyz_nm is None and projection in (None, "in_plane"):
        xyz_nm = tuple((*point, 0.) for point in _points(xy_nm, 2, "xy_nm"))
    elif xyz_nm is None or xy_nm is not None or projection is not None:
        raise ValueError("Provide xy_nm with optional projection='in_plane', or full xyz_nm.")
    return _factor("coordinates", xyz_nm=_points(xyz_nm, 3, "xyz_nm"))


def lattice(*, vectors_nm, repeats, fractional_basis=None):
    """Finite translations from one to three independent real-space vectors."""
    vectors = _points(vectors_nm, 3, "vectors_nm")
    d = len(vectors)
    if d > 3 or np.linalg.matrix_rank(vectors) != d:
        raise ValueError("Lattice vectors must be independent.")
    basis = (tuple(0. for _ in vectors),) if fractional_basis is None else _points(
        fractional_basis, d, "fractional_basis",
    )
    if len(set(basis)) != len(basis) or any(not 0 <= v < 1 for row in basis for v in row):
        raise ValueError("Fractional basis sites must be distinct and in the half-open unit cell.")
    return _factor("lattice", vectors_nm=vectors, repeats=_counts(repeats, d), fractional_basis=basis)


def line(*, spacing_nm, repeats, azimuth_deg=0.):
    """A finite chain on the sample plane."""
    d = _positive(spacing_nm, "spacing_nm")
    return lattice(vectors_nm=_rotate(((d, 0., 0.),), azimuth_deg), repeats=repeats)


def rectangular(*, lengths_nm, repeats, azimuth_deg=0.):
    """A finite rectangular patch with explicit Cartesian spacings."""
    a, b = (_positive(d, "lengths_nm") for d in lengths_nm)
    return lattice(vectors_nm=_rotate(((a, 0., 0.), (0., b, 0.)), azimuth_deg), repeats=repeats)


def triangular(*, spacing_nm, repeats=None, azimuth_deg=0., ideal=False):
    """Declare a finite triangular patch or the corresponding ideal lattice."""
    d = _positive(spacing_nm, "spacing_nm")
    vectors = _rotate(((d, 0., 0.), (.5*d, math.sqrt(3)/2*d, 0.)), azimuth_deg)
    if ideal:
        if repeats is not None:
            raise ValueError("Ideal lattices do not have finite repeats.")
        return periodic_lattice(vectors_nm=vectors)
    if repeats is None:
        raise ValueError("Finite triangular lattices require repeats.")
    return lattice(vectors_nm=vectors, repeats=repeats)


def periodic_lattice(*, vectors_nm, fractional_basis=None):
    """Declare signed orders for a planar lattice of identical external motifs."""
    from ._structure_orders import periodic_lattice as build

    return build(vectors_nm=vectors_nm, fractional_basis=fractional_basis)


def repeat_cell(*, axes="xy", sites_per_cell=1, ideal=True):
    """Treat the complete voxel input as a periodic fundamental cell."""
    from ._structure_orders import repeat_cell as build

    return build(axes=axes, sites_per_cell=sites_per_cell, ideal=ideal)


def orders(morphology, periodic, *, host, q_max_nm_inv, normalization="per_site"):
    """Return signed reciprocal orders, complex tensors and integrated masses."""
    from ._structure_orders import orders as evaluate

    return evaluate(morphology, periodic, host=host, q_max_nm_inv=q_max_nm_inv,
                    normalization=normalization)


def order_powder(table, *, q_edges_nm_inv, radial="rho", wedge_deg=90., density=False,
                 wedge_azimuth_deg=0., detector=None):
    """Reduce periodic orders over known transverse apertures."""
    from ._structure_orders import order_powder as reduce
    return reduce(table, q_edges_nm_inv=q_edges_nm_inv, radial=radial, wedge_deg=wedge_deg, density=density,
                  wedge_azimuth_deg=wedge_azimuth_deg, detector=detector)


def table(*, q_nm_inv, values, radial="q", tail=None):
    """Interpolate a nonnegative radial factor. An explicit 'unity' tail is optional."""
    q = np.asarray(q_nm_inv, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if (q.ndim != 1 or len(q) < 2 or q.shape != y.shape or not np.isfinite(q).all()
            or not np.isfinite(y).all() or q[0] < 0 or np.any(np.diff(q) <= 0) or np.any(y < 0)):
        raise ValueError("A factor table requires increasing nonnegative q and finite nonnegative values.")
    if radial not in ("q", "rho") or tail not in (None, "unity"):
        raise ValueError("Use radial='q' or 'rho', with a missing-data error or explicit tail='unity'.")
    return _factor("table", q_nm_inv=tuple(q.tolist()), values=tuple(y.tolist()), radial=radial, tail=tail)


def hardsphere(*, radius_nm, volume_fraction):
    """Percus–Yevick hard spheres using the uniform fluid solution."""
    eta = float(volume_fraction)
    if not 0 <= eta < .49:
        raise ValueError("Hard-sphere volume_fraction must be in [0, 0.49) for the fluid model.")
    return _factor("hardsphere", radius_nm=_positive(radius_nm, "radius_nm"), volume_fraction=eta)


def _decode(record):
    if isinstance(record, _Factor):
        return record
    if not isinstance(record, dict):
        raise ValueError("structure_factor requires an NRSS.structure declaration.")
    options = dict(record)
    kind = options.pop("kind", None)
    builder = {"unity": unity, "table": table, "coordinates": from_coordinates,
               "lattice": lattice, "hardsphere": hardsphere}.get(kind)
    if isinstance(kind, str) and kind.startswith("trial_"):
        from ._structure_positional_trial import decode

        return decode(kind, options)
    if builder is None:
        raise ValueError(f"Unknown structure_factor kind {kind!r}.")
    return builder(**options)


def _normalize_options(options):
    """Canonicalize declarations before they enter results or HDF5 metadata."""
    request = options.get("structure_factor")
    factor = None if request is None else _decode(request)
    if factor is None or factor.kind == "unity":
        options.pop("structure_factor", None)
        options.pop("structure_host", None)
    else:
        host = options.get("structure_host")
        if isinstance(host, Integral) and not isinstance(host, (bool, np.bool_)) and host >= 1:
            options["structure_host"] = int(host)
        elif not isinstance(host, str) or host not in ("vacuum", "already_excess"):
            raise ValueError("An active structure factor requires structure_host as an isotropic material ID, 'vacuum' or 'already_excess'.")
        options["structure_factor"] = factor.record()


def _phase_power(q, positions, xp):
    count = len(positions)
    if len(q) and q.dtype == positions.dtype == np.float64:
        if xp is np and count == 2:
            # Squared half angle preserves weak peaks near pair extinctions.
            phase = q @ (positions[1] - positions[0])
            tau = 2 * np.pi
            phase -= tau * np.rint(phase / tau)
            cosine = np.cos(0.5 * phase)
            return 2.0 * cosine * cosine
        # Bound the serial device sum to the small motifs tested in full replay.
        if 2 <= count <= 32 and getattr(xp, "__name__", None) == "cupy":
            from ._structure_phase_gpu import phase_power

            return phase_power(q, positions)
    # Subtract a common position before generating phases. Its phase cancels
    # in scalar powers, including when the list has very large coordinates.
    positions = positions - positions[0]
    result = xp.empty(len(q), dtype=xp.float64)
    for begin in range(0, len(q), 1024):
        samples = q[begin:begin+1024]
        total = xp.zeros(len(samples), dtype=xp.complex128)
        for start in range(0, len(positions), 512):
            phase = samples @ positions[start:start+512].T
            phase = phase - (2*np.pi) * xp.rint(phase / (2*np.pi))
            total += xp.exp(-1j*phase).sum(axis=1)
        result[begin:begin+len(samples)] = xp.abs(total)**2 / len(positions)
    return result


def _py_hardsphere(q, radius, eta, xp):
    # Direct correlation inside one diameter is -(a+b*r+c*r^3),
    # with r in diameters. S = 1/(1 - density * Fourier(c)).
    # Wertheim and Thiele, Phys. Rev. Lett. 10, 321 and JCP 39, 474 (1963).
    if eta == 0:
        return xp.ones(len(q), dtype=xp.float64)
    a = (1+2*eta)**2 / (1-eta)**4
    b = -6*eta*(1+eta/2)**2 / (1-eta)**4
    c = eta*a/2
    x = 2*radius*q
    small = x < 1.5
    xs = xp.where(small, x, 0.)
    z = xp.where(small, 1., x)
    sz, cz = xp.sin(z), xp.cos(z)
    moments = ((sz-z*cz)/z**3,
               (-z*z*cz + 2*z*sz + 2*(cz-1))/z**4,
               (-z**4*cz + 4*z**3*sz + 12*z*z*cz - 24*z*sz + 24*(1-cz))/z**6)
    terms = []
    for n, moment in zip((2, 3, 5), moments):
        coeff = [(-1)**m / (math.factorial(2*m+1)*(n+2*m+1)) for m in range(10)]
        series = xp.full_like(x, coeff[-1])
        for value in reversed(coeff[:-1]):
            series = value + xs*xs*series
        terms.append(xp.where(small, series, moment))
    return 1/(1 + 24*eta*(a*terms[0] + b*terms[1] + c*terms[2]))


def _lattice_chains(xp, angular, counts):
    cycles = angular/(2*np.pi)
    residual = cycles - xp.rint(cycles)
    return (counts * (xp.sinc(counts*residual) / xp.sinc(residual))**2).prod(axis=-1)


def _radial_weights(kind, settings, radius, xp):
    if kind == "unity":
        return xp.ones(len(radius), dtype=xp.float64)
    if kind == "hardsphere":
        return _py_hardsphere(radius, settings["radius_nm"], settings["volume_fraction"], xp)
    axis = settings["q_nm_inv"]
    if settings["tail"] is None and bool(xp.any((radius < axis[0]) | (radius > axis[-1]))):
        raise ValueError("Structure table lacks required q support. Extend the table or declare a unity tail.")
    return xp.interp(radius, xp.asarray(axis), xp.asarray(settings["values"]), left=1., right=1.)


def _weights(factor, q, xp):
    settings = dict(factor.parameters)
    if factor.kind == "unity":
        return xp.ones(len(q), dtype=xp.float64)
    if factor.kind == "coordinates":
        points = settings["xyz_nm"]
        if len(points) == 1:
            return xp.ones(len(q), dtype=xp.float64)
        return _phase_power(q, xp.asarray(points), xp)
    if factor.kind == "lattice":
        vectors = xp.asarray(settings["vectors_nm"])
        chains = _lattice_chains(xp, q @ vectors.T, xp.asarray(settings["repeats"]))
        fractions = settings["fractional_basis"]
        # One site has unit phase power for any finite q, regardless of its offset.
        if len(fractions) == 1:
            return chains
        basis = xp.asarray(fractions) @ vectors
        return chains * _phase_power(q, basis, xp)
    if factor.kind in ("table", "hardsphere"):
        coordinates = q[:, :2] if settings.get("radial") == "rho" else q
        return _radial_weights(factor.kind, settings, xp.linalg.norm(coordinates, axis=1), xp)
    if factor.kind.startswith("trial_"):
        from ._structure_positional_trial import weights

        return weights(factor, q, xp)
    raise ValueError(f"Unsupported structure factor {factor.kind!r}.")


def annuli(rho_edges_nm_inv, *, wedge_deg=90., wedge_azimuth_deg=0.):
    """Specify a transverse-area powder measurement in inverse nanometres."""
    from ._structure_annuli import annuli as measurement

    return measurement(rho_edges_nm_inv,wedge_deg=wedge_deg,wedge_azimuth_deg=wedge_azimuth_deg)


def _prepare_inputs(morph,host,max_bytes):
    from .backends.cupy_rsoxs import require_cupy_modules

    if morph.backend != "cupy-rsoxs":
        raise ValueError("Structure responses require the cupy-rsoxs backend.")
    if "structure_factor" in morph._backend_options:
        raise ValueError("Remove the morphology's structure_factor before preparing a separate response.")
    if isinstance(host, Integral) and not isinstance(host, (bool, np.bool_)) and host > 0:
        host = int(host)
    elif host not in ("vacuum", "already_excess"):
        raise ValueError("Choose an isotropic material ID, 'vacuum' or 'already_excess' for host.")
    if not isinstance(max_bytes, Integral) or isinstance(max_bytes, (bool, np.bool_)) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    runtime = morph._backend_runtime
    runtime._validate_supported_config(morph)
    cp, _ = require_cupy_modules()
    return runtime,cp,host


def prepare(morph, *, host, for_factors=(), max_bytes=256*2**20, annuli=None, sampling=None):
    """Retain ray powers or annulus harmonics with optional explicit compact sampling."""
    from .backends._cupy_structure import prepare_response
    from .backends._cupy_structure_options import normalize_sampling
    from ._structure_response import PreparedResponse

    factors = tuple(_decode(factor) for factor in for_factors)
    radial = getattr(morph, "_prepare_radial_response", None)
    sampling = normalize_sampling(sampling, morph._backend_options, annuli=annuli is not None,
                                  radial=radial is not None)
    if radial is not None:
        return radial(host, factors=factors, max_bytes=max_bytes, annuli=annuli)
    runtime,cp,host = _prepare_inputs(morph,host,max_bytes)
    if annuli is not None:
        from ._structure_annuli import prepare as prepare_annuli

        return prepare_annuli(morph,host,cp,annuli,max_bytes,factors=factors)
    source = prepare_response(runtime, morph, cp, host, max_bytes=max_bytes, factors=factors, sampling=sampling)
    return PreparedResponse.from_source(source, host)


def load(path, *, max_bytes=256*2**20):
    """Load a checksummed structure response without a morphology."""
    from ._structure_response import PreparedResponse

    return PreparedResponse.load(path, max_bytes=max_bytes)


def stream(morph, *, factors, host, sink, max_bytes=256*2**20, annuli=None, sampling=None,
           positional_samples=None, resolution="unchecked", replay="cpu"):
    """Deliver ordered packings. Annuli prepare one optical block at a time."""
    packings = tuple(_decode(factor) for factor in factors)
    if annuli is not None:
        from ._structure_annuli import stream as stream_annuli
        from .backends._cupy_structure_options import normalize_sampling

        normalize_sampling(sampling, morph._backend_options, annuli=True)
        if positional_samples is not None or resolution != "unchecked" or replay != "cpu":
            raise ValueError("Annulus streaming has its own quadrature. Use a retained bank for optional CuPy replay.")
        if hasattr(morph, "_prepare_radial_response"):
            cp = morph._xp
        else:
            _,cp,host = _prepare_inputs(morph,host,max_bytes)
        if packings:
            stream_annuli(morph,host,cp,annuli,max_bytes,packings,sink)
        return
    with prepare(morph, host=host, for_factors=packings, max_bytes=max_bytes, sampling=sampling) as response:
        for packing, result in response.iter_apply(packings, replay=replay, positional_samples=positional_samples,
                                                   resolution=resolution, max_bytes=max_bytes):
            sink(packing, result)
