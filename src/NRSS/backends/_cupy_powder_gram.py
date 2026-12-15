"""Analytic roll averages and shared optical contractions on q shells."""

import numpy as np


def analytic_powers(components, x, xp):
    l, u, d, nt, nb, tb = components
    v = (xp.abs(nt)**2 + xp.abs(nb)**2) / 2
    c = (xp.abs(d)**2 + xp.abs(tb)**2) / 2
    mixed = (1-x)*v
    parallel = xp.abs((1-x)*l - x*u)**2 + x*(1+x)*c + mixed
    perpendicular = xp.abs(u)**2 + (1+x)*c + mixed
    return xp.stack((parallel, perpendicular))


def optical_factors(coefficients):
    """Group exactly equal optical columns, preserving small and complex terms."""
    energy_count, components, fields = coefficients.shape
    vectors = coefficients.reshape(energy_count, -1).T
    component, field = np.divmod(np.flatnonzero(np.any(vectors != 0, axis=1)), fields)
    factors, group = np.unique(vectors[component * fields + field], axis=0, return_inverse=True)
    mapping = np.zeros((components, len(factors), fields), dtype=np.float32)
    mapping[component, group, field] = 1.
    return factors.T, mapping


def optical_grams(components, weights, xp):
    """Accumulate four Hermitian quadratic forms for each physical shell."""
    l, u, d, nt, nb, tb = components

    def product(row):
        return row.conj().swapaxes(-1, -2) @ (weights[..., None] * row)

    v = (product(nt) + product(nb)) / 2
    c = (product(d) + product(tb)) / 2
    u2 = product(u)
    return xp.stack((u2 + v + c, c - v, product(l) - u2 - c, product(l + u) + c))


def gram_entry_bound(grams, xp):
    """Sum the pre-contraction entry magnitudes on each shell."""
    return xp.abs(grams).sum(axis=(0, 2, 3))


def contract_grams(grams, coefficients, x, xp, *, precontraction_scale=None):
    g = xp.einsum("a,jqab,b->jq", coefficients.conj(), grams, coefficients).real
    g0, g1, g2, g3 = g
    s = g0 + x*g1
    p = s + (1-x)*(g2 - x*g3)
    # Bound all terms before optical mixing. Using the four contracted
    # scalars as the scale hides cancellation between optical columns.
    if precontraction_scale is None:
        precontraction_scale = gram_entry_bound(grams, xp) * xp.abs(coefficients).max()**2
    weak = (precontraction_scale > 0) & (xp.minimum(p, s) < 1e-10 * precontraction_scale)
    unstable = (p < 0) | (s < 0) | weak
    return xp.stack((p, s)), unstable
