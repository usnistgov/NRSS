"""Host optical factors for compact bases. Work in n - 1 until storage."""


def _principal(row):
    # Convert NumPy scalar inputs *before* arithmetic to avoid float32 promotion.
    dp, bp, do, bo = map(float, row)
    p, o = complex(-dp, bp), complex(-do, bo)
    gap = p - o
    mean = o if p == o else (p + 2 * o) / 3
    diagonal = mean * (2 + mean)
    delta = gap * (2 + p + o)
    return diagonal, delta, gap, o, mean


def euler_coefficients(row):
    """Return mean(n)^2 - 1, no^2 - mean(n)^2 and ne^2 - no^2."""
    diagonal, delta, gap, o, mean = _principal(row)
    # Form no - mean(n) directly from the gap, even for one-ULP splitting.
    aligned = (-gap / 3) * (2 + o + mean)
    return diagonal, aligned, delta


def q_coefficients(row, convention, fraction_basis, f_A):
    """Keep mean(n^2) distinct from mean(n)^2 and leave spatial f_A on device."""
    diagonal, delta, gap, _, _ = _principal(row)
    offset = (2 / 9) * gap**2
    tensor = (2 / 3) * delta
    if convention == "ensemble":
        return diagonal + offset, 0j, tensor
    if fraction_basis:
        return diagonal, offset, tensor
    fraction = 0.0 if f_A is None else float(f_A)
    return diagonal + fraction * offset, 0j, tensor
