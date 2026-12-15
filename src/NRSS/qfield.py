"""Dimensionless, voxelwise symmetric traceless orientation tensors."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, repeat

import numpy as np

from .backends.arrays import get_namespace_module, inspect_array


def _namespace(value):
    name = inspect_array(value)["namespace"]
    if name not in ("numpy", "cupy"):
        raise TypeError("Q arrays must use NumPy or CuPy.")
    return name


def _member_fields(value, default, shape):
    """Yield either one field per member or an explicitly shared field."""
    if value is None:
        return repeat(default), False
    if np.isscalar(value):
        return repeat(value), False
    if hasattr(value, "ndim"):
        if value.ndim == 0 or tuple(value.shape) == shape:
            return repeat(value), False
        if value.ndim == 1 or value.ndim == 4:
            return iter(value), True
        raise ValueError("Supply a common scalar or ZYX field, or one field per director.")
    if isinstance(value, Iterable):
        return iter(value), True
    raise TypeError("Expected a scalar or iterable of member fields.")


@dataclass(frozen=True)
class QField:
    """Packed Q = (3〈uuᵀ〉 − I)/2 in five real ZYX fields.

    Components are ordered (xx, yy, xy, xz, yz). Arrays are taken by
    reference. Use :meth:`copy` to duplicate the storage. The dimensionless
    "ensemble" optics use the mean squared index as the scalar term.
    "population" optics require an independent aligned fraction f_A.
    """

    components: tuple
    f_A: object = None
    optical_convention: str = "ensemble"

    component_names = ("qxx", "qyy", "qxy", "qxz", "qyz")
    normalization = "(3M-I)/2"
    units = "dimensionless"

    def __post_init__(self):
        object.__setattr__(self, "components", tuple(self.components))
        self.validate()

    @property
    def shape(self):
        return self.components[0].shape

    def named_arrays(self):
        """Return the stored array fields, in packed order."""
        fields = dict(zip(self.component_names, self.components))
        if self.f_A is not None and not np.isscalar(self.f_A):
            fields["f_A"] = self.f_A
        return fields

    def with_arrays(self, fields):
        """Construct a validated QField with replacement array storage."""
        return self.from_tensor(
            *(fields[name] for name in self.component_names),
            f_A=fields.get("f_A", self.f_A), optical_convention=self.optical_convention,
        )

    def copy(self):
        return self.with_arrays({name: arr.copy() for name, arr in self.named_arrays().items()})

    @classmethod
    def from_tensor(
        cls, qxx, qyy=None, qxy=None, qxz=None, qyz=None, *,
        f_A=None, optical_convention="ensemble", units="dimensionless",
        normalization="(3M-I)/2",
    ):
        """Accept five packed arrays or one full ZYX33 symmetric traceless tensor."""
        if units != cls.units or normalization != cls.normalization:
            raise ValueError("Q requires dimensionless (3M-I)/2 normalization.")
        if all(value is None for value in (qyy, qxy, qxz, qyz)):
            tensor = qxx
            xp = get_namespace_module(_namespace(tensor))
            if tensor.ndim != 5 or tensor.shape[-2:] != (3, 3) or tensor.dtype.kind != "f":
                raise ValueError("Full Q must have shape (Z, Y, X, 3, 3) and a real floating dtype.")
            # Bound transient arrays for full tensors, including non-contiguous inputs.
            for plane in tensor:
                if not bool(xp.all(xp.isfinite(plane))):
                    raise ValueError("Full Q must be finite.")
                for row in range(3):
                    for col in range(row):
                        if not bool(xp.all(xp.abs(plane[..., row, col] - plane[..., col, row]) <= 2e-6)):
                            raise ValueError("Full Q must be symmetric.")
                if not bool(xp.all(xp.abs(xp.trace(plane, axis1=-2, axis2=-1)) <= 2e-6)):
                    raise ValueError("Full Q must be traceless.")
            qxx, qyy, qxy, qxz, qyz = (
                tensor[..., i, j] for i, j in ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2))
            )
        return cls((qxx, qyy, qxy, qxz, qyz), f_A, optical_convention)

    def validate(self):
        """Validate packing, finiteness, and positive semidefiniteness by principal minors.

        Shift the diagonal by 4e-6 before evaluating minors to allow 2e-6
        roundoff in the eigenvalues of Q. The trace supplies the upper bound.
        When population data are present, validate the stronger f_A I + 2Q
        condition. Work in slabs and report the number of invalid voxels.
        """
        if self.optical_convention not in ("ensemble", "population"):
            raise ValueError("Q optical_convention must be 'ensemble' or 'population'.")
        if self.optical_convention == "population" and self.f_A is None:
            raise ValueError("Population Q optics require an explicit f_A.")
        if len(self.components) != 5:
            raise ValueError("Expected five packed Q components.")
        namespace = _namespace(self.components[0])
        xp = get_namespace_module(namespace)
        shape = self.shape
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("Q components must have a nonempty ZYX shape.")
        for name, arr in self.named_arrays().items():
            if _namespace(arr) != namespace or arr.shape != shape or arr.dtype.kind != "f":
                raise ValueError(f"{name} must use the same namespace and ZYX shape with a real floating dtype.")
            if namespace == "cupy" and arr.device.id != self.components[0].device.id:
                raise ValueError("All Q arrays must reside on the same CUDA device.")
        f = 1.0 if self.f_A is None else self.f_A
        if np.isscalar(f):
            if np.asarray(f).dtype.kind not in "fiu" or not np.isfinite(f) or not 0 <= f <= 1:
                raise ValueError("f_A must be finite and in [0, 1].")
        else:
            if f.shape != shape:
                raise ValueError("f_A must have the same ZYX shape as the Q components.")

        depth = max(1, 262144 // (shape[1] * shape[2]))
        invalid = xp.asarray(0, dtype=xp.int64)
        for z in range(0, shape[0], depth):
            slab = slice(z, z + depth)
            a, d, b, c, e = (arr[slab].astype(xp.float64, copy=False) for arr in self.components)
            frac = f if np.isscalar(f) else f[slab].astype(xp.float64, copy=False)
            finite = xp.isfinite(a) & xp.isfinite(d) & xp.isfinite(b) & xp.isfinite(c) & xp.isfinite(e)
            bounded = finite & xp.isfinite(frac) & (frac >= 0) & (frac <= 1)
            for component in (a, d, b, c, e):
                bounded &= xp.abs(component) <= 1 + 2e-6
            # Half of f I + 2Q, shifted to accommodate roundoff.
            offset = 0.5 * frac + 2e-6
            g = offset - a - d
            a, d = a + offset, d + offset
            ad, ag, dg = a * d - b * b, a * g - c * c, d * g - e * e
            determinant = ad * g + 2 * b * c * e - a * e * e - d * c * c
            valid = bounded & (a >= 0) & (d >= 0) & (g >= 0)
            valid &= (ad >= 0) & (ag >= 0) & (dg >= 0) & (determinant >= 0)
            invalid += xp.count_nonzero(~valid)
        if int(invalid):
            raise ValueError(f"Q has {int(invalid)} voxels outside the finite physical range.")

    @classmethod
    def from_directors(cls, directors, weights=None, f_A=None, *, optical_convention="ensemble"):
        """Average XYZ unit directors from a stream of ZYX3 arrays.

        Supply weights and f_A as shared scalars or ZYX arrays, or as
        iterables of broadcastable scalar/ZYX values with one entry per member.
        An empty voxel has Q=0 and f_A=0. Directors with w*f_A=0 are ignored.
        Each term contributes its own aligned fraction to the numerator, and
        the denominator is the total weight. The constructor retains no
        member stack.
        """
        members = iter((directors,)) if getattr(directors, "ndim", None) == 4 else iter(directors)
        first = next(members, None)
        if first is None:
            raise ValueError("At least one director field is required.")
        namespace = _namespace(first)
        xp = get_namespace_module(namespace)
        shape = first.shape[:-1]
        if len(shape) != 3 or first.shape[-1] != 3 or min(shape) < 1:
            raise ValueError("Director fields must have shape (Z, Y, X, 3).")
        weight_fields, varying_weights = _member_fields(weights, 1.0, shape)
        fraction_fields, varying_fraction = _member_fields(f_A, 1.0, shape)
        # Use a stable accumulator even for long sequences of float32 members.
        # Each field is released after one pass and the output uses the first
        # director's precision (at least float32).
        total = xp.zeros(shape, dtype=xp.float64)
        aligned = xp.zeros_like(total)
        moments = tuple(xp.zeros_like(total) for _ in range(5))
        end = object()
        for member in chain((first,), members):
            if _namespace(member) != namespace or member.shape != (*shape, 3) or member.dtype.kind != "f":
                raise ValueError("All director fields must have a common namespace, ZYX3 shape and floating dtype.")
            w, f = next(weight_fields, end), next(fraction_fields, end)
            if w is end or f is end:
                raise ValueError("Member field count does not match director count.")
            for value in (w, f):
                if hasattr(value, "ndim") and value.ndim > 0 and _namespace(value) != namespace:
                    raise ValueError("Director and member field namespaces must match.")
            w, f = (xp.broadcast_to(xp.asarray(v), shape) for v in (w, f))
            if w.dtype.kind not in "fiu" or f.dtype.kind not in "fiu":
                raise ValueError("Weights and aligned fractions must be real.")
            if not bool(xp.all(xp.isfinite(w) & (w >= 0) & xp.isfinite(f) & (f >= 0) & (f <= 1))):
                raise ValueError("Weights must be finite and nonnegative, and f_A must be in [0, 1].")
            wf = w.astype(xp.float64, copy=False) * f
            axes = [xp.where(wf > 0, member[..., i], 0).astype(xp.float64, copy=False) for i in range(3)]
            x, y, z = axes
            norm_sq = x*x + y*y + z*z
            if not bool(xp.all((wf == 0) | (xp.abs(norm_sq - 1) <= 2e-6))):
                raise ValueError("Contributing directors must be finite unit vectors.")
            total += w
            aligned += wf
            moments[0][...] += wf * (1.5 * x*x - 0.5)
            moments[1][...] += wf * (1.5 * y*y - 0.5)
            moments[2][...] += wf * (1.5 * x*y)
            moments[3][...] += wf * (1.5 * x*z)
            moments[4][...] += wf * (1.5 * y*z)
            del axes, x, y, z, norm_sq, wf, w, f, member
        if (varying_weights and next(weight_fields, end) is not end) or (
            varying_fraction and next(fraction_fields, end) is not end
        ):
            raise ValueError("Member field count does not match director count.")
        if not bool(xp.all(xp.isfinite(total))):
            raise ValueError("Total director weights must be finite.")

        dtype = np.result_type(first.dtype, np.float32)
        total[total == 0] = 1
        for arr in (*moments, aligned):
            xp.divide(arr, total, out=arr)
        return cls(
            tuple(arr.astype(dtype, copy=False) for arr in moments),
            aligned.astype(dtype, copy=False), optical_convention,
        )
