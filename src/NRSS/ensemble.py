"""Incoherent number-weighted ensembles of per-particle sector intensities."""

from collections.abc import Sequence

import numpy as np
import xarray as xr


_DIMENSIONS = ("particle", "energy", "q")
_SECTORS = ("I_para", "I_perp")
_CONVENTIONS = (
    "radial_semantics", "total_chi_wedge_deg", "sector_polarization_offset_deg",
    "chi_reduction", "intensity_measure",
)


def _array_module(device):
    if device == "cpu":
        return np
    if device == "gpu":
        from .backends.cupy_rsoxs import require_cupy_modules

        return require_cupy_modules()[0]
    raise ValueError("device must be 'cpu' or 'gpu'.")


def _array(xp, values):
    if xp is np and hasattr(values, "get"):
        values = values.get()
    return xp.asarray(values, dtype=xp.float64)


def stack_particle_sectors(
    results: Sequence[xr.Dataset], diameter_nm, *, intensity_units, device="cpu",
) -> xr.Dataset:
    """Stack `result_layout="i_para_i_perp"` results on the same physical grid.

    Intensity values already represent a single particle in the declared units.
    Supply an optional all-chi `I` channel in every input to retain it.
    Missing samples stay NaN. Use `device="gpu"` to keep the stack resident.
    """
    if not results:
        raise ValueError("Supply at least one particle result.")
    if not isinstance(intensity_units, str) or not intensity_units.strip():
        raise ValueError("Declare the per-particle intensity units.")
    diameter = np.asarray(diameter_nm, dtype=np.float64)
    if diameter.shape != (len(results),) or np.any(~np.isfinite(diameter) | (diameter <= 0)):
        raise ValueError("Supply one positive finite diameter in nm for each particle.")

    first = results[0]
    channels = (*_SECTORS, "I") if "I" in first else _SECTORS
    convention = {key: first.attrs.get(key) for key in _CONVENTIONS}
    for result in results:
        if result.attrs.get("radial_coordinate_mode") == "per_slice_q_abs":
            raise ValueError("Select a common physical q grid before stacking particles.")
        if (not {"energy", "q"} <= set(result.coords)
                or any(name not in result or result[name].dims != ("energy", "q") for name in channels)):
            raise ValueError("Each particle requires matching sector variables on (energy, q).")
        if ("I" in result) != ("I" in first):
            raise ValueError("Provide the all-chi I for all particles or omit it for all particles.")
        if not first.energy.variable.equals(result.energy.variable) or not first.q.variable.equals(result.q.variable):
            raise ValueError("Particle energy and q coordinates must match exactly.")
        if any(result.attrs.get(key) != value for key, value in convention.items()):
            raise ValueError("Particle intensity, q and sector conventions must match.")
        if any(result[name].attrs.get("units", intensity_units) != intensity_units for name in channels):
            raise ValueError("Particle intensity units must match the declared units.")

    xp = _array_module(device)
    grid = {
        key: coord.variable for key, coord in first.coords.items()
        if set(coord.dims) <= {"energy", "q"}
        and all(key in result.coords and coord.variable.equals(result.coords[key].variable) for result in results)
    }
    return xr.Dataset(
        {name: (_DIMENSIONS, xp.stack([_array(xp, result[name].data) for result in results]),
                {"units": intensity_units}) for name in channels},
        coords={**grid, "particle": np.arange(len(results)), "diameter_nm": ("particle", diameter, {"units": "nm"})},
        attrs={**{key: value for key, value in convention.items() if value is not None},
               "intensity_units": intensity_units},
    )


def reweight_particle_sectors(
    sectors: xr.Dataset, number_weights, *, device="cpu",
) -> xr.Dataset:
    """Mix per-particle intensity before computing A, using number fractions.

    Supply weights in particle order as one vector or a batch of vectors. A
    DataArray can label the particle axis and any leading distribution axes.
    Positive weight on a missing sector makes both combined sectors missing.
    The output includes the corresponding unsupported number fraction.
    All-zero weights and undefined anisotropy return NaN.
    """
    if any(name not in sectors or sectors[name].dims != _DIMENSIONS for name in _SECTORS):
        raise ValueError("I_para and I_perp require (particle, energy, q) dimensions.")
    if "I" in sectors and sectors.I.dims != _DIMENSIONS:
        raise ValueError("All-chi I requires (particle, energy, q) dimensions.")
    count = sectors.sizes["particle"]
    if not count:
        raise ValueError("Supply at least one particle.")
    xp = _array_module(device)
    coordinates = {}
    if isinstance(number_weights, xr.DataArray):
        axes = number_weights.dims[:-1]
        if (number_weights.dims[-1:] != ("particle",)
                or not number_weights.particle.variable.equals(sectors.particle.variable)
                or {"energy", "q"} & set(axes)):
            raise ValueError("Number weights must have the same labeled particle axis last.")
        coordinates.update({name: number_weights.coords[name] for name in axes if name in number_weights.coords})
        number_weights = number_weights.data
    else:
        axes = None
    weights = _array(xp, number_weights)
    if weights.ndim < 1 or weights.shape[-1] != count:
        raise ValueError("The last weight dimension must match the number of particles.")
    if bool(xp.any(~xp.isfinite(weights) | (weights < 0))):
        raise ValueError("Number weights must be nonnegative and finite.")
    if axes is None:
        axes = ("distribution",) if weights.ndim == 2 else tuple(
            f"distribution_{i}" for i in range(weights.ndim - 1)
        )
    largest = weights.max(axis=-1, keepdims=True)
    active = largest > 0
    scaled = weights / xp.where(active, largest, 1)
    fractions = scaled / xp.where(active, scaled.sum(axis=-1, keepdims=True), 1)
    positive = (weights > 0).astype(xp.float64)
    output_shape = (*weights.shape[:-1], sectors.sizes["energy"], sectors.sizes["q"])

    def mix(values, supported):
        missing = (~supported).reshape(count, -1)
        unsupported = xp.where(active, fractions @ missing, xp.nan).reshape(output_shape)
        complete = active & (positive @ missing == 0)
        outputs = [
            xp.where(complete, fractions @ xp.where(supported, value, 0).reshape(count, -1), xp.nan)
              .reshape(output_shape) for value in values
        ]
        return outputs, unsupported

    para, perp = (_array(xp, sectors[name].data) for name in _SECTORS)
    (p, s), unsupported = mix((para, perp), xp.isfinite(para) & xp.isfinite(perp))
    denom = p + s
    valid = xp.isfinite(denom) & (denom != 0)
    anisotropy = xp.where(valid, (p-s)/xp.where(valid, denom, 1), xp.nan)
    dimensions = (*axes, "energy", "q")
    values = {name: (dimensions, value, dict(sectors[name].attrs)) for name, value in zip(_SECTORS, (p, s))}
    values.update(A=(dimensions, anisotropy), unsupported_number_fraction=(dimensions, unsupported))
    if "I" in sectors:
        i = _array(xp, sectors.I.data)
        (intensity,), i_unsupported = mix((i,), xp.isfinite(i))
        values["I"] = (dimensions, intensity, dict(sectors.I.attrs))
        values["I_unsupported_number_fraction"] = (dimensions, i_unsupported)
    grid = {name: coord.variable for name, coord in sectors.coords.items() if set(coord.dims) <= {"energy", "q"}}
    return xr.Dataset(
        values, coords={**grid, **coordinates},
        attrs={**sectors.attrs, "ensemble_weighting": "normalized_number", "ensemble_support": "strict"},
    )
