"""Preflight for the finite coherent Born operator."""

from numbers import Integral

from .contracts import BackendOptionError
from ._optical_coefficients import euler_coefficients


def normalize_sampling(sampling, options, *, annuli=False, radial=False):
    if sampling not in (None, "exact", "compact", "compact_slab"):
        raise BackendOptionError("Choose structure sampling 'exact', 'compact' or 'compact_slab'.")
    if sampling in (None, "exact"):
        return sampling
    if annuli or radial:
        raise BackendOptionError("Compact FFT sampling requires a Cartesian ray observation. Use exact sampling.")
    if options.get("result_layout", "detector") != "detector":
        raise BackendOptionError("Compact sampling requires detector output. Use exact sampling for reductions.")
    if sampling == "compact_slab" and (options.get("detector", {}).get("kind") != "physical"
            or options.get("powder") == "2d" or "sample_rotation_angles" in options):
        raise BackendOptionError("Compact slab sampling requires a fixed physical point panel.")
    return sampling


def split_options(options, *, annuli=False):
    count = options.get("structure_positional_samples")
    resolution = options.get("structure_resolution", "unchecked")
    if resolution not in ("unchecked", "check", "strict"):
        raise BackendOptionError("Choose structure_resolution 'unchecked', 'check' or 'strict'.")
    if count is None:
        if resolution != "unchecked":
            raise BackendOptionError("structure_resolution requires structure_positional_samples.")
        return None, resolution
    if (not isinstance(count, Integral) or isinstance(count, bool)
            or count < options.get("powder_azimuth_samples", 180)):
        raise BackendOptionError("Positional angular samples must be an integer at least as large as the optical order.")
    if (annuli or options.get("powder") != "2d" or options.get("detector", {}).get("kind") != "physical"
            or options.get("result_layout", "detector") != "detector" or "sample_rotation_angles" in options
            or tuple(options.get("k_in", (0., 0., 1.))) != (0., 0., 1.)):
        raise BackendOptionError("Split powder requires a normal-incidence physical 2D powder detector.")
    return int(count), resolution


def check_options(options):
    section = options.get("detector", {}).get("kind") == "fourier_section"
    if section or "depth_sampling" in options:
        raise BackendOptionError("A structure factor requires rays. Run the intrinsic section or continuous-depth diagnostic separately.")
    if (options["fourier_order"] != "physical" or options["projection_convention"] != "physical"
            or options["rotation_convention"] != "reciprocal"):
        raise BackendOptionError("A structure factor requires physical Fourier order and projection with reciprocal rotation.")
    if options.get("interpolation", "linear_amplitude") != "linear_amplitude":
        raise BackendOptionError("A structure factor uses registered linear_amplitude interpolation.")
    if options.get("virtual_pad_material") is not None:
        raise BackendOptionError("Structure-factor virtual padding represents zero excess. Remove virtual_pad_material.")
    if options.get("mixed_precision_mode") not in (None, "off"):
        raise BackendOptionError("A structure factor requires full float32 spatial fields.")
    if options.get("powder") == "3d" or options.get("powder_axis", "beam") != "beam":
        raise BackendOptionError("A structure factor supports fixed rays and normal-incidence beam-axis 2D powder.")
    if options.get("powder") == "2d" and options.get("k_in", (0., 0., 1.)) != (0., 0., 1.):
        raise BackendOptionError("A structure factor with beam-axis powder requires a +Z incident beam.")


def check_morphology(morphology, host):
    if morphology.WindowingType != 0:
        raise BackendOptionError("An active assembly uses a rectangular motif. Set WindowingType=0.")
    start, _, end = morphology.EAngleRotation
    if float(start) != float(end):
        raise BackendOptionError("An active assembly uses one lab field. Set EAngleRotation=[0, 1, 0] or specify a single angle.")
    if isinstance(host, int):
        material = morphology.materials.get(host)
        if material is None:
            raise BackendOptionError(f"Structure host material {host} is not present.")
        for energy in morphology.Energies:
            row = (material.opt_constants or {}).get(energy)
            if row is None:
                raise BackendOptionError(f"Structure host material {host} is missing optics at {energy:g} eV.")
            if not morphology._material_is_explicit_isotropic(material) and tuple(row[:2]) != tuple(row[2:]):
                raise BackendOptionError(f"Structure host material {host} must be isotropic. Declare a uniform isotropic host.")


def host_coefficients(morphology, host, energies):
    if isinstance(host, int):
        optical = morphology.materials[host].opt_constants
        return [euler_coefficients(optical[energy])[0] for energy in energies]
    return [0j] * len(energies)
