"""Preflight for the finite coherent Born operator."""

from .contracts import BackendOptionError
from ._optical_coefficients import euler_coefficients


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
