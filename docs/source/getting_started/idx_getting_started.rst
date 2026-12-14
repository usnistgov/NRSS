.. _Getting_Started:

===============
Getting Started
===============

Hardware Requirements
_____________________
.. warning::
    The maintained CuPy simulation backend requires a compatible NVIDIA GPU.

Installation on Linux
_____________________

Install `uv <https://docs.astral.sh/uv/>`_ and a compatible NVIDIA driver
and CUDA 13 toolkit. Clone the project and create the environment.

.. code-block:: bash

    git clone https://github.com/usnistgov/NRSS.git
    cd NRSS
    uv sync --locked --python 3.12
    uv run --locked python -m pytest tests/smoke -m "not gpu"

Select a GPU with ``CUDA_VISIBLE_DEVICES`` before running a simulation.
The compact CuPy solver accepts historical NRSS backend and execution
path names as deprecated aliases.

NRSS Tutorials
__________

Several tutorials are available in the `tutorials <https://github.com/usnistgov/NRSS/tree/main/tutorials>`_ 
folder. Most of these tutorials include Jupyter notebooks with explanatory prose, example code, and code use strategies.

For all tutorials, it is recommended to copy the entire tutorial folder out of the installed repository location before 
running, because some tutorials will generate file changes and new serialized objects within repository directories.

kkcalc for NRSS
^^^^^^^^^^^^^^^
This Jupyter notebook series describes how to convert Near Edge X-ray Absorption Fine Structure 
(NEXAFS) data into a complex index of refraction for use in NRSS computations. Conditioning of the NEXAFS and the use of the 
`kkcalc library <https://github.com/benajamin/kkcalc>`_ to develop this complex index are demonstrated.
Both notebooks additionally include calculation code to predict binary contrast from pairs of complex 
indices in real materials.

Tutorial Series Overview
^^^^^^^^^^^^^^^^^^^^^

NRSS provides several tutorial series to help you get started with different aspects of the software:

3D Polymer Adsorption
--------------------
A series of tutorials demonstrating NRSS modeling and simulation capabilities:

1. `Basic Model Setup <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/01_polymer_adsorption_model.ipynb>`_: Introduction to setting up NRSS simulations, including environment configuration, defining model parameters, and working with optical constants for materials like polystyrene (PS) and silicon dioxide (SiO2).

2. `Function Framework <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/02_polymer_adsorption_functions.ipynb>`_: Creates a code framework around the basic model for rapid exploration, organizing model construction into functions with arguments.

3. `Parameter Sweeps <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/03_polymer_adsorption_sweeps.ipynb>`_: Demonstrates automated parameter sweeps using Python loop structures, with results saved using pickle.

4. `Streamlined Sweeps <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/04_polymer_adsorption_sweep_streamlined.ipynb>`_: A more efficient implementation of parameter sweeps using imported library functions, demonstrated with PMMA as the example material.

5. `Basic Visualization <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/05_visualizing_simulation_results.ipynb>`_: Examining and plotting NRSS simulation results using matplotlib.

6. `Advanced Visualization <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/3D_polymer_adsorption/06_visualizing_sweeps_of_sweeps.ipynb>`_: Creating animations from parameter sweep results using ffmpeg.


Multi-Walled Carbon Nanotubes (MWCNTs)
------------------------------------
This series focuses on applying NRSS to study the structure and properties of multi-walled carbon nanotubes using various experimental techniques and modeling approaches.

1. `RSoXS Analysis <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/MWCNTs/nb1_rsoxs.ipynb>`_: A detailed walkthrough of resonant soft X-ray scattering data processing for MWCNT samples. Learn how to import, process, and analyze RSoXS data, including background subtraction, normalization, and initial interpretation.

2. `NEXAFS Analysis <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/MWCNTs/nb2_nexafs.ipynb>`_: Covers the analysis of Near Edge X-ray Absorption Fine Structure spectroscopy data from MWCNTs. Understand how to extract chemical and structural information from NEXAFS spectra and prepare this information for use in NRSS modeling.

3. `NRSS Modeling <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/MWCNTs/nb3_nrss.ipynb>`_: Demonstrates how to build and apply NRSS models to MWCNT systems. Learn to combine RSoXS and NEXAFS data with NRSS modeling to extract detailed structural information about MWCNT organization and properties.

KKcalc Integration
----------------
These tutorials show how to determine optical constants from experimental data using the Kramers-Kronig calculator (KKcalc) and integrate them into NRSS simulations.

1. `PS-PMMA Analysis <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/kkcalc_for_NRSS/kkcalc_ps_pmma_xr.ipynb>`_: A step-by-step guide to determining scalar complex refractive indices from NEXAFS data of PS and PMMA. Learn the complete workflow from raw data processing to final optical constant determination, including data validation and error analysis.

2. `Y6-PM6 Orientation <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/kkcalc_for_NRSS/kkcalc_orientation_Y6_PM6.ipynb>`_: Advanced tutorial on calculating tensor (uniaxial) optical constants for oriented organic semiconductor materials. Understand how to handle orientation effects in NEXAFS spectra and determine direction-dependent optical properties.


Core-Shell Radial Disk in the NRSS
^^^^^^^^^^^^^^^^^^^^^^^^^
This Jupyter notebook is a basic introduction to the NRSS. It has two different versions. 
The pybind version is recommended, as it demonstrates the preferred NRSS pybind workflow.

Both tutorials describe a radial disk scattering object, a simple 2D structure with a radial
orientation of the extraordinary component of a tensor uniaxial index of refraction.

* `Commandline / slurm queue version. <https://github.com/usnistgov/NRSS/blob/main/tutorials/coreshell_disk/CoreShell.ipynb>`_ 
This tutorial describes how to create the radial disk morphology and serialize the model to hard drive,
submit a CyRSoXS job via slurm, and examine the simulation result.

* `Pybind version. <https://github.com/usnistgov/NRSS/blob/main/tutorials/pybind/MorphologyClass.ipynb>`_ 
This tutorial describes how to create the radial disk morphology, submit the simulation job within Python, and examine the simulation result.
This tutorial relies on index of refraction information stored in the commandline / slurm queue version subdirectory,
so it is recommended to copy both at the same time into the same parent directory.

Polymer Grafted Nanoparticles (PGNs)
^^^^^^^^^^^^^^^^^^^^^^^^^
* `Polymer Grafted Nanoparticles <https://github.com/usnistgov/NRSS/blob/main/src/NRSS_tutorials/polymer_grafted_nanoparticles/parametric_pgn_model.ipynb>`_
This tutorial demonstrates how to simulate resonant soft X-ray scattering from polymer-grafted nanoparticles using a parametric model. 
The model is based on published work examining polystyrene-grafted gold nanoparticles, and allows exploration of orientation decay 
away from particle surfaces. The tutorial includes both morphology generation and NRSS simulation, with a focus on the carbon K-edge 
energies relevant to polystyrene orientation.
