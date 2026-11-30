# Simulation checks of the exponent and of the scaling at criticality

This folder holds the data and code behind two figures of the Supplemental Material of "Scaling theory of decoherence in Dicke superradiance": the lower two rows of the exponent-comparison figure and the figure on scaling at criticality. Run the commands below from this folder.

## Contents

- `exponent_cuts/` holds the peak-intensity exponents on four cuts through the phase diagram.
  - `cached_tau_leaping/` holds the adaptive tau-leaping cuts over N of about 3.4e4 to 5.5e8. `matched_size_peaks.csv` contains the simulated peaks. `correct_cached_meanfield.py` integrates the finite-size mean-field equations at the same sizes and writes the two `corrected_cached_*.csv` tables.
  - `exact_gillespie/` holds exact Gillespie simulations at 198 parameter points for N = 4096, 16384, 65536 and 262144, with 2000 trajectories per point.
    - `config.toml` lists the parameter points and run settings.
    - `points/` has one JLD2 file per parameter point and size (792 files, 68 MB). Each file stores the parameters, the time grid, the trajectory seeds, the trajectory-averaged intensity with its standard error, the peaks of 1000 bootstrap resamples, the finite-size mean-field intensity and the run metadata. Individual trajectories are not stored (13 GB); they follow from the seeds.
    - `peaks.csv` and `exponents.csv` are computed from the point files. `exponents.csv` gives the exponents between pairs of sizes with 95% bootstrap intervals and the finite-size mean-field values.
    - `source/` contains the Julia code and its pinned dependencies.
  - `plot_exponent_cuts.py` plots both rows from these tables.
- `critical_scaling/` holds the simulations on the phase boundaries. `production/` and `critical_refinement/` each contain the Julia source, manifest, configuration, peaks and exponent tables of one run. `plot.py` draws the figure.

## Reproducing the figures

Python needs NumPy, SciPy and Matplotlib. `critical_scaling/plot.py` also needs LaTeX.

    python exponent_cuts/plot_exponent_cuts.py
    python critical_scaling/plot.py

Each script writes a PDF and a PNG next to itself and launches no simulations. The published exponent-comparison figure combines these panels with the phase-diagram panels from `code/AppFigs.ipynb`, so its layout differs from the output of `plot_exponent_cuts.py`. The plotted data are the same.

## Recomputing the tables from the point files

    julia --project=exponent_cuts/exact_gillespie/source exponent_cuts/exact_gillespie/source/summarize_points.jl

This rewrites `peaks.csv` and `exponents.csv` in `exponent_cuts/exact_gillespie/` and takes a few seconds.

## Regenerating the data

    python exponent_cuts/cached_tau_leaping/correct_cached_meanfield.py
    julia --project=exponent_cuts/exact_gillespie/source --threads=auto exponent_cuts/exact_gillespie/source/generate_validation_cuts.jl --config exponent_cuts/exact_gillespie/config.toml --output results
    julia --project=critical_scaling/production critical_scaling/production/generate_boundary_scaling.jl --config critical_scaling/production/config.toml --output results

Run `julia --project=<directory> -e 'using Pkg; Pkg.instantiate()'` once for each Julia project. The exact Gillespie run used Julia 1.13 and took about twelve minutes on six threads. Trajectory seeds are fixed in the configuration files.
