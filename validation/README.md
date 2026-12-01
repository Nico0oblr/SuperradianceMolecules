# Simulation checks of the exponent and of the scaling at criticality

This folder holds the data and code behind two figures of the Supplemental Material of "Scaling theory of decoherence in Dicke superradiance": the lower two rows of the exponent-comparison figure and the figure on scaling at criticality. Run the commands below from this folder.

## Contents

- `src/` holds the Julia code and its pinned environment.
  - `BoundaryMC.jl` contains the transition rates and the trajectory sampler (exact Gillespie and adaptive tau-leaping).
  - `generate_boundary_scaling.jl` runs a configuration on the phase boundaries and `generate_validation_cuts.jl` runs one on cuts across them.
  - `summarize_points.jl` and `analyze_boundary_scan.jl` compute the tables from saved point files.
- `exponent_cuts/` holds the peak-intensity exponents on four cuts through the phase diagram.
  - `tau_leaping/` holds the adaptive tau-leaping cuts over N of about 3.4e4 to 5.5e8. `peaks.csv` contains the simulated peaks, exported from `plot_data/beta_mc_scan_data.jld2`, and the peaks of the leading-order mean-field equations at the same sizes. `finite_size_meanfield.py` integrates the finite-size mean-field equations at these sizes and writes `meanfield_peaks.csv` and `exponents.csv`.
  - `exact_gillespie/` holds exact Gillespie simulations at 198 parameter points for N = 4096, 16384, 65536 and 262144, with 2000 trajectories per point.
  - `plot_exponent_cuts.py` plots both rows.
- `critical_scaling/` holds the simulations on the phase boundaries, with 2000 trajectories per point.
  - `critical_line_scan/` covers the fully collective critical line at three dephasing strengths, with exact Gillespie up to N = 262144 and tau-leaping up to N = 16777216.
  - `boundary_scan/` covers all three boundaries, with exact Gillespie up to N = 4096 and tau-leaping from N = 256 to 16777216.
  - `plot.py` draws the figure.

Each simulation run folder contains:

- `config.toml`, the parameter points and run settings, and `run_info.toml`, the Julia version and the hashes of the source files used.
- `points/`, one JLD2 file per parameter point, size and method. Each file stores the parameters, the time grid, the trajectory seeds, the trajectory-averaged intensity with its standard error, the peaks of 1000 bootstrap resamples, the finite-size mean-field intensity and the run metadata. Individual trajectories are not stored; they follow from the seeds.
- `peaks.csv`, `exponents.csv` and, where two methods were run, `method_comparisons.csv`, computed from the point files. Exponents are given between pairs of sizes with 95% bootstrap intervals and the finite-size mean-field values.
- In `critical_scaling/` only, `analysis/window_exponents.csv`, which adds the exponents of the leading scaling laws for each size window.

## Reproducing the figures

Python needs NumPy, SciPy and Matplotlib. `critical_scaling/plot.py` also needs LaTeX.

    python exponent_cuts/plot_exponent_cuts.py
    python critical_scaling/plot.py

Each script writes a PDF and a PNG next to itself and launches no simulations. The published exponent-comparison figure combines these panels with the phase-diagram panels from `code/AppFigs.ipynb`, so its layout differs from the output of `plot_exponent_cuts.py`. The plotted data are the same.

## Recomputing the tables from the point files

Run `julia --project=src -e 'using Pkg; Pkg.instantiate()'` once. Then

    julia --project=src src/summarize_points.jl exponent_cuts/exact_gillespie
    julia --project=src src/analyze_boundary_scan.jl critical_scaling/critical_line_scan
    julia --project=src src/analyze_boundary_scan.jl critical_scaling/boundary_scan
    python exponent_cuts/tau_leaping/finite_size_meanfield.py

Each command rewrites the tables of one run in place and takes a few seconds. `summarize_points.jl` also accepts the two `critical_scaling` run folders.

## Rerunning the simulations

    julia --project=src --threads=auto src/generate_validation_cuts.jl --config exponent_cuts/exact_gillespie/config.toml --output results/exact_gillespie
    julia --project=src --threads=auto src/generate_boundary_scaling.jl --config critical_scaling/critical_line_scan/config.toml --output results/critical_line_scan
    julia --project=src --threads=auto src/generate_boundary_scaling.jl --config critical_scaling/boundary_scan/config.toml --output results/boundary_scan

Always pass `--config` and `--output`; the default paths in the source files refer to a layout that is not part of this archive. The runs used Julia 1.13. The exact Gillespie cuts took about twelve minutes on six threads. Trajectory seeds are fixed in the configuration files. A rerun stores the individual trajectories as well, about 13 GB for the exact Gillespie cuts.
