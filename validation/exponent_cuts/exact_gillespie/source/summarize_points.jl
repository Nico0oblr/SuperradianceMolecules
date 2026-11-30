#!/usr/bin/env julia
# Recompute peaks.csv and exponents.csv from the saved point files.
#
# Usage: julia --project=source source/summarize_points.jl [DIRECTORY]
#
# DIRECTORY holds config.toml and points/*.jld2 and defaults to the parent of
# this file. The tables are written into DIRECTORY. No simulation is run.
include(joinpath(@__DIR__, "generate_validation_cuts.jl"))

function summarize_points(directory)
    config = TOML.parsefile(joinpath(directory, "config.toml"))
    case_index = Dict(case["name"] => i for (i, case) in enumerate(config["cases"]))
    jobs = NamedTuple[]
    for file in readdir(joinpath(directory, "points"); join=true)
        endswith(file, ".jld2") || continue
        jldopen(file, "r") do f
            p = f["params"]
            case = config["cases"][case_index[p["case"]]]
            push!(jobs, (; case, n=p["N"], method=p["method"], epsilon=Float64(p["epsilon"]),
                         key=f["metadata"]["job_key"]))
        end
    end
    # Same order as the generator: cases as listed in the configuration, then size.
    sort!(jobs; by=job -> (case_index[job.case["name"]], job.n, job.method, job.epsilon))
    summarize(jobs, directory)
    println("Summarized $(length(jobs)) points in ", directory)
end

if abspath(PROGRAM_FILE) == @__FILE__
    summarize_points(abspath(isempty(ARGS) ? joinpath(@__DIR__, "..") : ARGS[1]))
end
