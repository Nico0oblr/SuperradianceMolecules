#!/usr/bin/env julia
# Recompute peaks.csv, exponents.csv and method_comparisons.csv of one run
# from its saved point files. No simulation is run.
#
# Usage: julia --project=src src/summarize_points.jl RUN_DIRECTORY
#
# RUN_DIRECTORY holds config.toml and points/*.jld2. The tables are written
# into RUN_DIRECTORY.
include(joinpath(@__DIR__, "generate_validation_cuts.jl"))

index_in(list, x) = something(findfirst(==(x), list), 0)

function summarize_points(directory)
    config = TOML.parsefile(joinpath(directory, "config.toml"))
    case_names = [case["name"] for case in config["cases"]]
    sizes = config["scan"]["sizes"]
    methods = config["run"]["methods"]
    epsilons = Float64.(config["run"]["tau_epsilons"])
    jobs = NamedTuple[]
    for file in readdir(joinpath(directory, "points"); join=true)
        endswith(file, ".jld2") || continue
        jldopen(file, "r") do f
            p = f["params"]
            case = config["cases"][index_in(case_names, p["case"])]
            push!(jobs, (; case, n=p["N"], method=p["method"], epsilon=Float64(p["epsilon"]),
                         key=f["metadata"]["job_key"]))
        end
    end
    # Same order as the generator: case, size, method, tau-leaping tolerance.
    sort!(jobs; by=job -> (index_in(case_names, job.case["name"]), index_in(sizes, job.n),
                           index_in(methods, job.method), index_in(epsilons, job.epsilon)))
    summarize(jobs, directory)
    println("Summarized $(length(jobs)) points in ", directory)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: summarize_points.jl RUN_DIRECTORY")
    summarize_points(abspath(ARGS[1]))
end
