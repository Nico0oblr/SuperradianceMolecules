#!/usr/bin/env julia
# Generate off-boundary cuts using the verified boundary-study simulation engine.
# Run with --project=../boundary_scaling and --config configs/cross_boundary.toml.
const VALIDATION_ENGINE_DIR = isfile(joinpath(@__DIR__,"BoundaryMC.jl")) ? (@__DIR__) :
    joinpath(@__DIR__,"..","boundary_scaling")
include(joinpath(VALIDATION_ENGINE_DIR,"generate_boundary_scaling.jl"))

function BoundaryMC.case_parameters(case::AbstractDict, n::Integer)
    case["boundary"]=="cut" || return invoke(BoundaryMC.case_parameters,Tuple{Any,Any},case,n)
    d,b=Float64(case["g_xi"]),Float64(case["gbar_gamma"])
    d>=0 && b>0 || error("Cut cases require g_xi >= 0 and gbar_gamma > 0")
    return (;g_xi=d,gbar_gamma=b,g_gamma=b/log(Float64(n)))
end

function BoundaryMC.time_scale(case::AbstractDict,n::Integer,p)
    case["boundary"]=="cut" || return invoke(BoundaryMC.time_scale,Tuple{Any,Any,Any},case,n,p)
    # With window_factor=4 this reproduces the legacy 8 ln N observation window.
    return 2log(Float64(n))
end

function BoundaryMC.analytical_reference(case::AbstractDict,n::Integer,p)
    case["boundary"]=="cut" || return invoke(BoundaryMC.analytical_reference,Tuple{Any,Any,Any},case,n,p)
    beta=p.g_xi>=1 ? 1. : clamp(1+critical_loss(p.g_xi)/p.gbar_gamma,1.,2.)
    return Dict("leading_scale"=>Float64(n)^beta,"leading_mf_coefficient"=>NaN,
                "lambert_mf_peak"=>NaN,"local_leading_beta"=>beta)
end

function run_validation_cuts(args=ARGS)
    default=isfile(joinpath(@__DIR__,"config.toml")) ? joinpath(@__DIR__,"config.toml") :
        joinpath(@__DIR__,"configs","cross_boundary.toml")
    options=parse_arguments(vcat(["--config",default,"--output",joinpath(@__DIR__,"results","cross_boundary")],args))
    config_text=read(options.config,String)
    config=TOML.parse(config_text)
    validate_config(config)
    engine=VALIDATION_ENGINE_DIR
    inputs=Dict("cut_generator"=>@__FILE__,
        "generator"=>joinpath(engine,"generate_boundary_scaling.jl"),
        "kernel"=>joinpath(engine,"BoundaryMC.jl"),
        "project"=>joinpath(engine,"Project.toml"),
        "manifest"=>joinpath(engine,"Manifest.toml"))
    source=Dict(k*"_sha256"=>bytes2hex(sha256(read(path))) for (k,path) in inputs)
    source["config_sha256"]=bytes2hex(sha256(config_text))
    fingerprint=join((source[k] for k in sort(collect(keys(source)))),'|')
    jobs=make_jobs(config,fingerprint)
    println("$(length(jobs)) jobs; $(config["run"]["trajectories"]) trajectories each; $(Threads.nthreads()) threads")
    options.dry_run && return nothing
    mkpath(joinpath(options.output,"points"))
    cfg=joinpath(options.output,"config.toml")
    isfile(cfg) && read(cfg,String)!=config_text && error("Output config mismatch")
    write(cfg,config_text)
    snapshot=joinpath(options.output,"source_snapshot")
    mkpath(snapshot)
    for path in values(inputs)
        destination=joinpath(snapshot,basename(path))
        isfile(destination) && read(destination)!=read(path) && error("Source snapshot mismatch")
        cp(path,destination;force=true)
    end
    cp(options.config,joinpath(snapshot,"config.toml");force=true)
    open(joinpath(options.output,"run_info.toml"),"w") do io
        TOML.print(io,Dict("source"=>source,"julia_version"=>string(VERSION),
            "threads"=>Threads.nthreads(),"started_utc"=>string(now(UTC)),
            "jobs"=>length(jobs),"config_file"=>basename(options.config)))
    end
    mutex=ReentrantLock()
    failures=String[]
    done=Ref(0)
    started=time()
    Threads.@threads :greedy for job in jobs
        try
            status=generate_point(job,config["run"],source,options.output)
            lock(mutex) do
                done[]+=1
                @printf("[%d/%d] %s %s N=%d %s epsilon=%.4g elapsed=%.1fs\n",done[],length(jobs),status,
                    job.case["name"],job.n,job.method,job.epsilon,time()-started)
                flush(stdout)
            end
        catch err
            lock(mutex) do
                message="$(job.case["name"]) N=$(job.n) $(job.method): "*sprint(showerror,err)
                push!(failures,message)
                println(stderr,message)
            end
        end
    end
    summarize(jobs,options.output)
    open(joinpath(options.output,"run_status.toml"),"w") do io
        TOML.print(io,Dict("status"=>isempty(failures) ? "complete" : "failed",
            "completed"=>done[],"jobs"=>length(jobs),"failures"=>failures,
            "elapsed_seconds"=>time()-started,"finished_utc"=>string(now(UTC))))
    end
    isempty(failures) || error("Some jobs failed; successful points retained")
    println("Saved point data, bootstrap exponents and method comparisons to ",options.output)
end

if abspath(PROGRAM_FILE)==@__FILE__
    run_validation_cuts()
end
