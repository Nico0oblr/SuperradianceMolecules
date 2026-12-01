#!/usr/bin/env julia
const HELP_TEXT = """
Generate Monte Carlo data on the two phase boundaries, plus the zero-loss endpoint.

Usage:
  julia --project=. --threads=4 generate_boundary_scaling.jl --config configs/pilot.toml
  julia --project=. generate_boundary_scaling.jl --config configs/production.toml --dry-run

The peak is always taken AFTER averaging the intensity traces. Each point saves
the sampled trajectories, bootstrap peaks, finite-size mean field, and settings.
Completed point files are resumed; individual files are written atomically.
"""
using Random, Statistics, LinearAlgebra, SHA, TOML, Dates, Printf
using Distributions
using JLD2
using OrdinaryDiffEq
include(joinpath(@__DIR__, "BoundaryMC.jl"))
using .BoundaryMC

BLAS.set_num_threads(1) # Avoid nested parallelism in per-job bootstrap products.

function parse_arguments(args)
    config = joinpath(@__DIR__, "configs", "pilot.toml")
    output, dry_run = nothing, false
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--config", "--output")
            i < length(args) || error("$a requires a path")
            a == "--config" ? (config=abspath(args[i+1])) : (output=abspath(args[i+1]))
            i += 2
        elseif a == "--dry-run"
            dry_run = true
            i += 1
        elseif a in ("-h", "--help")
            println(HELP_TEXT)
            exit()
        else
            error("Unknown argument: $a")
        end
    end
    output === nothing && (output=joinpath(@__DIR__, "results", splitext(basename(config))[1]))
    return (; config, output, dry_run)
end

function stream_seed(base, key)
    digest = sha256(string(base, '|', key))
    value = zero(UInt64)
    for byte in digest[1:8]
        value = (value << 8) | UInt64(byte)
    end
    return value
end

function finite_size_meanfield(n, p, times)
    l = log(Float64(n))
    function rhs!(dy,y,_,tau)
        logq,m = y
        q = exp(logq)
        dy[1] = 2m-p.g_xi-p.g_gamma-2/n +
                p.g_xi*(m+.5)*exp(-l-logq)
        dy[2] = -q-p.g_gamma*(m+.5)
        return nothing
    end
    problem = ODEProblem(rhs!, [-l,.5], (0.,last(times)))
    solution = solve(problem, Tsit5(); saveat=times, reltol=1e-10, abstol=1e-12,
                     save_everystep=false)
    length(solution.u)==length(times) || error("Incomplete mean-field integration")
    return [Float64(n)^2*exp(y[1]) for y in solution.u]
end

function bootstrap_peaks(traces, times, replicates, seed)
    nt, nr = size(traces)
    rng = seeded_rng(seed)
    block_size=min(64,replicates)
    weights, averages = zeros(nr,block_size), zeros(nt,block_size)
    peaks, peak_times = zeros(replicates), zeros(replicates)
    # Batch matrix products reuse the trajectory matrix in cache. The random
    # resampling order is unchanged; summation can differ at roundoff level.
    for first in 1:block_size:replicates
        count=min(block_size,replicates-first+1)
        fill!(weights,0.)
        for j in 1:count, _ in 1:nr
            weights[rand(rng,1:nr),j] += 1
        end
        mul!(view(averages,:,1:count), traces, view(weights,:,1:count), 1/nr, 0.)
        for j in 1:count
            trace=view(averages,:,j)
            idx=argmax(trace)
            peaks[first+j-1],peak_times[first+j-1]=trace[idx],times[idx]
        end
    end
    return peaks,peak_times
end

function validate_config(config)
    run,scan,cases = config["run"],config["scan"],config["cases"]
    run["trajectories"] >= 2 || error("At least two trajectories are required")
    run["bootstrap_replicates"] >= 20 || error("Use at least 20 bootstrap replicates")
    run["sampling_points"] >= 33 && isodd(run["sampling_points"]) ||
        error("Use an odd number of at least 33 sampling points")
    run["window_factor"] >= 2 || error("window_factor must be at least 2")
    run["seed"] >= 0 || error("Seed must be nonnegative")
    all(m->m in ("ssa","tau"), run["methods"]) || error("Unknown simulation method")
    isempty(run["methods"]) && error("At least one method is required")
    length(unique(run["methods"])) == length(run["methods"]) || error("Duplicate methods")
    all(e->0<e<1,run["tau_epsilons"]) || error("tau_epsilons must lie in (0,1)")
    "tau" in run["methods"] && isempty(run["tau_epsilons"]) && error("No tau tolerances")
    run["min_expected_events"] > 0 || error("min_expected_events must be positive")
    run["max_rejections"] >= 1 && run["max_steps"] >= 1 || error("Invalid iteration limits")
    sizes=scan["sizes"]
    issorted(sizes) && length(unique(sizes))==length(sizes) && length(sizes)>=2 ||
        error("Sizes must be sorted, distinct, and contain at least two values")
    all(n->n isa Integer && 2<=n<=2^50,sizes) || error("Invalid system size")
    names = [c["name"] for c in cases]
    length(unique(names))==length(names) || error("Case names must be unique")
    for c in cases
        occursin(r"^[A-Za-z0-9_-]+$",c["name"]) || error("Invalid case name")
        case_parameters(c,first(sizes))
    end
    return nothing
end

function make_jobs(config, source_fingerprint)
    run=config["run"]
    jobs=NamedTuple[]
    for case in config["cases"], n in config["scan"]["sizes"], method in run["methods"]
        method=="ssa" && n>run["ssa_max_n"] && continue
        for epsilon in (method=="ssa" ? [0.] : run["tau_epsilons"])
            scientific = (case["name"],case_parameters(case,n),n,method,epsilon,
                run["seed"],run["trajectories"],run["bootstrap_replicates"],
                run["sampling_points"],run["window_factor"],run["min_expected_events"],
                run["max_rejections"],run["max_steps"],string(VERSION),source_fingerprint)
            key=bytes2hex(sha256(repr(scientific)))
            push!(jobs,(;case,n,method,epsilon=Float64(epsilon),key))
        end
    end
    isempty(jobs) && error("Configuration produced no jobs")
    return jobs
end

point_file(output,job)=joinpath(output,"points",job.case["name"]*"_N$(job.n)_"*job.method*"_"*job.key[1:16]*".jld2")

function generate_point(job, run, source_info, output)
    target=point_file(output,job)
    if isfile(target)
        jldopen(target,"r") do f
            f["metadata"]["job_key"]==job.key || error("Resume key mismatch in $target")
            size(f["intensity_traces"])==(run["sampling_points"],run["trajectories"]) ||
                error("Incomplete saved point: $target")
        end
        return "resumed"
    end
    start=time()
    p=case_parameters(job.case,job.n)
    times=collect(range(0., run["window_factor"]*time_scale(job.case,job.n,p),
                        length=run["sampling_points"]))
    traces=Matrix{Float64}(undef,length(times),run["trajectories"])
    seeds=Vector{UInt64}(undef,run["trajectories"])
    counters=Dict(k=>0 for k in ("ssa_events","leaps","rejected","leaped_events"))
    for i in axes(traces,2)
        seeds[i]=stream_seed(run["seed"],job.key*"|trajectory|$i")
        trace,stats=trajectory(job.n,p.g_xi,p.g_gamma,times;
            rng=seeded_rng(seeds[i]),method=job.method,
            epsilon=job.method=="ssa" ? .03 : job.epsilon,
            min_expected_events=Float64(run["min_expected_events"]),
            max_rejections=run["max_rejections"],max_steps=run["max_steps"])
        traces[:,i]=trace
        for k in keys(counters)
            counters[k]+=getproperty(stats,Symbol(k))
        end
    end
    average=vec(mean(traces;dims=2))
    sem=vec(std(traces;dims=2))/sqrt(size(traces,2))
    k=argmax(average)
    bootstrap,bootstrap_times=bootstrap_peaks(traces,times,run["bootstrap_replicates"],
        stream_seed(run["seed"],job.key*"|bootstrap"))
    mf=finite_size_meanfield(job.n,p,times)
    kmf=argmax(mf)
    ci=quantile(bootstrap,[.025,.975])
    reference=analytical_reference(job.case,job.n,p)
    coarse_peak=maximum(average[1:2:end])
    quality=Dict{String,Any}("peak_in_last_fifth"=>k>.8*length(times),
                 "mf_peak_in_last_fifth"=>kmf>.8*length(times),
                 "coarsening_relative_peak_change"=>average[k]/coarse_peak-1,
                 "end_intensity_over_peak"=>average[end]/average[k],
                 "peak_time_over_window"=>times[k]/last(times),
                 "tau_used_any_leaps"=>counters["leaps"]>0)
    params=Dict("case"=>job.case["name"],"boundary"=>job.case["boundary"],
                "N"=>job.n,"g_xi"=>p.g_xi,"gbar_gamma"=>p.gbar_gamma,
                "g_gamma"=>p.g_gamma,"method"=>job.method,"epsilon"=>job.epsilon)
    summary=Dict("peak"=>average[k],"peak_ci_low"=>ci[1],"peak_ci_high"=>ci[2],
                 "tau_peak"=>times[k],"mf_peak"=>mf[kmf],"mf_tau_peak"=>times[kmf],
                 "rescaled_peak"=>average[k]/reference["leading_scale"],
                 "rescaled_mf_peak"=>mf[kmf]/reference["leading_scale"])
    metadata=Dict("format_version"=>1,"job_key"=>job.key,"run_settings"=>run,
        "source"=>source_info,"created_utc"=>string(now(UTC)),
        "julia_version"=>string(VERSION),"threads"=>Threads.nthreads(),
        "elapsed_seconds"=>time()-start,
        "observable"=>"C=(S+M)(S-M+1)=I/Gamma; time tau=N*Gamma*t",
        "mean_field"=>"Finite-size closure including -2q/N and g_xi*(m+1/2)/N source")
    temporary=target*".tmp.$(getpid()).$(Threads.threadid())"
    jldsave(temporary;compress=true,metadata,params,tau=times,intensity_traces=traces,
        trajectory_seeds=seeds,mean_intensity=average,sem_intensity=sem,
        bootstrap_peaks=bootstrap,bootstrap_peak_times=bootstrap_times,
        meanfield_intensity=mf,summary,reference,quality,counters)
    mv(temporary,target;force=false)
    return "generated"
end

function write_csv(path, rows)
    isempty(rows) && return
    fields=collect(keys(first(rows)))
    temporary=path*".tmp"
    open(temporary,"w") do io
        println(io,join(fields,','))
        for row in rows
            # All values are controlled identifiers, numbers, or booleans.
            println(io,join((row[k] for k in fields),','))
        end
    end
    mv(temporary,path;force=true)
end

function summarize(jobs,output)
    rows=NamedTuple[]
    groups=Dict{Tuple,Vector{Any}}()
    method_groups=Dict{Tuple,Vector{Any}}()
    for job in jobs
        file=point_file(output,job)
        isfile(file) || continue
        d=load(file)
        p,s,q,c,r=d["params"],d["summary"],d["quality"],d["counters"],d["reference"]
        push!(rows,(case=p["case"],boundary=p["boundary"],N=p["N"],
            method=p["method"],epsilon=p["epsilon"],g_xi=p["g_xi"],gbar_gamma=p["gbar_gamma"],
            g_gamma=p["g_gamma"],peak=s["peak"],peak_ci_low=s["peak_ci_low"],peak_ci_high=s["peak_ci_high"],
            tau_peak=s["tau_peak"],mf_peak=s["mf_peak"],mf_tau_peak=s["mf_tau_peak"],
            rescaled_peak=s["rescaled_peak"],rescaled_mf_peak=s["rescaled_mf_peak"],
            lambert_mf_peak=r["lambert_mf_peak"],leading_mf_coefficient=r["leading_mf_coefficient"],
            peak_in_last_fifth=q["peak_in_last_fifth"],
            mf_peak_in_last_fifth=q["mf_peak_in_last_fifth"],
            coarsening_relative_peak_change=q["coarsening_relative_peak_change"],
            ssa_events=c["ssa_events"],leaps=c["leaps"],rejections=c["rejected"],
            elapsed_seconds=d["metadata"]["elapsed_seconds"],file=relpath(file,output)))
        key=(p["case"],p["method"],p["epsilon"])
        push!(get!(groups,key,Any[]),(n=p["N"],peak=s["peak"],mf=s["mf_peak"],
              bootstrap=d["bootstrap_peaks"],scale=r["leading_scale"],lambert=r["lambert_mf_peak"]))
        push!(get!(method_groups,(p["case"],p["N"]),Any[]),
              (method=p["method"],epsilon=p["epsilon"],peak=s["peak"],bootstrap=d["bootstrap_peaks"]))
    end
    write_csv(joinpath(output,"peaks.csv"),rows)
    exponents=NamedTuple[]
    for key in sort(collect(keys(groups)))
        points=sort(groups[key];by=x->x.n)
        length(points)<2 && continue
        pairs=[(i,i+1,"adjacent") for i in 1:length(points)-1]
        length(points)>2 && push!(pairs,(1,length(points),"full_window"))
        for (i,j,window) in pairs
            a,b=points[i],points[j]
            dn=log(Float64(b.n)/a.n)
            beta=log(b.peak/a.peak)/dn
            bootstrap=log.(b.bootstrap./a.bootstrap)./dn
            ci=quantile(bootstrap,[.025,.975])
            push!(exponents,(case=key[1],method=key[2],epsilon=key[3],window=window,
                N_low=a.n,N_high=b.n,beta=beta,beta_ci_low=ci[1],beta_ci_high=ci[2],
                beta_meanfield=log(b.mf/a.mf)/dn,
                beta_leading_log_law=log(b.scale/a.scale)/dn,
                beta_lambert_meanfield=log(b.lambert/a.lambert)/dn))
        end
    end
    write_csv(joinpath(output,"exponents.csv"),exponents)
    comparisons=NamedTuple[]
    for key in sort(collect(keys(method_groups)))
        points=method_groups[key]
        length(points)<2 && continue
        exact=findfirst(p->p.method=="ssa",points)
        idx=exact===nothing ? argmin([p.epsilon for p in points]) : exact
        reference=points[idx]
        for (j,point) in enumerate(points)
            j==idx && continue
            changes=point.bootstrap./reference.bootstrap .- 1
            ci=quantile(changes,[.025,.975])
            push!(comparisons,(case=key[1],N=key[2],method=point.method,epsilon=point.epsilon,
                reference_method=reference.method,reference_epsilon=reference.epsilon,
                relative_peak_difference=point.peak/reference.peak-1,
                difference_ci_low=ci[1],difference_ci_high=ci[2],
                interval_contains_zero=ci[1]<=0<=ci[2]))
        end
    end
    write_csv(joinpath(output,"method_comparisons.csv"),comparisons)
end

"""Run with --config CONFIG.toml [--output DIRECTORY] [--dry-run]."""
function generate_boundary_scaling(args=ARGS)
    options=parse_arguments(args)
    text=read(options.config,String)
    config=TOML.parse(text)
    validate_config(config)
    source=Dict("generator_sha256"=>bytes2hex(sha256(read(@__FILE__))),
                "kernel_sha256"=>bytes2hex(sha256(read(joinpath(@__DIR__,"BoundaryMC.jl")))),
                "config_sha256"=>bytes2hex(sha256(text)),
                "project_sha256"=>bytes2hex(sha256(read(joinpath(@__DIR__,"Project.toml")))))
    manifest=joinpath(@__DIR__,"Manifest.toml")
    isfile(manifest) && (source["manifest_sha256"]=bytes2hex(sha256(read(manifest))))
    fingerprint=join((source[k] for k in sort(collect(keys(source))) if k!="config_sha256"),'|')
    jobs=make_jobs(config,fingerprint)
    println("$(length(jobs)) jobs; $(config["run"]["trajectories"]) trajectories each; $(Threads.nthreads()) Julia threads")
    if options.dry_run
        for job in jobs
            p=case_parameters(job.case,job.n)
            println(job.case["name"]," N=",job.n," ",job.method," epsilon=",job.epsilon,
                    " g_xi=",p.g_xi," gbar_gamma=",p.gbar_gamma)
        end
        return nothing
    end
    mkpath(joinpath(options.output,"points"))
    saved_config=joinpath(options.output,"config.toml")
    isfile(saved_config) && read(saved_config,String)!=text &&
        error("Output directory already contains a different config; choose a new --output directory")
    write(saved_config,text)
    open(joinpath(options.output,"run_info.toml"),"w") do io
        TOML.print(io,Dict("source"=>source,"julia_version"=>string(VERSION),
            "threads"=>Threads.nthreads(),"started_utc"=>string(now(UTC)),
            "jobs"=>length(jobs),"config_file"=>basename(options.config)))
    end
    progress_lock=ReentrantLock()
    failures=String[]
    done=Ref(0)
    Threads.@threads :greedy for job in jobs
        try
            status=generate_point(job,config["run"],source,options.output)
            lock(progress_lock) do
                done[]+=1
                @printf("[%d/%d] %s %s N=%d %s epsilon=%.4g\n",done[],length(jobs),
                    status,job.case["name"],job.n,job.method,job.epsilon)
                flush(stdout)
            end
        catch err
            lock(progress_lock) do
                message=job.case["name"]*" N=$(job.n) $(job.method): "*sprint(showerror,err)
                push!(failures,message)
                println(stderr,message)
            end
        end
    end
    summarize(jobs,options.output)
    isempty(failures) || error("$(length(failures)) jobs failed; completed points were retained")
    println("Saved point files and CSV summaries in ",options.output)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_boundary_scaling()
end
