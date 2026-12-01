#!/usr/bin/env julia
#= Export finite-window power and logarithmic exponents from saved point files.

Usage: julia --project=. analyze_boundary_scan.jl results/production
Reads only small saved arrays, not the individual trajectory matrices. No new
trajectories are generated. Results are written under the scan's analysis/.
=#
using JLD2, Statistics, TOML, SHA

function csv_table(path,rows)
    isempty(rows) && return
    fields=collect(keys(first(rows)))
    temporary=path*".tmp"
    open(temporary,"w") do io
        println(io,join(fields,','))
        for r in rows
            println(io,join((r[k] for k in fields),','))
        end
    end
    mv(temporary,path;force=true)
end

function log_scaling(boundary,n)
    l=log(Float64(n))
    if boundary=="critical"
        # log C - 2 log N - log(log(log N)) -> const - log(log N).
        return (power=2.,correction=log(log(l)),target=-1.)
    elseif boundary=="upper"
        return (power=1.,correction=0.,target=.5)
    end
    return (power=4/3,correction=0.,target=0.)
end

function analyze_boundary_scan(directory)
    info=TOML.parsefile(joinpath(directory,"run_info.toml"))
    out=joinpath(directory,"analysis")
    mkpath(out)
    groups=Dict{Tuple,Vector{Any}}()
    count=0
    for file in sort(readdir(joinpath(directory,"points");join=true))
        endswith(file,".jld2") || continue
        point=jldopen(file,"r") do f
            meta=f["metadata"]
            all(get(meta["source"],k,nothing)==v for (k,v) in info["source"]) || return nothing
            p,s,r,q=f["params"],f["summary"],f["reference"],f["quality"]
            average=f["mean_intensity"]
            maximum(average)==s["peak"] || error("Stored ensemble peak mismatch: $file")
            all(isfinite,average) && minimum(average)>=0 || error("Invalid intensity in $file")
            return (;params=p,summary=s,reference=r,quality=q,bootstrap=f["bootstrap_peaks"])
        end
        point===nothing && continue
        key=(point.params["case"],point.params["method"],point.params["epsilon"])
        push!(get!(groups,key,Any[]),point)
        count+=1
    end
    rows=NamedTuple[]
    for key in sort(collect(keys(groups)))
        points=sort(groups[key];by=p->p.params["N"])
        length(points)<2 && continue
        windows=[(i,i+span,"span$(span)") for span in 1:min(3,length(points)-1)
                 for i in 1:length(points)-span]
        length(points)>4 && push!(windows,(1,length(points),"full_window"))
        for (i,j,window) in windows
            a,b=points[i],points[j]
            n1,n2=a.params["N"],b.params["N"]
            dn=log(Float64(n2)/n1)
            dx=log(log(Float64(n2))/log(Float64(n1)))
            theory1,theory2=log_scaling(a.params["boundary"],n1),log_scaling(b.params["boundary"],n2)
            known=theory1.power*dn+theory2.correction-theory1.correction
            delta=log(b.summary["peak"]/a.summary["peak"])
            db=log.(b.bootstrap./a.bootstrap)
            beta=delta/dn
            beta_ci=quantile(db./dn,[.025,.975])
            eta=(delta-known)/dx
            eta_ci=quantile((db.-known)./dx,[.025,.975])
            mfdelta=log(b.summary["mf_peak"]/a.summary["mf_peak"])
            wdelta=log(b.reference["lambert_mf_peak"]/a.reference["lambert_mf_peak"])
            flags=any(p->p.quality["peak_in_last_fifth"] || p.quality["mf_peak_in_last_fifth"],(a,b))
            push!(rows,(case=key[1],boundary=a.params["boundary"],g_xi=a.params["g_xi"],
                gbar_gamma=a.params["gbar_gamma"],method=key[2],epsilon=key[3],window=window,
                N_low=n1,N_high=n2,N_center=sqrt(Float64(n1)*n2),
                beta=beta,beta_ci_low=beta_ci[1],beta_ci_high=beta_ci[2],
                beta_meanfield=mfdelta/dn,
                beta_leading_log_law=log(b.reference["leading_scale"]/a.reference["leading_scale"])/dn,
                beta_lambert_meanfield=wdelta/dn,
                eta=eta,eta_ci_low=eta_ci[1],eta_ci_high=eta_ci[2],
                eta_meanfield=(mfdelta-known)/dx,eta_lambert_meanfield=(wdelta-known)/dx,
                eta_target=theory1.target,window_flag=flags))
        end
    end
    csv_table(joinpath(out,"window_exponents.csv"),rows)
    summary=NamedTuple[]
    for key in sort(collect(keys(groups)))
        key[2]=="tau" || continue
        epsilons=[k[3] for k in keys(groups) if k[1]==key[1] && k[2]=="tau"]
        key[3]==minimum(epsilons) || continue
        for window in ("span1","span2","span3")
            selected=filter(r->r.case==key[1] && r.method==key[2] && r.epsilon==key[3] && r.window==window,rows)
            isempty(selected) && continue
            lastwindow=selected[argmax([r.N_high for r in selected])]
            push!(summary,lastwindow)
        end
    end
    csv_table(joinpath(out,"largest_window_summary.csv"),summary)
    open(joinpath(out,"analysis_info.toml"),"w") do io
        TOML.print(io,Dict("points_read"=>count,"rows"=>length(rows),
            "analysis_sha256"=>bytes2hex(sha256(read(@__FILE__))),
            "source"=>info["source"],"bootstrap"=>"Independent point bootstrap streams paired by replicate index; shared endpoints retain covariance",
            "eta_critical"=>"slope of log(C/N^2/(log(log N))) against log(log N); target -1",
            "eta_upper"=>"slope of log(C/N) against log(log N); target 1/2",
            "window"=>"span1 adjacent sizes; span2 every second size; span3 every third size"))
    end
    println("Analyzed $count point files; saved $(length(rows)) exponent windows to $out")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==1 || error("Usage: analyze_boundary_scan.jl RESULTS_DIRECTORY")
    analyze_boundary_scan(abspath(ARGS[1]))
end
