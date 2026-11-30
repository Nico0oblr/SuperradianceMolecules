module BoundaryMC

using Random
using Distributions: Poisson

export transition_rates, trajectory, critical_loss, case_parameters, time_scale,
       analytical_reference, seeded_rng

# Dicke transition rates and constrained-coordinate tau selection adapted from
# MonteCarloMF.jl, Nico S. Bassler, Julian Lyne and Javier Cuerda (2026), MIT.
# All times here are tau=N*Gamma*t; the returned observable is C=<S^+S^->,
# equivalently I/Gamma for a constant physical collective decay rate Gamma.

function critical_loss(d::Real)
    0 <= d <= 1 || throw(ArgumentError("critical line requires 0 <= g_xi <= 1"))
    x = (1-Float64(d))/2
    # Avoid cancellation of the two leading terms near the endpoint.
    x < 1e-3 && return sum(2*x^k/(k*(k-1)) for k in 2:12)
    return 2*x + 2*(1-x)*log1p(-x)
end

function case_parameters(case, n)
    boundary = case["boundary"]
    if boundary == "critical"
        d = Float64(case["g_xi"])
        0 <= d < 1 || error("Use boundary=endpoint for g_xi=1, zero loss")
        b = critical_loss(d)
    elseif boundary == "upper"
        d, b = 1.0, Float64(case["gbar_gamma"])
        b > 0 || error("The upper-boundary case requires positive gbar_gamma")
    elseif boundary == "endpoint"
        d, b = 1.0, 0.0
    else
        error("Unknown boundary '$boundary': use critical, upper, or endpoint")
    end
    return (; g_xi=d, gbar_gamma=b, g_gamma=b/log(Float64(n)))
end

function time_scale(case, n, p)
    case["boundary"] == "endpoint" && return cbrt(Float64(n))
    case["boundary"] == "upper" && return 1/sqrt(p.g_gamma)
    # The linear gain changes sign here. The actual critical-line peak occurs
    # somewhat earlier; use an extended window around this scale.
    return max(1., log(2/(1+p.g_xi))/p.g_gamma)
end

function lambertw_positive(z)
    z > 0 || throw(ArgumentError("Lambert W argument must be positive"))
    w = log1p(z)
    for _ in 1:40
        step = (w+log(w)-log(z))/(1+1/w)
        w -= step
        abs(step) < 2e-14*max(1., w) && return w
    end
    error("Lambert W iteration did not converge")
end

function analytical_reference(case, n, p)
    nf, l = Float64(n), log(Float64(n))
    if case["boundary"] == "critical"
        coefficient = (1+p.g_xi)*p.gbar_gamma/2
        scale = nf^2*log(l)/l
        lambert = nf^2*(1+p.g_xi)/2*p.g_gamma *
                  lambertw_positive(1/(p.g_gamma*(1-p.g_xi)))
        return Dict("leading_scale"=>scale, "leading_mf_coefficient"=>coefficient,
                    "lambert_mf_peak"=>lambert,
                    "local_leading_beta"=>2-1/l+1/(l*log(l)))
    elseif case["boundary"] == "upper"
        scale = nf*sqrt(l/p.gbar_gamma)
        return Dict("leading_scale"=>scale,
                    "leading_mf_coefficient"=>0.5410442246351817,
                    "lambert_mf_peak"=>NaN, "local_leading_beta"=>1+1/(2*l))
    end
    return Dict("leading_scale"=>nf^(4/3), "leading_mf_coefficient"=>NaN,
                "lambert_mf_peak"=>NaN, "local_leading_beta"=>4/3)
end

"""The five channel rates in scaled time tau=N*Gamma*t.

Channel increments (Delta S, Delta M): (0,-1), (+1,0), (-1,0),
(-1,-1), (+1,-1). The first channel combines collective emission and
local decay that leaves S unchanged. No transition rate is clipped.
"""
@inline function transition_rates(s::Float64, m::Float64, n::Int, d::Float64, e::Float64)
    nf = Float64(n)
    c = (s+m)*(s-m+1)
    zminus = s == 0 ? 0. : (nf+2s+2)*(s-m)*(s+m)/(4s*(2s+1))
    zplus = (nf-2s)*(s+1-m)*(s+1+m)/(4*(s+1)*(2s+1))
    loss0 = s == 0 ? 0. : (nf+2)*(s+m)*(s-m+1)/(4s*(s+1))
    lossminus = s == 0 ? 0. : (nf+2s+2)*(s+m)*(s+m-1)/(4s*(2s+1))
    lossplus = (nf-2s)*(s-m+1)*(s-m+2)/(4*(s+1)*(2s+1))
    return (c/nf+e*loss0, d*zplus, d*zminus, e*lossminus, e*lossplus)
end

@inline function apply_channel(s, m, channel)
    channel == 1 && return (s, m-1)
    channel == 2 && return (s+1, m)
    channel == 3 && return (s-1, m)
    channel == 4 && return (s-1, m-1)
    return (s+1, m-1)
end

@inline physical(s, m, halfn) = 0 <= s <= halfn && -s <= m <= s

"""A deterministic RNG stream from an explicit unsigned 64-bit seed."""
function seeded_rng(seed::UInt64)
    return Xoshiro(seed)
end

"""Sample one trajectory without stopping on a trajectory's individual peak.

The exact SSA fills the grid with the state *before* its next jump. Adaptive
tau-leaping limits steps using drift and variance of S+M, S-M and N/2-S,
rejects nonphysical proposals, and falls back to exact SSA. Leap sizes never
exceed the next sampling time. Odd N is supported using half-integer spins.
"""
function trajectory(n::Int, d::Float64, e::Float64, times;
                    rng, method="ssa", epsilon=.03, min_expected_events=20.,
                    max_rejections=20, max_steps=20_000_000)
    n >= 2 && n <= 2^50 || throw(ArgumentError("N must lie between 2 and 2^50"))
    method in ("ssa", "tau") || throw(ArgumentError("method must be ssa or tau"))
    d >= 0 && e >= 0 || throw(ArgumentError("Rates must be nonnegative"))
    0 < epsilon < 1 || throw(ArgumentError("epsilon must lie in (0,1)"))
    issorted(times) && first(times) == 0 && all(diff(times) .> 0) ||
        throw(ArgumentError("Sampling times must start at zero and strictly increase"))
    halfn = n/2.
    s = m = halfn
    t, k = 0., 1
    out = Vector{Float64}(undef, length(times))
    ssa_events = leaps = rejected = leaped_events = 0
    for step in 1:max_steps
        while k <= length(times) && times[k] <= t
            out[k] = (s+m)*(s-m+1)
            k += 1
        end
        k > length(times) && return out, (; ssa_events, leaps, rejected, leaped_events)
        r = transition_rates(s,m,n,d,e)
        minimum(r) >= 0 || error("Negative transition rate at S=$s, M=$m")
        total = sum(r)
        if total == 0
            out[k:end] .= (s+m)*(s-m+1)
            return out, (; ssa_events, leaps, rejected, leaped_events)
        end
        if method == "tau"
            r1,r2,r3,r4,r5 = r
            x = (s+m, s-m, halfn-s)
            drift = (-r1+r2-r3-2r4, r1+r2-r3+2r5, -r2+r3+r4-r5)
            variance = (r1+r2+r3+4r4, r1+r2+r3+4r5, r2+r3+r4+r5)
            dt = times[k]-t
            for j in 1:3
                g = max(1., x[j])
                drift[j] != 0 && (dt = min(dt, epsilon*g/abs(drift[j])))
                variance[j] > 0 && (dt = min(dt, epsilon^2*g^2/variance[j]))
            end
            accepted = false
            if isfinite(dt) && dt > 0 && total*dt >= min_expected_events
                for _ in 1:max_rejections
                    # Explicit draws keep mutable loop variables out of a
                    # closure, preserving type inference in the SSA path too.
                    a = rand(rng, Poisson(r1*dt))
                    b = rand(rng, Poisson(r2*dt))
                    c = rand(rng, Poisson(r3*dt))
                    f = rand(rng, Poisson(r4*dt))
                    g = rand(rng, Poisson(r5*dt))
                    sn, mn = s+b-c-f+g, m-a-f-g
                    if physical(sn,mn,halfn)
                        s,m = sn,mn
                        t += dt
                        leaps += 1
                        leaped_events += a+b+c+f+g
                        accepted = true
                        break
                    end
                    rejected += 1
                    dt /= 2
                    total*dt < min_expected_events && break
                end
            end
            accepted && continue
        end
        next_t = t + randexp(rng)/total
        c = (s+m)*(s-m+1)
        while k <= length(times) && times[k] < next_t
            out[k] = c
            k += 1
        end
        k > length(times) && return out, (; ssa_events, leaps, rejected, leaped_events)
        threshold, cumulative, channel = rand(rng)*total, 0., 5
        for j in 1:5
            cumulative += r[j]
            if threshold < cumulative
                channel = j
                break
            end
        end
        s,m = apply_channel(s,m,channel)
        physical(s,m,halfn) || error("SSA left the physical Dicke triangle")
        t = next_t
        ssa_events += 1
    end
    error("Trajectory exceeded max_steps=$max_steps at N=$n, g_xi=$d, g_gamma=$e")
end

end # module
