include("MonteCarloMF.jl")

using Statistics
using LinearAlgebra

# The bootstrap below runs inside threaded loops over parameter points.
BLAS.set_num_threads(1)

collective_intensity(S, M, N, Γ, ξ) = (S + M) * (S - M + 1)

"""
    ensemble_peak(N, Γ, ξ, γ, t_max; method, ε, N_traj, N_boot, nsave, rng)

Peak of the trajectory-averaged intensity I/Γ on `nsave` times up to `t_max`.
`method` is `:gillespie` (exact) or `:tau` (adaptive tau-leaping with tolerance `ε`).

Returns the peak, the peaks of `N_boot` bootstrap resamples of the trajectories,
and the averaged intensity.
"""
function ensemble_peak(N, Γ, ξ, γ, t_max;
    method,
    ε = 0.03,
    N_traj = 2000,
    N_boot = 1000,
    nsave = 2000,
    rng = Xoshiro(1234),
)
    saveat = collect(range(0.0, t_max, length = nsave))
    traces = zeros(nsave, N_traj)

    for i in 1:N_traj
        if method == :gillespie
            traces[:, i] = run_trajectory_sampled(N, Γ, ξ, γ, saveat, collective_intensity; rng = rng)
        else
            traces[:, i] = run_trajectory_sampled_adaptive_tau(N, Γ, ξ, γ, saveat, collective_intensity; ε = ε, rng = rng)
        end
    end

    I_mean = vec(mean(traces, dims = 2))

    # Draw N_traj trajectories with replacement, average them, take the peak.
    I_peak_boot = zeros(N_boot)
    for b in 1:N_boot
        counts = zeros(N_traj)
        for _ in 1:N_traj
            counts[rand(rng, 1:N_traj)] += 1
        end
        I_peak_boot[b] = maximum(traces * counts) / N_traj
    end

    return (I_peak = maximum(I_mean), I_peak_boot = I_peak_boot, I_mean = I_mean)
end

# Finite-size mean-field equations for u = [ln 𝔍, 𝔪] with 𝔍 = I/(Γ N²), in the
# time τ = N Γ t. They keep the terms -2𝔍/N and g_ξ (𝔪 + 1/2)/N.
function meanfield_finite_size!(du, u, p, τ)
    logI, m = u
    g_xi, g_gamma, N = p

    du[1] = 2 * m - g_xi - g_gamma - 2 / N + g_xi * (m + 0.5) / (N * exp(logI))
    du[2] = -exp(logI) - g_gamma * (m + 0.5)
end

"""
    meanfield_finite_size_peak(N, Γ, ξ, γ, t_max; nsave)

Peak of the finite-size mean-field intensity I/Γ on `nsave` times up to `t_max`.
"""
function meanfield_finite_size_peak(N, Γ, ξ, γ, t_max; nsave = 2000)
    p = (ξ / (N * Γ), γ / (N * Γ), N)
    τ_max = N * Γ * t_max

    prob = ODEProblem(meanfield_finite_size!, [-log(N), 0.5], (0.0, τ_max), p)
    sol = solve(prob, Tsit5(); reltol = 1e-10, abstol = 1e-12, saveat = range(0.0, τ_max, length = nsave))

    return Float64(N)^2 * maximum(exp(u[1]) for u in sol.u)
end
