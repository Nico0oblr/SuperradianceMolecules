include("PeakStatistics.jl")
include("AnalyticResults.jl")

using Base.Threads
using JLD2

# Peak intensities on the three phase boundaries, from exact Gillespie
# simulations at the smaller sizes, tau-leaping at all sizes, and finite-size
# mean field.

# Simulated time window in units of 1/(NΓ).
function boundary_time_window(g_xi, gbar_gamma, N)
    gbar_gamma == 0 && return 4 * cbrt(N)
    g_gamma = gbar_gamma / log(N)
    g_xi == 1 && return 4 / sqrt(g_gamma)
    return 4 * max(1.0, log(2 / (1 + g_xi)) / g_gamma)
end

# Leading scaling law of the peak intensity on each boundary, up to a constant.
function boundary_scaling_law(g_xi, gbar_gamma, N)
    gbar_gamma == 0 && return N^(4 / 3)
    g_xi == 1 && return N * sqrt(log(N) / gbar_gamma)
    return N^2 * log(log(N)) / log(N)
end

function generate_critical_scaling_data(;
    outfile = "../plot_data/critical_scaling_data.jld2",
    N_traj = 2000,
    N_boot = 1000,
    nsave = 4097,
    seed = 20261117,
)
    Γ = 1.0

    Ns_line = 4 .^ (8:12)
    Ns_edge = 4 .^ (4:12)

    cases = [
        # Fully collective critical line.
        (g_xi = 0.0, gbar_gamma = analytic_spont_boundary(0.0), Ns = Ns_line, ε = 0.00375, N_max_gillespie = 4^9),
        (g_xi = 0.4, gbar_gamma = analytic_spont_boundary(0.4), Ns = Ns_line, ε = 0.00375, N_max_gillespie = 4^9),
        (g_xi = 0.8, gbar_gamma = analytic_spont_boundary(0.8), Ns = Ns_line, ε = 0.00375, N_max_gillespie = 4^9),
        # Pure-dephasing endpoint.
        (g_xi = 1.0, gbar_gamma = 0.0, Ns = Ns_edge, ε = 0.015, N_max_gillespie = 4^6),
        # Boundary to the independent-emitter regime.
        (g_xi = 1.0, gbar_gamma = 0.1, Ns = Ns_edge, ε = 0.015, N_max_gillespie = 4^6),
        (g_xi = 1.0, gbar_gamma = 0.3, Ns = Ns_edge, ε = 0.015, N_max_gillespie = 4^6),
    ]

    # Gillespie entries stay NaN above N_max_gillespie.
    data = map(cases) do case
        n = length(case.Ns)
        (; case...,
            tau_peak_intens = zeros(n),
            tau_peak_intens_boot = zeros(n, N_boot),
            tau_mean_intens = zeros(n, nsave),
            gillespie_peak_intens = fill(NaN, n),
            gillespie_peak_intens_boot = fill(NaN, n, N_boot),
            gillespie_mean_intens = fill(NaN, n, nsave),
            mf_peak_intens = zeros(n),
            scaling_law = [boundary_scaling_law(case.g_xi, case.gbar_gamma, Float64(N)) for N in case.Ns],
            time_window = [boundary_time_window(case.g_xi, case.gbar_gamma, N) for N in case.Ns],
        )
    end

    jobs = [(c, k, method) for c in eachindex(cases) for k in eachindex(cases[c].Ns) for method in (:tau, :gillespie)
            if method == :tau || cases[c].Ns[k] <= cases[c].N_max_gillespie]
    completed = Atomic{Int}(0)

    @threads :greedy for (index, (c, k, method)) in collect(enumerate(jobs))
        d = data[c]
        N = d.Ns[k]
        ξ = d.g_xi * N * Γ
        γ = d.gbar_gamma * N * Γ / log(N)
        t_max = d.time_window[k] / (N * Γ)

        mc = ensemble_peak(N, Γ, ξ, γ, t_max;
            method = method,
            ε = d.ε,
            N_traj = N_traj,
            N_boot = N_boot,
            nsave = nsave,
            rng = Xoshiro(seed + index),
        )

        if method == :tau
            d.tau_peak_intens[k] = mc.I_peak
            d.tau_peak_intens_boot[k, :] = mc.I_peak_boot
            d.tau_mean_intens[k, :] = mc.I_mean
            d.mf_peak_intens[k] = meanfield_finite_size_peak(N, Γ, ξ, γ, t_max; nsave = nsave)
        else
            d.gillespie_peak_intens[k] = mc.I_peak
            d.gillespie_peak_intens_boot[k, :] = mc.I_peak_boot
            d.gillespie_mean_intens[k, :] = mc.I_mean
        end

        atomic_add!(completed, 1)
        println("Critical scaling: g_xi=$(d.g_xi), gbar_gamma=$(round(d.gbar_gamma, digits=4)), ",
            "N=$N, $method, completed $(completed[])/$(length(jobs))")
    end

    jldsave(outfile;
        data = data,
        N_traj = N_traj,
        N_boot = N_boot,
        nsave = nsave,
        seed = seed,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_critical_scaling_data()
end
