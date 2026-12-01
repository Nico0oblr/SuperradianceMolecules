include("PeakStatistics.jl")

using Base.Threads
using JLD2

# Exact Gillespie simulations on four cuts through the phase diagram, at the
# grid values of the tau-leaping scan in beta_mc_scan_data.jld2. The finite-size
# mean field is evaluated at the same sizes and at the sizes of that scan.

function generate_exponent_cuts_data(;
    outfile = "../plot_data/exponent_cuts_data.jld2",
    scan_file = "../plot_data/beta_mc_scan_data.jld2",
    Ns = [4096, 16384, 65536, 262144],
    N_traj = 2000,
    N_boot = 1000,
    time_factor = 8.0,
    nsave = 1025,
    seed = 20261130,
)
    Γ = 1.0

    scan = load(scan_file)
    g_xis = scan["g_xis"]
    gbars_gamma = scan["gbars_gamma"]

    # The tau-leaping exponents use the second-smallest and the largest scan size.
    Ns_scan = scan["Ns"][[2, end]]
    nsave_scan = scan["nsave"]

    # Cuts 1 and 2 at fixed g_xi, cuts 3 and 4 at fixed gbar_gamma.
    n_gamma = length(gbars_gamma)
    n_xi = length(g_xis)

    cut = vcat(fill(1, n_gamma), fill(2, n_gamma), fill(3, n_xi), fill(4, n_xi))
    g_xi = vcat(fill(g_xis[1], n_gamma), fill(g_xis[19], n_gamma), g_xis, g_xis)
    gbar_gamma = vcat(gbars_gamma, gbars_gamma, fill(gbars_gamma[11], n_xi), fill(gbars_gamma[21], n_xi))

    n_points = length(cut)

    mc_peak_intens = zeros(n_points, length(Ns))
    mc_peak_intens_boot = zeros(n_points, length(Ns), N_boot)
    mc_mean_intens = zeros(n_points, length(Ns), nsave)
    mf_peak_intens = zeros(n_points, length(Ns))
    mf_peak_intens_scan = zeros(n_points, length(Ns_scan))

    rates(i, N) = (g_xi[i] * N * Γ, gbar_gamma[i] * N * Γ / log(N), time_factor * log(N) / N)

    jobs = collect(enumerate(CartesianIndices((n_points, length(Ns)))))
    completed = Atomic{Int}(0)

    @threads :greedy for (index, job) in jobs
        i, k = Tuple(job)
        N = Ns[k]
        ξ, γ, t_max = rates(i, N)

        mc = ensemble_peak(N, Γ, ξ, γ, t_max;
            method = :gillespie,
            N_traj = N_traj,
            N_boot = N_boot,
            nsave = nsave,
            rng = Xoshiro(seed + index),
        )

        mc_peak_intens[i, k] = mc.I_peak
        mc_peak_intens_boot[i, k, :] = mc.I_peak_boot
        mc_mean_intens[i, k, :] = mc.I_mean
        mf_peak_intens[i, k] = meanfield_finite_size_peak(N, Γ, ξ, γ, t_max; nsave = nsave)

        atomic_add!(completed, 1)
        println("Exponent cuts: cut $(cut[i]), g_xi=$(round(g_xi[i], digits=4)), ",
            "gbar_gamma=$(round(gbar_gamma[i], digits=4)), N=$N, completed $(completed[])/$(length(jobs))")
    end

    for i in 1:n_points, k in eachindex(Ns_scan)
        N = Ns_scan[k]
        ξ, γ, t_max = rates(i, N)
        mf_peak_intens_scan[i, k] = meanfield_finite_size_peak(N, Γ, ξ, γ, t_max; nsave = nsave_scan)
    end

    jldsave(outfile;
        cut = cut,
        g_xi = g_xi,
        gbar_gamma = gbar_gamma,
        Ns = Ns,
        Ns_scan = Ns_scan,
        N_traj = N_traj,
        N_boot = N_boot,
        method = "gillespie",
        time_factor = time_factor,
        nsave = nsave,
        seed = seed,
        mc_peak_intens = mc_peak_intens,
        mc_peak_intens_boot = mc_peak_intens_boot,
        mc_mean_intens = mc_mean_intens,
        mf_peak_intens = mf_peak_intens,
        mf_peak_intens_scan = mf_peak_intens_scan,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_exponent_cuts_data()
end
