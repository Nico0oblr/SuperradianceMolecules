"""Peak-intensity exponents on four cuts through the phase diagram.

Usage: python plot_exponent_cuts.py

Top row: adaptive tau-leaping exponents and finite-size mean field over the same
system sizes (cached_tau_leaping/corrected_cached_exponents.csv).
Bottom row: exact Gillespie exponents and finite-size mean field over
N = 4096 to 262144 (exact_gillespie/exponents.csv and config.toml).
Dashed lines show the analytical large-N exponent, dotted lines the boundary of
the fully collective regime. Writes exponent_cuts.pdf and exponent_cuts.png next
to this script. Needs NumPy and Matplotlib. Plotting launches no simulations.
"""
from pathlib import Path
import csv
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CUTS = ["loss_gxi0", "loss_gxi04", "deph_gbar01", "deph_gbar02"]
N_LOW, N_HIGH = 4096, 262144


def boundary(g_xi):
    """Critical scaled loss rate at dephasing g_xi."""
    g_xi = np.asarray(g_xi, dtype=float)
    return 1 - g_xi - (1 + g_xi)*np.log(2/(1 + g_xi))


def analytic(g_xi, gbar):
    """Large-N peak exponent beta(g_xi, gbar_gamma)."""
    g_xi, gbar = np.broadcast_arrays(np.asarray(g_xi, float), np.asarray(gbar, float))
    beta = np.ones(g_xi.shape)
    beta[(g_xi < 1) & (gbar == 0)] = 2
    inside = (g_xi < 1) & (gbar > 0)
    beta[inside] = np.clip(1 + boundary(g_xi[inside])/gbar[inside], 1, 2)
    return beta


def critical_dephasing(gbar):
    """Dephasing g_xi at which boundary(g_xi) equals gbar (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi)/2
        lo, hi = (mid, hi) if boundary(mid) > gbar else (lo, mid)
    return (lo + hi)/2


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def tau_leaping_cuts():
    rows = read(HERE/"cached_tau_leaping"/"corrected_cached_exponents.csv")
    cuts = []
    for k in range(4):
        column = "gbar_gamma" if k < 2 else "g_xi"
        subset = sorted((r for r in rows if r["panel"] == "abcd"[k]), key=lambda r: float(r[column]))
        cuts.append(dict(x=[float(r[column]) for r in subset],
                         beta=[float(r["mc_beta"]) for r in subset],
                         mean_field=[float(r["corrected_mf_beta"]) for r in subset],
                         g_xi=float(subset[0]["g_xi"]), gbar=float(subset[0]["gbar_gamma"])))
    return cuts


def gillespie_cuts():
    directory = HERE/"exact_gillespie"
    cases = {c["name"]: c for c in tomllib.loads((directory/"config.toml").read_text())["cases"]}
    cuts = {name: [] for name in CUTS}
    for r in read(directory/"exponents.csv"):
        if r["method"] == "ssa" and int(r["N_low"]) == N_LOW and int(r["N_high"]) == N_HIGH:
            case = cases[r["case"]]
            cuts[case["cut"]].append((case["x"], float(r["beta"]), float(r["beta_ci_low"]),
                                      float(r["beta_ci_high"]), float(r["beta_meanfield"])))
    return [np.array(sorted(cuts[name])) for name in CUTS]


def main():
    tau, exact = tau_leaping_cuts(), gillespie_cuts()
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8), sharey=True, constrained_layout=True)
    for k in range(4):
        g_xi, gbar = tau[k]["g_xi"], tau[k]["gbar"]
        grid = np.linspace(0, 0.5 if k < 2 else 1.1, 1001)
        theory = analytic(g_xi, grid) if k < 2 else analytic(grid, gbar)
        edge = float(boundary(g_xi)) if k < 2 else critical_dephasing(gbar)
        title = f"$g_\\xi={g_xi:.4g}$" if k < 2 else f"$\\bar g_\\gamma={gbar:.4g}$"
        for row in range(2):
            ax = axes[row, k]
            ax.plot(grid, theory, color="0.2", ls="--", lw=1.2, label="Analytical")
            ax.axvline(edge, color="0.7", ls=":", lw=0.8)
            ax.set(xlim=(0, grid[-1]), ylim=(0.97, 2.05), title=title)
        axes[0, k].plot(tau[k]["x"], tau[k]["mean_field"], color="tab:blue", lw=1.5,
                        label="Finite-size mean field")
        axes[0, k].plot(tau[k]["x"], tau[k]["beta"], "o", color="tab:orange", mfc="white", ms=3,
                        label="Tau-leaping")
        x, beta, low, high, mean_field = exact[k].T
        axes[1, k].plot(x, mean_field, color="tab:blue", lw=1.5, label="Finite-size mean field")
        axes[1, k].errorbar(x, beta, yerr=[beta - low, high - beta], fmt="s", color="tab:green",
                            mfc="white", ms=3, elinewidth=0.6, label="Exact Gillespie")
        axes[1, k].set_xlabel(r"$\bar g_\gamma$" if k < 2 else r"$g_\xi$")
    for row in range(2):
        axes[row, 0].set_ylabel(r"$\beta$")
        axes[row, 3].legend(fontsize=7, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(HERE/f"exponent_cuts.{ext}", dpi=200)
    print("wrote", HERE/"exponent_cuts.pdf")


if __name__ == "__main__":
    main()
