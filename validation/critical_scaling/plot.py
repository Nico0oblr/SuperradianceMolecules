"""Peak-intensity exponents at criticality.

Usage: python plot.py

Reads the exponent tables of the two runs in this folder
(<run>/analysis/window_exponents.csv) and writes critical_scaling.pdf and
critical_scaling.png next to this script. Needs NumPy, Matplotlib and LaTeX.
Plotting launches no simulations.

Top row: fully collective critical line at three dephasing strengths
(critical_line_scan). Bottom row: pure-dephasing endpoint and the boundary to
the independent-emitter regime at two loss strengths (boundary_scan). Each
point is the exponent between two sizes that differ by a factor of four.
"""
from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent

# (run folder, case name) for panels (a) to (f).
PANELS = [
    ("critical_line_scan", "critical_pure_loss"),
    ("critical_line_scan", "critical_mixed_04"),
    ("critical_line_scan", "critical_mixed_08"),
    ("boundary_scan", "zero_loss_endpoint"),
    ("boundary_scan", "upper_loss_01"),
    ("boundary_scan", "upper_loss_03"),
]

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath}", "font.size": 8, "axes.labelsize": 8,
    "axes.linewidth": .55, "legend.frameon": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.width": .48, "ytick.major.width": .48,
    "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.labelpad": 1.3, "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
})

COLOR = {"ssa": "#00865e", "tau": "#ff7f0e"}
MARKER = {"ssa": ("s", 3.45), "tau": ("o", 2.45)}
MEAN_FIELD = dict(color="#1f77b4", lw=1.15, zorder=5)
LEADING_LAW = dict(color="#303030", lw=1.05, ls=(0, (3, 2)))

# Figure size and panel geometry in points.
WIDTH, HEIGHT, SIDE = 508.095, 301, 109


def load(run):
    with (HERE/run/"analysis"/"window_exponents.csv").open() as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def draw_points(ax, rows, method):
    """Exponents with their 95% intervals against the larger size of each pair."""
    x, y, low, high = (column(rows, k) for k in ("N_high", "beta", "beta_ci_low", "beta_ci_high"))
    assert np.isfinite([x, y, low, high]).all() and (low <= high).all()
    marker, size = MARKER[method]
    ax.errorbar(x, (low+high)/2, yerr=(high-low)/2, fmt="none", ecolor=COLOR[method],
                elinewidth=.57, capsize=1.15, capthick=.55, zorder=3)
    ax.plot(x, y, ls="none", marker=marker, ms=size, mec=COLOR[method], mfc="white",
            mew=.7, zorder=4)


def legend_marker(method):
    marker, size = MARKER[method]
    return Line2D([], [], ls="", marker=marker, ms=size, mec=COLOR[method], mfc="white", mew=.7)


def main():
    tables = {run: load(run) for run in {run for run, _ in PANELS}}
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
    width, height = fig.get_size_inches()*72
    for k, (run, case) in enumerate(PANELS):
        top = k < 3
        left, bottom = 52 + 155*(k % 3), 173 if top else 38
        ax = fig.add_axes((left/width, bottom/height, SIDE/width, SIDE/height))

        # Adjacent size pairs; tau-leaping at the smallest tolerance of the run.
        rows = [r for r in tables[run] if r["case"] == case and r["window"] == "span1"]
        tolerance = min(float(r["epsilon"]) for r in rows if r["method"] == "tau")
        tau = sorted((r for r in rows if r["method"] == "tau" and float(r["epsilon"]) == tolerance),
                     key=lambda r: int(r["N_high"]))
        exact = [r for r in rows if r["method"] == "ssa"]
        assert all(int(r["N_high"]) == 4*int(r["N_low"]) for r in tau + exact)

        x = column(tau, "N_high")
        ax.plot(x, column(tau, "beta_meanfield"), **MEAN_FIELD)
        ax.plot(x, column(tau, "beta_leading_log_law"), **LEADING_LAW)
        draw_points(ax, exact, "ssa")
        draw_points(ax, tau, "tau")

        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        if top:
            ax.set(xlim=(1.65e5, 2.25e7), ylim=(1.853, 2.007),
                   yticks=[1.88, 1.92, 1.96, 2.0], xticks=[1e6, 1e7])
        else:
            ax.set(xlim=(680, 2.6e7), xticks=[1e3, 1e5, 1e7])
            if k > 3:
                ax.set(ylim=(.972, 1.30), yticks=[1.0, 1.1, 1.2, 1.3])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_xlabel(r"$N$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\beta$", labelpad=1.8)
        value = float(tau[0]["g_xi" if top else "gbar_gamma"])
        ax.set_title((r"$g_\xi=" if top else r"$\bar g_\gamma=") + f"{value:g}$", fontsize=8, pad=5)
        ax.annotate(f"({'abcdef'[k]})", xy=(0, 1), xycoords="axes fraction", xytext=(-14, 7),
                    textcoords="offset points", va="bottom", ha="left", fontsize=8, clip_on=False)

        # Every interval must lie inside the plotted range.
        low_limit, high_limit = ax.get_ylim()
        for r in tau + exact:
            assert low_limit <= float(r["beta_ci_low"]) <= float(r["beta_ci_high"]) <= high_limit, (k, r)

    fig.legend([legend_marker("ssa"), legend_marker("tau"),
                Line2D([], [], **MEAN_FIELD), Line2D([], [], **LEADING_LAW)],
               ["Gillespie", "Tau-leaping", "Mean field", "Leading law"],
               loc="lower center", bbox_to_anchor=(.5, .003), ncol=4, handlelength=1.9,
               handletextpad=.5, columnspacing=1.45, borderaxespad=0, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(HERE/f"critical_scaling.{ext}", dpi=260, facecolor="white")
    print("wrote", HERE/"critical_scaling.pdf")


if __name__ == "__main__":
    main()
