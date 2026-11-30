"""Plot power exponents and logarithmic corrections from analyze_boundary_scan.jl.

Usage: python plot_boundary_scan.py results/production
Only saved data are read. Output goes to the scan's figures/ directory.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullLocator, MaxNLocator
import numpy as np


def method_rows(rows, case, window, method, epsilon):
    return sorted([r for r in rows if r["case"] == case and r["window"] == window
                   and r["method"] == method and float(r["epsilon"]) == epsilon],
                  key=lambda r: int(r["N_low"]))


def values(rows, column):
    return np.array([float(r[column]) for r in rows])


def draw_family(directory, config, rows, family, quantity):
    cases = [c for c in config["cases"] if c["boundary"] == family]
    count = len(cases)
    if not count:
        return None
    width, height, side = .85+3.25*(count-1)+2.35+.95, 4.55, 2.35
    fig = plt.figure(figsize=(width, height))
    window = "span1" if quantity == "beta" else "span3"
    epsilons = sorted(config["run"]["tau_epsilons"])
    assert len(epsilons) == 2, "This figure shows the two configured tau tolerances"
    styles = [("tau", epsilons[1], .85, "#B6A18F", "^"),
              ("ssa", 0., 1.18, "#377B5B", "s"),
              ("tau", epsilons[0], 1., "tab:orange", "o")]
    label = "Critical line" if family == "critical" else "Upper boundary"
    plotting_rows, axes, bounds = [], [], []
    for panel, case in enumerate(cases):
        ax = fig.add_axes([(.85+3.25*panel)/width, .83/height, side/width, side/height])
        ax.set_box_aspect(1)
        axes.append(ax)
        references = [method_rows(rows, case["name"], window, "tau", e) for e in epsilons]
        reference = max(references, key=len)
        if not reference:
            ax.text(.5, .5, "Waiting for saved points", transform=ax.transAxes, ha="center")
            continue
        x = values(reference, "N_center")
        mf = values(reference, quantity+"_meanfield")
        if quantity == "beta":
            leading = values(reference, "beta_leading_log_law")
            limit = 2 if family == "critical" else 1
            ax.axhline(limit, color=".82", linewidth=.7, zorder=0)
        else:
            leading = values(reference, "eta_target")
            limit = float(leading[0])
        lambert = values(reference, quantity+"_lambert_meanfield")
        ax.plot(x, mf, color="tab:blue", lw=1.8, zorder=2)
        ax.plot(x, leading, color=".2", lw=1.5, ls=(0, (4, 2)), zorder=2)
        ys = [mf, leading, np.array([limit])]
        if family == "critical":
            ax.plot(x, lambert, color="tab:purple", lw=1.5, ls=(0, (4, 1.6, 1, 1.6)), zorder=2)
            ys.append(lambert)
        all_x = [x]
        for method, epsilon, shift, color, marker in styles:
            selected = method_rows(rows, case["name"], window, method, epsilon)
            if not selected:
                continue
            center = values(selected, "N_center")
            y, low, high = [values(selected, quantity+s) for s in ("", "_ci_low", "_ci_high")]
            assert np.isfinite(np.concatenate([y, low, high])).all() and np.all(low <= high)
            ax.errorbar(center*shift, (low+high)/2, yerr=(high-low)/2, color=color,
                        linestyle="none", elinewidth=.8, capsize=1.8, capthick=.7, zorder=3)
            ax.plot(center*shift, y, color=color, marker=marker, markersize=3.8,
                    markerfacecolor="white", markeredgewidth=.8, linestyle="none", zorder=4)
            ys.extend([low, high])
            all_x.append(center)
            for r, cx in zip(selected, center):
                plotting_rows.append({"panel": chr(97+panel), "quantity": quantity,
                                      **r, "marker_x": float(cx*shift)})
        yy = np.concatenate([a[np.isfinite(a)] for a in ys])
        lo, hi = float(yy.min()), float(yy.max())
        pad = max(.015 if quantity == "beta" else .08, .09*(hi-lo))
        bounds.append((lo-pad, hi+pad))
        ax.set_ylim(lo-pad, hi+pad)
        xx = np.concatenate(all_x)
        ax.set_xscale("log")
        ax.set_xlim(xx.min()*.65, xx.max()*1.5)
        ax.xaxis.set_major_locator(LogLocator(base=10., numticks=5))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=".92", linewidth=.5, zorder=-1)
        ax.set_xlabel(r"$\sqrt{N_{\mathrm{lo}}N_{\mathrm{hi}}}$", labelpad=3.)
        if panel == 0:
            ax.set_ylabel(r"Effective exponent $\beta_{\mathrm{eff}}$" if quantity == "beta"
                          else r"Logarithmic exponent $\eta_{\mathrm{eff}}$", labelpad=4.)
        title = (rf"$g_\xi={case['g_xi']:g}$" if family == "critical"
                 else rf"$\bar g_\gamma={case['gbar_gamma']:g}$")
        ax.set_title(title, pad=7.)
        ax.text(-.18, 1.075, f"({chr(97+panel)})", transform=ax.transAxes, ha="left", va="bottom")
    # Common beta scale within each boundary; eta scales remain explicit per
    # panel because finite-size log corrections can differ substantially.
    if quantity == "beta" and bounds:
        for ax in axes:
            ax.set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))
    analytic_label = "Leading logarithmic law" if quantity == "beta" else "New log-law exponent"
    handles = [Line2D([], [], color="tab:blue", lw=1.8, label="Finite-size mean field"),
               Line2D([], [], color="tab:orange", marker="o", ms=3.8, mfc="white", lw=0,
                      label=rf"MC, $\epsilon_\tau={epsilons[0]:g}$"),
               Line2D([], [], color=".2", lw=1.5, ls=(0, (4, 2)), label=analytic_label),
               Line2D([], [], color="#B6A18F", marker="^", ms=3.8, mfc="white", lw=0,
                      label=rf"MC, $\epsilon_\tau={epsilons[1]:g}$"),
               Line2D([], [], color="tab:purple", lw=1.5, ls=(0, (4, 1.6, 1, 1.6)),
                      label=r"Lambert-$W$" if family == "critical" else ""),
               Line2D([], [], color="#377B5B", marker="s", ms=3.8, mfc="white", lw=0,
                      label="Exact Gillespie")]
    if family != "critical":
        handles[4] = Line2D([], [], color="none", lw=0, label="")
    title = label+": "+("effective power exponent" if quantity == "beta" else "logarithmic correction")
    fig.suptitle(title, x=.51, y=.985, fontsize=12.)
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.51, .915),
               handlelength=2.4, columnspacing=1.5, handletextpad=.6, labelspacing=.65, fontsize=9.)
    nr, nb = config["run"]["trajectories"], config["run"]["bootstrap_replicates"]
    if quantity == "beta":
        law = (r"$I_\star\sim N^2\ln\ln N/\ln N$" if family == "critical"
               else r"$I_\star\sim N\sqrt{\ln N/\bar g_\gamma}$")
        footer = "Analytical law: "+law+". Adjacent-size slopes; identical endpoints for every prediction."
    elif family == "critical":
        footer = r"$\eta_{\mathrm{eff}}=\Delta\ln[I_\star/(N^2\ln\ln N)]/\Delta\ln\ln N$; wider windows. Predicted limit: $-1$."
    else:
        footer = r"$\eta_{\mathrm{eff}}=\Delta\ln(I_\star/N)/\Delta\ln\ln N$; wider windows. Predicted limit: $1/2$."
    fig.text(.06, .055, footer, fontsize=8.)
    fig.text(.06, .022, rf"Bars: 95\% bootstrap intervals ({nb} resamples); {nr} trajectories per point. Markers are slightly separated in $N$.", fontsize=8.)
    output = directory/"figures"/(family+"_"+("exponents" if quantity == "beta" else "log_correction"))
    output.parent.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(output.with_suffix("."+ext), dpi=200, facecolor="white")
    plt.close(fig)
    if plotting_rows:
        with output.with_name(output.name+"_data.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(plotting_rows[0]))
            writer.writeheader()
            writer.writerows(plotting_rows)
    return str(output.with_suffix(".png"))


def main(directory):
    source = directory/"analysis/window_exponents.csv"
    rows = list(csv.DictReader(source.open()))
    config = tomllib.loads((directory/"config.toml").read_text())
    plt.rcParams.update({"text.usetex": True,
        "text.latex.preamble": r"\usepackage{physics,bm,amsfonts}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 10., "axes.titlesize": 10.5, "axes.labelsize": 10.,
        "xtick.labelsize": 9., "ytick.labelsize": 9., "axes.linewidth": .8,
        "xtick.major.width": .7, "ytick.major.width": .7,
        "xtick.major.size": 3., "ytick.major.size": 3., "legend.frameon": False})
    outputs = [p for f in ("critical", "upper") for q in ("beta", "eta")
               if (p := draw_family(directory, config, rows, f, q)) is not None]
    (directory/"figures/plot_provenance.json").write_text(json.dumps({
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_rows": len(rows), "outputs": outputs, "new_simulations": False,
        "eta_critical": "Delta log[C/(N^2 ln ln N)] / Delta log log N; target -1",
        "eta_upper": "Delta log[C/N] / Delta log log N; target 1/2"}, indent=2)+"\n")
    print("\n".join(outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory.resolve())
