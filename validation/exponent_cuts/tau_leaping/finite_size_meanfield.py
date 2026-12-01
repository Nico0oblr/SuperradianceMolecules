"""Finite-size mean-field exponents at the sizes of the tau-leaping cuts.

Usage: python finite_size_meanfield.py

Reads peaks.csv. It holds the tau-leaping peak intensities on four cuts through
the phase diagram, exported from plot_data/beta_mc_scan_data.jld2, and the peaks
of the leading-order mean-field equations at the same system sizes. This script
integrates the finite-size mean-field equations

    dq/dtau = (2m - g_xi - g_gamma - 2/N) q + g_xi (m + 1/2)/N,
    dm/dtau = -q - g_gamma (m + 1/2),      q(0) = 1/N,  m(0) = 1/2,

with q = I/(Gamma N^2), tau = N Gamma t and g_gamma = gbar_gamma/ln N. It writes
meanfield_peaks.csv and exponents.csv next to itself. Needs NumPy and SciPy.
No stochastic simulation is run.
"""
from pathlib import Path
import csv

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def finite_size_peak(n, g_xi, gbar, rtol=2e-10, atol=1e-11, sampling=2000):
    """Peak of q and its time tau, sampled on a uniform grid up to 8 ln N."""
    ln = np.log(float(n))
    loss = gbar / ln

    def rhs(t, y):
        logq, m = y
        return (2*m-g_xi-loss-2/n + g_xi*(m+.5)*np.exp(-ln-logq),
                -np.exp(logq)-loss*(m+.5))

    sol = solve_ivp(rhs, (0., 8*ln), (-ln, .5), method="DOP853",
                    rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    times = np.linspace(0., 8*ln, sampling)
    values = np.exp(sol.sol(times)[0])
    k = np.argmax(values)
    assert np.isfinite(values).all() and np.min(values) > 0
    assert k < .8*len(times), (n, g_xi, gbar, k)
    return float(values[k]), float(times[k])


def exponent(q1, q2, n1, n2, plateau_rule=True):
    """Exponent of I/Gamma = N^2 q between two sizes.

    With plateau_rule, peaks that differ by at most 1% count as equal, as in
    the estimator used for the tau-leaping exponents.
    """
    slope = np.log(q2/q1)/np.log(n2/n1)
    if plateau_rule and abs(q2-q1) <= .01*max(abs(q1), abs(q2)):
        slope = 0.
    return float(2+slope)


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_convergence():
    """Tighter tolerances and a finer time grid must not move the peak."""
    for n, g_xi, gbar in [(33598, 0., .30612244897959184),
                          (545559478, .5387755102040817, .10204081632653061),
                          (33598, .9428571428571428, .20408163265306123),
                          (545559478, .9428571428571428, .20408163265306123)]:
        q, _ = finite_size_peak(n, g_xi, gbar)
        tight, _ = finite_size_peak(n, g_xi, gbar, 2e-12, 1e-13)
        finer, _ = finite_size_peak(n, g_xi, gbar, sampling=7997)
        assert abs(tight/q-1) < 1e-7 and abs(finer/q-1) < 1e-4, (n, g_xi, gbar)


def main():
    with (HERE/"peaks.csv").open() as f:
        source = list(csv.DictReader(f))
    groups, peaks = {}, []
    for row in source:
        n, g_xi, gbar = int(row["N"]), float(row["g_xi"]), float(row["gbar_gamma"])
        q, t = finite_size_peak(n, g_xi, gbar)
        r = dict(row, finite_size_mf_q_peak=q, finite_size_mf_tau_peak=t)
        peaks.append(r)
        groups.setdefault((row["cut"], g_xi, gbar), []).append(r)
    exponents = []
    for (cut, g_xi, gbar), rows in groups.items():
        rows.sort(key=lambda r: int(r["N"]))
        # The exponent uses the second-smallest and the largest size.
        a, b = rows[1], rows[-1]
        n1, n2 = int(a["N"]), int(b["N"])
        exponents.append(dict(
            cut=cut, g_xi=g_xi, gbar_gamma=gbar, N_low=n1, N_high=n2,
            mc_beta=exponent(float(a["mc_q_peak"]), float(b["mc_q_peak"]), n1, n2),
            leading_order_mf_beta=exponent(float(a["mf_q_peak"]), float(b["mf_q_peak"]), n1, n2),
            finite_size_mf_beta=exponent(a["finite_size_mf_q_peak"], b["finite_size_mf_q_peak"], n1, n2),
            finite_size_mf_beta_raw=exponent(a["finite_size_mf_q_peak"], b["finite_size_mf_q_peak"],
                                             n1, n2, plateau_rule=False)))
    check_convergence()
    write_csv(HERE/"meanfield_peaks.csv", peaks)
    write_csv(HERE/"exponents.csv", exponents)
    for cut in sorted({r["cut"] for r in exponents}):
        rows = [r for r in exponents if r["cut"] == cut]
        rms = {key: np.sqrt(np.mean([(r["mc_beta"]-r[key])**2 for r in rows]))
               for key in ("leading_order_mf_beta", "finite_size_mf_beta")}
        print(f"cut {cut}: {len(rows)} points, rms difference to tau-leaping "
              f"{rms['leading_order_mf_beta']:.4f} (leading order), "
              f"{rms['finite_size_mf_beta']:.4f} (finite size)")


if __name__ == "__main__":
    main()
