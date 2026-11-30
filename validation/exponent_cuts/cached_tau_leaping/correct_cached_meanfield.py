"""Recompute finite-size MF for the four existing matched-size exponent cuts.

Usage: python correct_cached_meanfield.py [--input MATCHED_SIZE_PEAKS.csv]
The input is the exported cache, not a notebook. No stochastic data are altered.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def corrected_peak(n, gx, gb, rtol=2e-10, atol=1e-11, sampling=2000):
    ln = np.log(float(n))
    loss = gb / ln

    def rhs(t, y):
        logq, m = y
        return (2*m-gx-loss-2/n + gx*(m+.5)*np.exp(-ln-logq),
                -np.exp(logq)-loss*(m+.5))

    sol = solve_ivp(rhs, (0., 8*ln), (-ln, .5), method="DOP853",
                    rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    times = np.linspace(0., 8*ln, sampling)
    values = np.exp(sol.sol(times)[0])
    k = np.argmax(values)
    assert np.isfinite(values).all() and np.min(values) > 0
    assert k < .8*len(times), (n, gx, gb, k)
    return float(values[k]), float(times[k])


def beta(q1, q2, n1, n2, legacy_rule=True):
    slope = np.log(q2/q1)/np.log(n2/n1)
    if legacy_rule and abs(q2-q1) <= .01*max(abs(q1), abs(q2)):
        slope = 0.
    return float(2+slope)


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(input_path, output):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    source = list(csv.DictReader(input_path.open()))
    groups, peaks = {}, []
    for row in source:
        n, gx, gb = int(row["N"]), float(row["g_xi"]), float(row["gbar_gamma"])
        q, t = corrected_peak(n, gx, gb)
        r = dict(row, corrected_mf_q_peak=q, corrected_mf_tau_peak=t)
        peaks.append(r)
        groups.setdefault((row["panel"], gx, gb), []).append(r)
    exponents = []
    for (panel, gx, gb), rows in groups.items():
        rows.sort(key=lambda r: int(r["N"]))
        # Reproduce the original notebook's omission of the smallest size.
        a, b = rows[1], rows[-1]
        n1, n2 = int(a["N"]), int(b["N"])
        mc = beta(float(a["mc_q_peak"]), float(b["mc_q_peak"]), n1, n2)
        old = beta(float(a["mf_q_peak"]), float(b["mf_q_peak"]), n1, n2)
        new = beta(a["corrected_mf_q_peak"], b["corrected_mf_q_peak"], n1, n2)
        exponents.append(dict(panel=panel, g_xi=gx, gbar_gamma=gb,
            N_low=n1, N_high=n2, mc_beta=mc, original_mf_beta=old,
            corrected_mf_beta=new, corrected_mf_beta_raw=beta(
                a["corrected_mf_q_peak"], b["corrected_mf_q_peak"], n1, n2, False),
            mc_minus_original_mf=mc-old, mc_minus_corrected_mf=mc-new))
    checks = []
    for n, gx, gb in [(33598, 0., .30612244897959184),
                     (545559478, .5387755102040817, .10204081632653061),
                     (33598, .9428571428571428, .20408163265306123),
                     (545559478, .9428571428571428, .20408163265306123)]:
        q, _ = corrected_peak(n, gx, gb)
        tight, _ = corrected_peak(n, gx, gb, 2e-12, 1e-13)
        finer, _ = corrected_peak(n, gx, gb, sampling=7997)
        assert abs(tight/q-1) < 1e-7
        checks.append(dict(N=n, g_xi=gx, gbar_gamma=gb,
                           tolerance_relative_change=tight/q-1,
                           finer_grid_relative_change=finer/q-1))
    stats = []
    for panel in "abcd":
        rows = [r for r in exponents if r["panel"] == panel]
        old = np.array([r["mc_minus_original_mf"] for r in rows])
        new = np.array([r["mc_minus_corrected_mf"] for r in rows])
        stats.append(dict(panel=panel, points=len(rows),
            original_rms=float(np.sqrt(np.mean(old**2))),
            corrected_rms=float(np.sqrt(np.mean(new**2))),
            original_max_abs=float(np.max(abs(old))),
            corrected_max_abs=float(np.max(abs(new)))))
    metadata = dict(input=str(input_path.resolve()),
        input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        equations="q'=(2m-g_xi-g_gamma-2/N)q+g_xi*(m+1/2)/N; m'=-q-g_gamma*(m+1/2)",
        initial="q=1/N, m=1/2", time_window="0 to 8 ln N; 2000 samples",
        estimator="Original endpoint estimator over N=33598 to 545559478, including 1% constant-q rule; raw corrected slope also saved",
        monte_carlo="Unchanged legacy 500-trajectory cache, epsilon_tau=0.03; no sampling uncertainty available",
        normalization="Raw C=I/Gamma exponents; no amplitude adjustment",
        checks=checks, cut_statistics=stats, elapsed_seconds=time.perf_counter()-start)
    write_csv(output/"corrected_cached_peaks.csv", peaks)
    write_csv(output/"corrected_cached_exponents.csv", exponents)
    (output/"corrected_cached_provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"matched_size_peaks.csv")
    parser.add_argument("--output", type=Path, default=HERE/"recomputed")
    args = parser.parse_args()
    main(args.input, args.output)
