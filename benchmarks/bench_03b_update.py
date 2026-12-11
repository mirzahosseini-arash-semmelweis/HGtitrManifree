"""Benchmark 3, v1.1.0 update (revision): corrected profile intervals and 100 NUTS datasets.

Updates results/bench03_intervals.csv produced by bench_03_uncertainty_coverage.py (v1.0.0 settings)
to the v1.1.0 settings without recomputing what did not change (identical seeds, identical datasets):
  * profile intervals are recomputed for all 200 datasets per condition with the corrected
    profile_ci (noise variances re-estimated at every profile point; unbounded and failed ends
    reported separately as status columns);
  * NUTS (responses integrated out, and NUTS + EIV in the stock-error conditions) is extended
    from datasets 0-29 to datasets 0-99;
  * the explicit-response NUTS rows (6 datasets, run for sampling efficiency only) are kept and
    flagged efficiency_only; they are not part of the coverage comparison.
Coverage is summarised with Wilson 95 % intervals, and interval widths are compared with the Wald
interval on the same datasets (paired ratios).
Running bench_03_uncertainty_coverage.py from scratch with v1.1.0 gives the same result.
Outputs: results/bench03_intervals.csv, results/bench03_coverage.csv, results/bench03_paired.csv
"""
from __future__ import annotations

import os
import sys
import time
import warnings

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import RESULTS, simulate
from hgtitr import Experiment, fit, profile_ci

SCEN = [("S1_1to1", 0.0), ("S4_1to2", 0.0), ("S5_tight_1to1", 0.0), ("S1_1to1", 0.03), ("S4_1to2", 0.03)]
N_CHEAP, N_NUTS_OLD, N_NUTS = 200, 30, 100
F_SD = np.log10(1.03)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def one(scen, conc_sd, rep, do_nuts):
    warnings.filterwarnings("ignore")
    from hgtitr.bayes import diagnostics, sample_posterior
    rng = np.random.default_rng(50_000 + rep + int(conc_sd * 1e4))
    m, HT, GT, Vc, Y, truth, f = simulate(scen, rng, conc_error_sd=conc_sd)
    label = scen + ("+conc3%" if conc_sd > 0 else "")
    rows = []
    r = fit(m, Experiment(HT, GT, Y), start=truth + 0.1)
    t0 = time.perf_counter()
    pr = [profile_ci(r, j) for j in range(m.n_complex)]
    secs = time.perf_counter() - t0
    for j, s in enumerate(m.species):
        lo, hi = pr[j].lo, pr[j].hi
        rows.append(dict(scenario=label, rep=rep, method="profile", species=s, true=truth[j], lo=lo, hi=hi,
                         covered=bool(lo <= truth[j] <= hi), width=hi - lo, seconds=secs,
                         status_lo=pr[j].status[0], status_hi=pr[j].status[1]))
    if do_nuts:
        treats = [("marginal", r)]
        if conc_sd > 0:
            treats.append(("eiv", fit(m, Experiment(HT, GT, Y, titrant_factor_sd=F_SD), start=truth + 0.1)))
        for treat, res in treats:
            po = sample_posterior(res, treat, num_warmup=500, num_samples=500, num_chains=2, seed=rep)
            lo, hi = po.interval("logbeta")
            dg = diagnostics(po)
            for j, s in enumerate(m.species):
                rows.append(dict(scenario=label, rep=rep, method=f"nuts_{treat}", species=s, true=truth[j], lo=lo[j],
                                 hi=hi[j], covered=bool(lo[j] <= truth[j] <= hi[j]), width=hi[j] - lo[j],
                                 seconds=po.seconds, r_hat=dg["r_hat"][j], ess=dg["n_eff"][j],
                                 ess_per_s=dg["ess_per_s"][j], divergences=dg["divergences"]))
        import jax
        jax.clear_caches()   # every dataset compiles its own model; free the compiled code (memory)
    return rows


def aggregate(df):
    out = []
    for (scen, sp, meth), g in df.groupby(["scenario", "species", "method"]):
        k, n = int(g.covered.sum()), len(g)
        lo, hi = wilson(k, n)
        d = dict(scenario=scen, species=sp, method=meth, n=n, coverage=k / n, wilson_lo=lo, wilson_hi=hi,
                 efficiency_only=meth == "nuts_explicit",
                 median_width=float(np.nanmedian(np.where(np.isfinite(g.width), g.width, np.nan))),
                 median_seconds=float(g.seconds.median()))
        if "status_lo" in g:
            st = pd.concat([g.status_lo, g.status_hi]).dropna()
            d.update(n_unbounded=int((st == "unbounded").sum()), n_failed=int((st == "failed").sum()))
        if "ess_per_s" in g and g.ess_per_s.notna().any():
            d.update(median_ess_per_s=float(g.ess_per_s.median()), max_r_hat=float(g.r_hat.max()),
                     total_divergences=float(g.divergences.fillna(0).sum()) if "divergences" in g else np.nan)
        out.append(d)
    return pd.DataFrame(out)


def paired(df):
    """Width ratio to the Wald interval on the same datasets (median and IQR) and coverage difference."""
    w = df[df.method == "wald"].set_index(["scenario", "species", "rep"])
    rows = []
    for (scen, sp, meth), g in df[~df.method.isin(["wald", "nuts_explicit"])].groupby(["scenario", "species", "method"]):
        g = g.set_index(["scenario", "species", "rep"])
        idx = g.index.intersection(w.index)
        ratio = (g.loc[idx, "width"] / w.loc[idx, "width"]).replace([np.inf, -np.inf], np.nan)
        disc = (g.loc[idx, "covered"].astype(int) - w.loc[idx, "covered"].astype(int))
        rows.append(dict(scenario=scen, species=sp, method=meth, n_pairs=len(idx), width_ratio_median=ratio.median(),
                         width_ratio_q25=ratio.quantile(0.25), width_ratio_q75=ratio.quantile(0.75),
                         covered_only_by_method=int((disc > 0).sum()), covered_only_by_wald=int((disc < 0).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    old = pd.read_csv(os.path.join(RESULTS, "bench03_intervals.csv"))
    jobs = [(s, c, rep, N_NUTS_OLD <= rep < N_NUTS) for s, c in SCEN for rep in range(N_CHEAP)]
    parts = os.path.join(RESULTS, "bench03b_parts")
    os.makedirs(parts, exist_ok=True)
    block = 40
    # optional split over independent processes: SHARD=i/n runs blocks with index % n == i
    shard, nshard = map(int, os.environ.get("SHARD", "0/1").split("/"))
    # optional MAX_BLOCKS=k: stop after k blocks (run blocks in fresh processes to bound memory)
    max_blocks, done = int(os.environ.get("MAX_BLOCKS", 10**6)), 0
    for b in range(0, len(jobs), block):
        fn = os.path.join(parts, f"part_{b // block:04d}.csv")
        if os.path.exists(fn) or (b // block) % nshard != shard:
            continue
        if done >= max_blocks:
            sys.exit(0)
        done += 1
        out = Parallel(n_jobs=int(os.environ.get("N_JOBS", 2)))(delayed(one)(*j) for j in jobs[b:b + block])
        pd.DataFrame([x for r in out for x in r]).to_csv(fn, index=False)
        print(f"block {b // block} done", flush=True)
    import glob
    if len(glob.glob(os.path.join(parts, "part_*.csv"))) < -(-len(jobs) // block):
        print("some blocks are still missing (other shards running); not aggregating yet")
        sys.exit(0)
    new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts, "part_*.csv")))], ignore_index=True)
    # keep the v1.0.0 rows that were not recomputed (idempotent: rows present in the parts are replaced)
    key = ["scenario", "method", "species", "rep"]
    keep = old[old.method != "profile"].merge(new[key].drop_duplicates(), on=key, how="left", indicator=True)
    keep = keep[keep["_merge"] == "left_only"].drop(columns="_merge")
    df = pd.concat([keep, new], ignore_index=True).sort_values(["scenario", "method", "rep", "species"])
    df.to_csv(os.path.join(RESULTS, "bench03_intervals.csv"), index=False)
    cov = aggregate(df)
    cov.to_csv(os.path.join(RESULTS, "bench03_coverage.csv"), index=False)
    paired(df).to_csv(os.path.join(RESULTS, "bench03_paired.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(cov.round(3))
