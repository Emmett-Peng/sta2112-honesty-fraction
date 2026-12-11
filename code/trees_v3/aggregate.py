#!/usr/bin/env python
"""
Combine the per-task files of a study into summary CSVs (with Monte Carlo SEs).

    python aggregate.py --study core [--out results] [--reps R]

Writes  <out>/<study>_summary/ :
    reps_all.csv.gz            all replicate-level rows (merged)
    summary_errors.csv         CATE MSE (+ paired diff vs adaptive, + approximation/estimation
                               decomposition), |err| p95/p99/max, leaves
    summary_bias_var.csv       repeated-sample squared bias / variance at the selected points
    summary_root.csv           root-split recovery rate
    summary_coverage.csv       leaf-interval coverage / availability / width
    summary_by_leafcount.csv   MSE by realised number of leaves (matched-leaf-count comparison)

Replicates are the units of uncertainty:  SE = sd(replicate values) / sqrt(#replicates).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

import config as cfg
import sim_lib

CELL_COLS = ["cell", "effect", "delta", "sigma", "n", "p_noise", "restriction"]
GROUP = CELL_COLS + ["method"]


def se(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def load(study: str, out: str, kind: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(out, study, f"task_*.{kind}.csv.gz")))
    if not files:
        sys.exit(f"no '{kind}' files found in {os.path.join(out, study)}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, choices=sorted(cfg.STUDIES))
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "results"))
    ap.add_argument("--reps", type=int, default=None, help="expected replicates/cell (if overridden)")
    ap.add_argument("--reps-per-task", type=int, default=int(os.environ.get("REPS_PER_TASK", cfg.REPS_PER_TASK)))
    a = ap.parse_args()

    # ---- completeness check ---------------------------------------------------
    n_expected = len(cfg.build_tasks(a.study, a.reps, a.reps_per_task))
    n_found = len(glob.glob(os.path.join(a.out, a.study, "task_*.reps.csv.gz")))
    if n_found < n_expected:
        print(f"WARNING: only {n_found}/{n_expected} tasks have finished; "
              f"summaries are PARTIAL. Resubmit the array (finished tasks are skipped).")

    reps = load(a.study, a.out, "reps")
    leaves = load(a.study, a.out, "leaves")
    points = load(a.study, a.out, "points")
    dup = reps.duplicated(["cell", "rep", "method"]).sum()
    if dup:
        print(f"WARNING: {dup} duplicated (cell, rep, method) rows -- dropping duplicates "
              f"(did --reps-per-task change between runs?)")
        reps = reps.drop_duplicates(["cell", "rep", "method"])
        leaves = leaves.drop_duplicates(["cell", "rep", "method", "node"])
        points = points.drop_duplicates(["cell", "rep", "method"])

    outdir = os.path.join(a.out, f"{a.study}_summary")
    os.makedirs(outdir, exist_ok=True)
    reps.to_csv(os.path.join(outdir, "reps_all.csv.gz"), index=False, compression="gzip")

    # ---- 1. CATE error summaries (+ paired difference vs adaptive) ---------------
    base = reps.loc[reps.method == cfg.PROC_ADAPTIVE, CELL_COLS + ["rep", "mse"]] \
               .rename(columns={"mse": "mse_adaptive"})
    r2 = reps.merge(base, on=CELL_COLS + ["rep"], how="left")
    r2["mse_diff_vs_adaptive"] = r2["mse"] - r2["mse_adaptive"]
    rows = []
    for key, g in r2.groupby(GROUP, sort=False):
        d = dict(zip(GROUP, key))
        d.update(
            n_reps=len(g),
            mse=g.mse.mean(), mse_se=se(g.mse),
            mse_diff_vs_adaptive=g.mse_diff_vs_adaptive.mean(),
            mse_diff_vs_adaptive_se=se(g.mse_diff_vs_adaptive),
            # v2: MSE = approximation error (partition) + estimation error (leaf means)
            mse_approx=g.mse_approx.mean(), mse_approx_se=se(g.mse_approx),
            mse_est=g.mse_est.mean(), mse_est_se=se(g.mse_est),
            abs_err_p95=g.abs_err_p95.mean(), abs_err_p99=g.abs_err_p99.mean(),
            abs_err_max_mean=g.abs_err_max.mean(), abs_err_max_worst=g.abs_err_max.max(),
            n_leaves=g.n_leaves.mean(), n_leaves_avail=g.n_avail.mean(),
            n_fallback_leaves=g.n_fallback.mean(),
        )
        rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "summary_errors.csv"), index=False)

    # ---- 2. Repeated-sample squared bias and variance at selected points -----------
    pt_cols = [c for c in points.columns if c.startswith("pt")]
    rows = []
    for key, g in points.groupby(GROUP, sort=False):
        d0 = dict(zip(GROUP, key))
        for k, c in enumerate(pt_cols):
            x = g[c].to_numpy()
            Xpt = np.full((1, 2 + int(d0["p_noise"])), 0.5)
            Xpt[0, :2] = cfg.SELECTED_POINTS[k]
            tau0 = float(sim_lib.tau_fun(Xpt, d0["effect"], d0["delta"])[0])
            R = len(x)
            bias = x.mean() - tau0
            var = x.var(ddof=1) if R > 1 else np.nan
            rows.append(dict(**d0, point=k, x1=cfg.SELECTED_POINTS[k][0],
                             x2=cfg.SELECTED_POINTS[k][1], tau_true=tau0, n_reps=R,
                             mean_est=x.mean(), bias=bias, bias_sq=bias ** 2,
                             variance=var, mse_point=bias ** 2 + var * (R - 1) / R))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "summary_bias_var.csv"), index=False)

    # ---- 3. Root-split recovery (non-null scenarios, splitting procedures) ---------
    rr = reps[(reps.delta > 0) & reps.root_recovered.notna()]
    rows = []
    for key, g in rr.groupby(GROUP, sort=False):
        p_hat = g.root_recovered.mean()
        rows.append(dict(zip(GROUP, key), n_reps=len(g), recovery_rate=p_hat,
                         recovery_se=float(np.sqrt(p_hat * (1 - p_hat) / len(g))),
                         frac_no_root_split=float((g.root_feature < 0).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "summary_root.csv"), index=False)

    # ---- 4. Leaf-interval coverage ----------------------------------------------------
    lv = leaves.copy()
    lv["m_av"] = lv.mass * lv.avail
    lv["m_av_cov"] = lv.mass * lv.avail * lv.cover.fillna(0.0)
    lv["m_av_w"] = lv.mass * lv.avail * lv.width.fillna(0.0)
    lv["av_cov"] = lv.avail * lv.cover.fillna(0.0)
    per_rep = lv.groupby(GROUP + ["rep"], sort=False).agg(
        avail_mass=("m_av", "sum"), cov_mass=("m_av_cov", "sum"), w_mass=("m_av_w", "sum"),
        n_leaf=("avail", "size"), n_av=("avail", "sum"), n_cov=("av_cov", "sum")).reset_index()
    # population-weighted coverage conditional on availability (primary H2 measure)
    per_rep["cov_pw_given_avail"] = np.where(per_rep.avail_mass > 0,
                                             per_rep.cov_mass / per_rep.avail_mass.replace(0, np.nan), np.nan)
    per_rep["width_pw"] = np.where(per_rep.avail_mass > 0,
                                   per_rep.w_mass / per_rep.avail_mass.replace(0, np.nan), np.nan)
    per_rep["cov_unweighted_given_avail"] = np.where(per_rep.n_av > 0, per_rep.n_cov / per_rep.n_av.replace(0, np.nan), np.nan)
    per_rep["leaf_availability"] = per_rep.n_av / per_rep.n_leaf
    # v2: coverage of the individual effect tau(x) (not the leaf average tau_L) by the
    # interval of x's leaf, computed on the test draws in run_replicate
    per_rep = per_rep.merge(reps[GROUP + ["rep", "pointwise_cov"]], on=GROUP + ["rep"], how="left")
    rows = []
    for key, g in per_rep.groupby(GROUP, sort=False):
        d = dict(zip(GROUP, key))
        d.update(
            n_reps=len(g),
            n_reps_any_avail=int((g.avail_mass > 0).sum()),
            coverage_pw=g.cov_pw_given_avail.mean(), coverage_pw_se=se(g.cov_pw_given_avail),
            coverage_unweighted=g.cov_unweighted_given_avail.mean(),
            availability_pw=g.avail_mass.mean(), availability_pw_se=se(g.avail_mass),
            availability_leaf=g.leaf_availability.mean(),
            coverage_unavail_as_miss=g.cov_mass.mean(),      # secondary measure
            coverage_unavail_as_miss_se=se(g.cov_mass),
            width_pw=g.width_pw.mean(), width_pw_se=se(g.width_pw),
            coverage_pointwise_tau=g.pointwise_cov.mean(), coverage_pointwise_tau_se=se(g.pointwise_cov),
        )
        rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "summary_coverage.csv"), index=False)

    # ---- 5. MSE by realised leaf count (for matched-leaf-count comparisons) ----------
    bl = reps.groupby(GROUP + ["n_leaves"], sort=False).agg(
        n_reps=("mse", "size"), mse=("mse", "mean")).reset_index()
    bl.to_csv(os.path.join(outdir, "summary_by_leafcount.csv"), index=False)

    print(f"wrote summaries to {outdir}  ({reps.groupby('cell').rep.nunique().min()}"
          f"-{reps.groupby('cell').rep.nunique().max()} replicates per cell)")


if __name__ == "__main__":
    main()
