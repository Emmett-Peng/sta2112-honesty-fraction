"""Recompute the numbers quoted in the report that are not read directly from a saved table.

Every other number in the report is in a saved table:
  trees   -> code/trees_v3/analysis_v3/tables/T01, T03, T06, T07, T12
  forests -> code/forests_v4/analysis_v4/tables/T1, T2, T3, T5 (render_forest_figures.py writes identical copies)
This script reads only the saved summary CSVs (no simulation is re-run).

    python check_report_numbers.py        (needs pandas)
"""
import os, statistics as st, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def find(*cands):
    for c in cands:
        c = os.path.normpath(os.path.join(HERE, *c))
        if os.path.exists(c):
            return c
    sys.exit(f"not found: {cands[0]}")
TREES = find(("..", "trees_v3"), ("..", "..", "..", "claude", "causal_tree_sim_v3"))
FOREST = find(("..", "forests_v4"), ("..", "..", "..", "claude", "causal_tree_sim_v4"))

print("== Single trees (v3), Section 3.2: 24 main settings, default tree rule")
cov = pd.read_csv(os.path.join(TREES, "results", "main_summary", "summary_coverage.csv"))
cov = cov[cov.restriction == "main"]
for m in ["adaptive", "honest_q0.25", "honest_q0.50", "honest_q0.75"]:
    d = cov[cov.method == m]
    print(f"  {m:13s} leaf coverage {d.coverage_pw.min():.3f}-{d.coverage_pw.max():.3f} (mean {d.coverage_pw.mean():.3f}); "
          f"availability {d.availability_pw.min():.3f}-{d.availability_pw.max():.3f} (mean {d.availability_pw.mean():.3f}); "
          f"mean width {d.width_pw.mean():.3f}")

print("== Single trees (v3), Section 3.1: best honest (q = .25/.50/.75) vs adaptive by depth, |z| > 2")
err = pd.read_csv(os.path.join(TREES, "results", "depth_summary", "summary_errors.csv"))
for rule, g in err.groupby("restriction"):
    counts = {"honest": 0, "adaptive": 0, "tie": 0}
    for _, c in g.groupby("cell"):
        h = c[c.method.str.startswith("honest")]
        b = h.loc[h.mse.idxmin()]
        z = b.mse_diff_vs_adaptive / b.mse_diff_vs_adaptive_se
        counts["honest" if z < -2 else "adaptive" if z > 2 else "tie"] += 1
    print(f"  {rule}: {counts}")

print("== Forests (v4), Sections 3.2-3.3: coverage over the 72 core settings")
A = pd.read_csv(os.path.join(FOREST, "A_summary", "summary.csv"))
A = A[A.block == "A"]
for m in ["honest_f0.5", "honest_f0.9", "grf_tuned", "sel_argmin", "sel_smooth", "sel_1se_default", "sel_1se_large", "oracle"]:
    d = A[A.method == m]
    print(f"  {m:16s} median coverage {d.cover.median():.3f} (range {d.cover.min():.3f}-{d.cover.max():.3f}); "
          f"mean width {d.width.mean():.3f}")
T1 = pd.read_csv(os.path.join(FOREST, "analysis_v4", "tables", "T1_best_fraction_blockA.csv"), encoding="utf-8-sig")
print(f"  coverage < 0.90 at f = 0.5: {(T1['cover 0.5'] < 0.9).sum()} of 72; at MSE-optimal fraction: "
      f"{(T1['cover best'] < 0.9).sum()} of 72; median coverage at best fraction {T1['cover best'].median():.2f}")
print(f"  best fraction at grid edge (0.1 or 0.9): {T1['best fraction'].isin([0.1, 0.9]).sum()} of 72")

print("== Forests (v4), Section 3.3: observational block B (12 settings)")
B = pd.read_csv(os.path.join(FOREST, "B_summary", "summary.csv"))
for m in ["honest_f0.5", "sel_1se_large"]:
    d = B[B.method == m]
    print(f"  {m:14s} coverage {d.cover.min():.3f}-{d.cover.max():.3f}")
