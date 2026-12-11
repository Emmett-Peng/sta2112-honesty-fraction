#!/usr/bin/env python
"""
v3 analysis: every figure and table of the final report, from the v3 studies.

    python analyze_v3.py                                   # results/ -> analysis_v3/
    python analyze_v3.py --results results --out analysis_v3
    python analyze_v3.py --only main snr                   # skip studies that are not ready

Reads   <results>/<study>_summary/summary_*.csv  for  main, snr, h3, depth, ext_n500, ext_n2000, ext_noise
Writes  <out>/figures/figNN_*.png|pdf  (PNG for slides, PDF for LaTeX)
        <out>/tables/TNN_*.csv  and  <out>/tables_v3.md

Figures                                                        study
  01 ΔMSE honest(q) − adaptive vs q, every shape x scenario      main
  02 MSE = approximation + estimation error                      main
  03 coverage of τ_L and of τ(x) vs q, availability              main
  04 null scenarios (δ = 0): MSE and coverage vs q               main
  05 squared bias / variance at interior vs boundary points      main
  06 root-split recovery vs q (tree-shaped truths only)          main
  07 ΔMSE vs signal-to-noise ratio, q = .25/.50/.75 and best q   snr
  08 heat map MSE(honest q)/MSE(adaptive) over (SNR, q)          snr
  09 H3: 99th-percentile error over the 3x3 restriction grid     h3
  10 H3: MSE decomposition over the restriction grid             h3
  11 MSE vs maximum tree depth                                   depth
  12 approximation / estimation error vs depth                   depth
  13 extensions: n = 500/1000/2000 and 5 noise covariates        ext_*
Error bars / bands are 95% Monte-Carlo intervals (1.96 x SE over replicates); paired
differences use the per-replicate difference.  "Clear" = |paired z| > 2 (descriptive).
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

import config as cfg
from plot_style import (SURF, INK2, MUTED, STYLE, setup_style, save, md_table, proc_handles)

HERE = os.path.dirname(os.path.abspath(__file__))

EFF = ["threshold", "interaction", "smooth_step", "linear", "smooth_interaction"]
EFF_LABEL = {"threshold": "Threshold (tree)", "interaction": "Interaction (tree)",
             "smooth_step": "Smooth step", "linear": "Linear",
             "smooth_interaction": "Smooth interaction (W&A)"}
EFF_STYLE = {"threshold": ("#3b5bdb", "o", "-"), "interaction": ("#0ca678", "s", "-"),
             "smooth_step": ("#e8590c", "^", "--"), "linear": ("#c2255c", "D", "--"),
             "smooth_interaction": ("#7048e8", "v", "--")}
NONNULL = [(0.5, 2.0), (1.5, 2.0), (0.5, 0.5), (1.5, 0.5)]            # ordered by SNR
ADAPT, NOSPLIT = cfg.PROC_ADAPTIVE, cfg.PROC_NOSPLIT
Q4 = cfg.PROCS_NO_NOSPLIT                                              # adaptive + q .25/.50/.75
HON3 = Q4[1:]
C_ADAPT, C_HON, C_APPROX, C_EST = STYLE[ADAPT]["color"], "#eb6834", "#8a5cf6", "#eb6834"
PCT = FuncFormatter(lambda v, _: f"{v:.0%}")


# ---------------------------------------------------------------- helpers ---
def qof(m: str) -> float:
    return float(m.split("_q")[1]) if m.startswith("honest_q") else np.nan


def snr(d, s):
    return d * d / (s * s)


def scen_title(d, s):
    return f"δ={d:g}, σ={s:g}  (SNR {snr(d, s):.2g})"


def load(results, study, kind):
    p = os.path.join(results, f"{study}_summary", f"summary_{kind}.csv")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}")
    df = pd.read_csv(p)
    if "method" in df:
        df["q"] = df.method.map(qof)
    if "restriction" in df:
        rr = df.restriction.map(cfg.RESTRICTIONS)
        df["max_depth"] = rr.map(lambda r: r["max_depth"])
        df["min_per_arm"] = rr.map(lambda r: r["min_per_arm"])
        df["min_frac"] = rr.map(lambda r: r["min_frac"])
    return df


def eff_handles(effs):
    return [Line2D([], [], color=EFF_STYLE[e][0], marker=EFF_STYLE[e][1], ls=EFF_STYLE[e][2], lw=1.6, ms=5,
                   label=EFF_LABEL[e]) for e in effs]


def grid(nr, nc, w=3.2, h=2.35, **kw):
    fig, axes = plt.subplots(nr, nc, figsize=(w * nc + .4, h * nr + .7), squeeze=False, **kw)
    return fig, axes


def top_legend(fig, handles, ncol, y=1.0):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y), ncol=ncol)


def present(E, effs=EFF):
    s = set(E.effect)
    return [e for e in effs if e in s]


class Tables:
    def __init__(self, d):
        self.dir, self.md = d, []

    def add(self, name, title, df, note=""):
        df.to_csv(os.path.join(self.dir, f"{name}.csv"), index=False, encoding="utf-8-sig")   # BOM: Excel shows δ, σ
        self.md.append(f"## {name}: {title}\n\n" + (note + "\n\n" if note else "") + md_table(df) + "\n")
        print("  table:", name)

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# v3 result tables\n\nAuto-generated by `analyze_v3.py`. Averages over scenarios are "
                    "plain means of the per-scenario values. 'Clear' = |paired z| > 2.\n\n" + "\n".join(self.md))


# ================================================================ MAIN study ==
def fig01_qcurve(E, figdir):
    effs = present(E)
    fig, axes = grid(len(effs), 4, sharex=True)
    for i, eff in enumerate(effs):
        for j, (d, s) in enumerate(NONNULL):
            ax = axes[i, j]
            g = E[(E.effect == eff) & (E.delta == d) & (E.sigma == s) & E.q.notna()].sort_values("q")
            lo = g.mse_diff_vs_adaptive - 1.96 * g.mse_diff_vs_adaptive_se
            hi = g.mse_diff_vs_adaptive + 1.96 * g.mse_diff_vs_adaptive_se
            ax.fill_between(g.q, lo, hi, color=C_HON, alpha=.18, lw=0)
            ax.plot(g.q, g.mse_diff_vs_adaptive, color=C_HON, marker="o", ms=3.5, lw=1.6)
            ax.axhline(0, color=C_ADAPT, lw=1.2)
            b = g.loc[g.mse.idxmin()]
            ax.plot([b.q], [b.mse_diff_vs_adaptive], marker="*", ms=11, color=INK2, zorder=5)
            if i == 0:
                ax.set_title(scen_title(d, s), fontsize=9.5)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nΔMSE vs adaptive", fontsize=9)
            if i == len(effs) - 1:
                ax.set_xlabel("split fraction q")
    top_legend(fig, [Line2D([], [], color=C_HON, marker="o", ms=4, label="honest(q) − adaptive  (95% MC band)"),
                     Line2D([], [], color=C_ADAPT, label="adaptive (= 0)"),
                     Line2D([], [], color=INK2, marker="*", ls="none", ms=10, label="MSE-optimal q")], 3)
    fig.text(.01, 1.0, "Below 0 = honest has lower CATE MSE", color=MUTED, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, .965))
    save(fig, figdir, "fig01_mse_vs_q")


def fig02_decomp(E, figdir, qs=(0.10, 0.25, 0.50, 0.75, 0.90)):
    methods = [ADAPT] + [cfg.honest_name(q) for q in qs]
    labels = ["adapt."] + [f"{q:g}" for q in qs]
    effs = present(E)
    fig, axes = grid(len(effs), 4)
    for i, eff in enumerate(effs):
        for j, (d, s) in enumerate(NONNULL):
            ax = axes[i, j]
            g = E[(E.effect == eff) & (E.delta == d) & (E.sigma == s)].set_index("method").reindex(methods)
            x = np.arange(len(methods))
            ax.bar(x, g.mse_approx, color=C_APPROX, width=.7)
            ax.bar(x, g.mse_est, bottom=g.mse_approx, color=C_EST, width=.7, alpha=.85)
            ax.set_xticks(x, labels if i == len(effs) - 1 else [""] * len(x), fontsize=8)
            if i == 0:
                ax.set_title(scen_title(d, s), fontsize=9.5)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nCATE MSE", fontsize=9)
            if i == len(effs) - 1:
                ax.set_xlabel("method (honest: q)")
    top_legend(fig, [Patch(color=C_APPROX, label="approximation error  E[(τ_L(X) − τ(X))²]"),
                     Patch(color=C_EST, alpha=.85, label="estimation error  E[(τ̂_L(X) − τ_L(X))²]")], 2)
    fig.tight_layout(rect=(0, 0, 1, .965))
    save(fig, figdir, "fig02_mse_decomposition")


def fig03_coverage(C, figdir):
    effs = present(C)
    Cn = C[C.delta > 0]
    fig, axes = plt.subplots(2, len(effs), figsize=(3 * len(effs), 5.4), sharey="row", squeeze=False)
    for j, eff in enumerate(effs):
        g = Cn[Cn.effect == eff].groupby("method")[["coverage_pw", "coverage_pointwise_tau", "availability_pw"]].mean()
        h = g[g.index.str.startswith("honest_q")].copy()
        h["q"] = h.index.map(qof); h = h.sort_values("q")
        ax = axes[0, j]
        ax.axhline(.95, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.plot(h.q, h.coverage_pw, color=C_HON, marker="o", ms=3.5)
        ax.plot(h.q, h.coverage_pointwise_tau, color=C_HON, marker="o", ms=3.5, ls="--", mfc=SURF)
        ax.axhline(g.loc[ADAPT, "coverage_pw"], color=C_ADAPT, lw=1.2)
        ax.axhline(g.loc[ADAPT, "coverage_pointwise_tau"], color=C_ADAPT, lw=1.2, ls="--")
        ax.set_title(EFF_LABEL[eff], fontsize=9.5); ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(PCT)
        ax2 = axes[1, j]
        ax2.plot(h.q, h.availability_pw, color=C_HON, marker="s", ms=3.5)
        ax2.set_ylim(0, 1.02); ax2.set_xlabel("split fraction q"); ax2.yaxis.set_major_formatter(PCT)
    axes[0, 0].set_ylabel("coverage given available\n(mean over δ>0 scenarios)")
    axes[1, 0].set_ylabel("population share with\nan available interval")
    top_legend(fig, [Line2D([], [], color=C_HON, marker="o", label="honest(q): covers leaf target τ_L"),
                     Line2D([], [], color=C_HON, marker="o", mfc=SURF, ls="--", label="honest(q): covers individual τ(x)"),
                     Line2D([], [], color=C_ADAPT, label="adaptive (solid τ_L, dashed τ(x))"),
                     Line2D([], [], color=INK2, ls=(0, (4, 3)), label="nominal 95%")], 4, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, figdir, "fig03_coverage_vs_q")


def fig04_null(E, C, figdir):
    """delta = 0: tau == 0 everywhere. Two independent data streams (threshold / interaction
    labels) per sigma; they have the same truth, so they are averaged."""
    E0, C0 = E[E.delta == 0], C[C.delta == 0]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True)
    for j, s in enumerate((0.5, 2.0)):
        e = E0[E0.sigma == s].groupby("method")[["mse", "q"]].mean()
        c = C0[C0.sigma == s].groupby("method")[["coverage_pw", "q"]].mean()
        h = e[e.q.notna()].sort_values("q"); hc = c[c.q.notna()].sort_values("q")
        ax = axes[0, j]
        ax.plot(h.q, h.mse, color=C_HON, marker="o", ms=4, label="honest(q)")
        ax.axhline(e.loc[ADAPT, "mse"], color=C_ADAPT, lw=1.4, label="adaptive")
        ax.axhline(e.loc[NOSPLIT, "mse"], color=MUTED, lw=1.4, ls="--", label="no split")
        ax.set_yscale("log"); ax.set_title(f"No heterogeneity (δ = 0), σ = {s:g}", fontsize=10)
        ax2 = axes[1, j]
        ax2.axhline(.95, color=INK2, lw=1, ls=(0, (4, 3)))
        ax2.plot(hc.q, hc.coverage_pw, color=C_HON, marker="o", ms=4)
        ax2.axhline(c.loc[ADAPT, "coverage_pw"], color=C_ADAPT, lw=1.4)
        ax2.axhline(c.loc[NOSPLIT, "coverage_pw"], color=MUTED, lw=1.4, ls="--")
        ax2.set_ylim(.5, 1.0); ax2.yaxis.set_major_formatter(PCT); ax2.set_xlabel("split fraction q")
    axes[0, 0].set_ylabel("CATE MSE (log scale)"); axes[1, 0].set_ylabel("coverage given available")
    top_legend(fig, [Line2D([], [], color=C_HON, marker="o", label="honest(q)"),
                     Line2D([], [], color=C_ADAPT, label="adaptive"),
                     Line2D([], [], color=MUTED, ls="--", label="no split"),
                     Line2D([], [], color=INK2, ls=(0, (4, 3)), label="nominal 95%")], 4, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, figdir, "fig04_null_scenarios")


def fig05_bias_var(B, figdir):
    B = B.copy(); B["grp"] = np.where(B.point < 4, "interior", "boundary")
    G = B.groupby(["effect", "delta", "sigma", "method", "grp"])[["bias_sq", "variance"]].mean()
    effs = present(B)
    fig, axes = grid(len(effs), 2, w=4.6, h=2.3)
    for i, eff in enumerate(effs):
        for j, s in enumerate((0.5, 2.0)):
            ax = axes[i, j]
            for gi, grp in enumerate(["interior", "boundary"]):
                for k, m in enumerate(Q4):
                    x = gi + (k - 1.5) * .2
                    bsq, var = G.loc[(eff, 1.5, s, m, grp)]
                    col = STYLE[m]["color"]
                    ax.bar(x, bsq, .17, color=col, edgecolor=SURF, hatch="////", zorder=3)
                    ax.bar(x, var, .17, bottom=bsq, color=col, edgecolor=SURF, zorder=3)
            ax.set_xticks([0, 1], ["interior points", "points beside 0.5"] if i == len(effs) - 1 else ["", ""])
            ax.set_xlim(-.55, 1.55)
            if i == 0:
                ax.set_title(f"δ = 1.5, σ = {s:g}", fontsize=10)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nbias² + variance", fontsize=9)
    top_legend(fig, [Patch(color=STYLE[m]["color"], label=STYLE[m]["label"]) for m in Q4] +
               [Patch(facecolor="#dcdad3", edgecolor=INK2, hatch="////", label="squared bias (hatched)"),
                Patch(facecolor="#dcdad3", edgecolor=INK2, label="variance (solid)")], 3, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, figdir, "fig05_bias_variance")


def fig06_root(R, figdir):
    R = R[R.effect.isin(cfg.STEP_EFFECTS)]
    effs = present(R, list(cfg.STEP_EFFECTS))
    fig, axes = grid(len(effs), 4, sharey=True, sharex=True)
    for i, eff in enumerate(effs):
        for j, (d, s) in enumerate(NONNULL):
            ax = axes[i, j]
            g = R[(R.effect == eff) & (R.delta == d) & (R.sigma == s)]
            h = g[g.q.notna()].sort_values("q")
            ax.fill_between(h.q, h.recovery_rate - 1.96 * h.recovery_se, h.recovery_rate + 1.96 * h.recovery_se,
                            color=C_HON, alpha=.18, lw=0)
            ax.plot(h.q, h.recovery_rate, color=C_HON, marker="o", ms=3.5)
            ax.axhline(g[g.method == ADAPT].recovery_rate.iloc[0], color=C_ADAPT, lw=1.3)
            ax.set_ylim(0, 1.03); ax.yaxis.set_major_formatter(PCT)
            if i == 0:
                ax.set_title(scen_title(d, s), fontsize=9.5)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nroot split recovered", fontsize=9)
            if i == len(effs) - 1:
                ax.set_xlabel("split fraction q")
    top_legend(fig, [Line2D([], [], color=C_HON, marker="o", label="honest(q)"),
                     Line2D([], [], color=C_ADAPT, label="adaptive")], 2)
    fig.text(.01, 1.0, "Root split = X1 with |cut − 0.5| ≤ 0.05 (only defined when the truth is a tree)",
             color=MUTED, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, figdir, "fig06_root_split_recovery")


def tables_main(T, E, C, R):
    rows = []
    for (eff, d, s), g in E[E.delta > 0].groupby(["effect", "delta", "sigma"]):
        h = g[g.q.notna()]
        b = h.loc[h.mse.idxmin()]
        a = g[g.method == ADAPT].iloc[0]
        z = b.mse_diff_vs_adaptive / b.mse_diff_vs_adaptive_se
        r = {"effect": eff, "tree-shaped truth": eff in cfg.STEP_EFFECTS, "δ": d, "σ": s, "SNR": round(snr(d, s), 3),
             "adaptive MSE": round(a.mse, 4)}
        for m in HON3:
            mm = g[g.method == m].iloc[0]
            r[f"Δ q={qof(m):g} (z)"] = f"{mm.mse_diff_vs_adaptive:+.3f} ({mm.mse_diff_vs_adaptive / mm.mse_diff_vs_adaptive_se:.1f})"
        r.update({"best q": b.q, "best honest MSE": round(b.mse, 4), "best Δ": round(b.mse_diff_vs_adaptive, 4),
                  "best z": round(z, 1),
                  "verdict": "honest better" if z < -2 else ("adaptive better" if z > 2 else "no clear difference")})
        rows.append(r)
    T01 = pd.DataFrame(rows)
    T01["_o"] = T01.effect.map(EFF.index)
    T.add("T01_main_best_q", "Main study: honest vs adaptive per scenario (δ>0); Δ = MSE(honest) − MSE(adaptive), paired z",
          T01.sort_values(["_o", "SNR"]).drop(columns="_o"))

    keep = [ADAPT, *HON3, NOSPLIT]
    D = E[(E.delta > 0) & E.method.isin(keep)].copy()
    T02 = D.groupby(["effect", "method"])[["mse", "mse_approx", "mse_est"]].mean().reset_index()
    T02["approx share"] = T02.mse_approx / (T02.mse_approx + T02.mse_est)
    T.add("T02_main_decomposition", "Main study: MSE = approximation + estimation error (mean over δ>0 scenarios)", T02.round(4))

    Cn = C[(C.delta > 0) & C.method.isin(keep)]
    T03 = Cn.groupby(["effect", "method"])[["coverage_pw", "coverage_pointwise_tau", "coverage_unavail_as_miss",
                                            "availability_pw", "availability_leaf", "width_pw"]].mean().reset_index()
    T.add("T03_main_coverage", "Main study: interval coverage of τ_L and of τ(x), availability, width (mean over δ>0 scenarios)",
          T03.round(3))

    E0 = E[(E.delta == 0) & E.method.isin(keep)].groupby(["sigma", "method"])[["mse", "n_leaves"]].mean()
    C0 = C[(C.delta == 0) & C.method.isin(keep)].groupby(["sigma", "method"])[["coverage_pw", "availability_pw"]].mean()
    T.add("T04_null", "No heterogeneity (δ = 0, τ ≡ 0); mean of the two independent data streams",
          E0.join(C0).reset_index().round(4))

    Rs = R[R.effect.isin(cfg.STEP_EFFECTS) & R.method.isin(Q4)]
    T05 = Rs.pivot_table(index=["effect", "delta", "sigma"], columns="method", values="recovery_rate").reset_index()
    T.add("T05_root_recovery", "Root split recovered (X1, |cut − 0.5| ≤ 0.05), tree-shaped truths only", T05.round(3))


# ================================================================ SNR study ===
def crossover(snrs, diffs):
    """log-linear interpolated SNR where the paired difference first turns from < 0 to > 0."""
    snrs, diffs = np.asarray(snrs), np.asarray(diffs)
    if (diffs > 0).all():
        return f"< {snrs.min():.2g}"
    if (diffs < 0).all():
        return f"> {snrs.max():.2g}"
    for i in range(len(diffs) - 1):
        if diffs[i] <= 0 < diffs[i + 1]:
            t = -diffs[i] / (diffs[i + 1] - diffs[i])
            return f"{np.exp(np.log(snrs[i]) + t * (np.log(snrs[i + 1]) - np.log(snrs[i]))):.2g}"
    return "mixed"


def best_honest(E):
    h = E[E.q.notna()]
    return h.loc[h.groupby(["effect", "delta", "sigma"]).mse.idxmin()]


def fig07_snr(E, figdir):
    effs = present(E)
    E = E.assign(snr=snr(E.delta, E.sigma))
    B = best_honest(E)
    fig, axes = plt.subplots(1, len(effs), figsize=(3.3 * len(effs), 3.9), sharey=True, squeeze=False)
    for j, eff in enumerate(effs):
        ax = axes[0, j]
        ax.axhline(0, color=C_ADAPT, lw=1.2)
        for m in HON3:
            g = E[(E.effect == eff) & (E.method == m)].sort_values("snr")
            ax.fill_between(g.snr, g.mse_diff_vs_adaptive - 1.96 * g.mse_diff_vs_adaptive_se,
                            g.mse_diff_vs_adaptive + 1.96 * g.mse_diff_vs_adaptive_se, color=STYLE[m]["color"], alpha=.15, lw=0)
            ax.plot(g.snr, g.mse_diff_vs_adaptive, color=STYLE[m]["color"], marker=STYLE[m]["marker"], ms=4, lw=1.5)
        b = B[B.effect == eff].sort_values("snr")
        ax.plot(b.snr, b.mse_diff_vs_adaptive, color=INK2, ls=":", marker="*", ms=7, lw=1.4)
        ax.set_xscale("log"); ax.set_title(EFF_LABEL[eff], fontsize=9.5); ax.set_xlabel("SNR = δ²/σ²  (σ = 1)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0, 0].set_ylabel("MSE(honest) − MSE(adaptive)\n(paired; below 0 = honest better)")
    top_legend(fig, proc_handles(HON3) + [Line2D([], [], color=INK2, ls=":", marker="*", label="best q at each SNR"),
                                          Line2D([], [], color=C_ADAPT, label="adaptive (= 0)")], 5, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, figdir, "fig07_snr_crossover")


def fig08_heat(E, figdir):
    effs = present(E)
    E = E.assign(snr=snr(E.delta, E.sigma))
    A = E[E.method == ADAPT].set_index(["effect", "snr"]).mse
    H = E[E.q.notna()].copy()
    H["lr"] = np.log2(H.mse.values / A.loc[list(zip(H.effect, H.snr))].values)
    vmax = float(np.nanpercentile(np.abs(H.lr), 98))
    fig, axes = plt.subplots(1, len(effs), figsize=(3.2 * len(effs), 3.9), sharey=True, squeeze=False)
    for j, eff in enumerate(effs):
        ax = axes[0, j]
        M = H[H.effect == eff].pivot(index="q", columns="snr", values="lr").sort_index()
        im = ax.imshow(M.values, origin="lower", aspect="auto", cmap="RdBu",
                       norm=TwoSlopeNorm(0, -vmax, vmax))
        ax.set_xticks(range(M.shape[1]), [f"{v:.2g}" for v in M.columns], rotation=60, fontsize=7.5)
        ax.set_yticks(range(M.shape[0]), [f"{v:g}" for v in M.index], fontsize=7.5)
        best = M.values.argmin(axis=0)
        ax.plot(range(M.shape[1]), best, color="k", marker="*", ms=7, lw=0)
        ax.set_title(EFF_LABEL[eff], fontsize=9.5); ax.set_xlabel("SNR (σ = 1)"); ax.grid(False)
    axes[0, 0].set_ylabel("split fraction q")
    cb = fig.colorbar(im, ax=axes[0, :].tolist(), shrink=.85, pad=.01)
    cb.set_label("log₂ MSE(honest q) / MSE(adaptive)\nred = honest better, blue = adaptive better", fontsize=8.5)
    fig.text(.01, 1.0, "black stars = MSE-optimal q at each SNR", color=MUTED, fontsize=9, va="top")
    save(fig, figdir, "fig08_snr_q_heatmap")


def tables_snr(T, E):
    E = E.assign(snr=snr(E.delta, E.sigma))
    B = best_honest(E)
    rows = []
    for eff in present(E):
        r = {"effect": eff}
        for m in HON3:
            g = E[(E.effect == eff) & (E.method == m)].sort_values("snr")
            r[f"crossover SNR, q={qof(m):g}"] = crossover(g.snr, g.mse_diff_vs_adaptive)
        b = B[B.effect == eff].sort_values("snr")
        r["crossover SNR, best q"] = crossover(b.snr, b.mse_diff_vs_adaptive)
        rows.append(r)
    T.add("T06_snr_crossover", "SNR at which adaptive starts to beat honest (paired MSE difference turns positive; log-linear interpolation)",
          pd.DataFrame(rows), note="'> 9' = honest never worse on this grid; '< 0.06' = adaptive always better.")
    P = B.assign(cell=B.q.map(lambda v: f"{v:g}") + " (" + B.mse_diff_vs_adaptive.map(lambda v: f"{v:+.3f}") + ")")
    P = P.pivot(index="effect", columns="snr", values="cell").reindex(present(E))
    P.columns = [f"SNR {c:.3g}" for c in P.columns]
    T.add("T07_snr_best_q", "MSE-optimal q at each SNR (σ = 1), with its paired MSE difference vs adaptive", P.reset_index())


# ================================================================ H3 study ====
H3_RULES = [(a, f) for a in cfg.H3_MIN_PER_ARM for f in cfg.H3_MIN_FRAC]


def h3_label(eff, d, s):
    return "Null (τ ≡ 0)" if d == 0 else EFF_LABEL[eff]


def fig09_h3_heat(E, figdir, sigma=2.0, col="abs_err_p99"):
    scen = [(e, d, s) for e, d, s in cfg.H3_SCENARIOS if s == sigma and e in set(E.effect)]
    fig, axes = plt.subplots(len(scen), len(Q4), figsize=(2.6 * len(Q4) + .8, 2.1 * len(scen) + .6), squeeze=False)
    for i, (eff, d, s) in enumerate(scen):
        g = E[(E.effect == eff) & (E.delta == d) & (E.sigma == s)]
        vmin, vmax = g[col].min(), g[col].max()
        for j, m in enumerate(Q4):
            ax = axes[i, j]
            M = g[g.method == m].pivot(index="min_per_arm", columns="min_frac", values=col).sort_index()
            ax.imshow(M.values, origin="lower", cmap="Oranges", vmin=vmin, vmax=vmax, aspect="auto")
            for (r, c), v in np.ndenumerate(M.values):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > vmin + .6 * (vmax - vmin) else INK2)
            ax.set_xticks(range(3), [f"{f:.0%}" for f in M.columns], fontsize=8)
            ax.set_yticks(range(3), [str(a) for a in M.index], fontsize=8); ax.grid(False)
            if i == 0:
                ax.set_title(STYLE[m]["label"], fontsize=9.5)
            if j == 0:
                ax.set_ylabel(f"{h3_label(eff, d, s)}\nmin per arm", fontsize=8.5)
            if i == len(scen) - 1:
                ax.set_xlabel("min child share of parent")
    fig.text(.01, 1.0, f"99th-percentile |τ̂ − τ|, σ = {sigma:g}, δ = 1.5 (null: δ = 0); colour scale per row; "
             "top-left = no restriction (v1 'none'), centre = v1 'main', bottom-right = v1 'strict'",
             color=MUTED, fontsize=8.5, va="top")
    fig.tight_layout(rect=(0, 0, 1, .97))
    save(fig, figdir, f"fig09_h3_p99_sigma{sigma:g}")


def fig10_h3_decomp(E, figdir):
    effs = present(E)
    methods = [ADAPT, cfg.honest_name(0.5)]
    fig, axes = grid(len(effs), 4, w=3.3, h=2.2)
    xl = [f"{a}/{f:.0%}" for a, f in H3_RULES]
    for i, eff in enumerate(effs):
        for j, (s, m) in enumerate([(s, m) for s in (0.5, 2.0) for m in methods]):
            ax = axes[i, j]
            g = E[(E.effect == eff) & (E.delta == 1.5) & (E.sigma == s) & (E.method == m)] \
                .set_index(["min_per_arm", "min_frac"]).reindex(H3_RULES)
            x = np.arange(len(H3_RULES))
            ax.bar(x, g.mse_approx, color=C_APPROX, width=.75)
            ax.bar(x, g.mse_est, bottom=g.mse_approx, color=C_EST, alpha=.85, width=.75)
            ax.set_xticks(x, xl if i == len(effs) - 1 else [""] * len(x), rotation=90, fontsize=7)
            if i == 0:
                ax.set_title(f"{STYLE[m]['label']}, σ = {s:g}", fontsize=9)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nCATE MSE", fontsize=8.5)
    fig.supxlabel("restriction: min treated & control per child / min child share of parent  (δ = 1.5)", color=INK2, fontsize=9)
    top_legend(fig, [Patch(color=C_APPROX, label="approximation error"),
                     Patch(color=C_EST, alpha=.85, label="estimation error")], 2)
    fig.tight_layout(rect=(0, 0, 1, .965))
    save(fig, figdir, "fig10_h3_mse_decomposition")


def tables_h3(T, E, C):
    k = ["effect", "delta", "sigma", "min_per_arm", "min_frac", "method"]
    D = E.merge(C[k + ["coverage_pw", "availability_leaf"]], on=k)
    cols = ["mse", "mse_approx", "mse_est", "abs_err_p99", "abs_err_max_mean", "n_leaves", "availability_leaf", "coverage_pw"]
    D = D[k + cols].sort_values(["effect", "delta", "sigma", "method", "min_per_arm", "min_frac"])
    T.add("T08_h3_grid", "H3: every restriction rule (depth 3, n = 1,000)", D.round(4))
    # one factor at a time, relative to no restriction (1 per arm, 0%)
    rows = []
    for (eff, d, s, m), g in E.groupby(["effect", "delta", "sigma", "method"]):
        g = g.set_index(["min_per_arm", "min_frac"])
        base = g.loc[(1, 0.0)]
        r = {"effect": eff, "δ": d, "σ": s, "method": m}
        for lab, key in [("arm 10", (10, 0.0)), ("arm 20", (20, 0.0)), ("frac 10%", (1, 0.1)), ("frac 20%", (1, 0.2)),
                         ("main 10/10%", (10, 0.1)), ("strict 20/20%", (20, 0.2))]:
            r[f"p99 {lab}"] = f"{g.loc[key, 'abs_err_p99'] / base.abs_err_p99 - 1:+.0%}"
            r[f"MSE {lab}"] = f"{g.loc[key, 'mse'] / base.mse - 1:+.0%}"
        rows.append(r)
    T.add("T09_h3_one_factor", "H3: change vs no restriction, varying one rule at a time (p99 error and MSE)", pd.DataFrame(rows))


# ================================================================ depth study =
def fig11_depth(E, figdir):
    effs = present(E)
    fig, axes = grid(len(effs), 4, sharex=True)
    for i, eff in enumerate(effs):
        for j, (d, s) in enumerate(NONNULL):
            ax = axes[i, j]
            g = E[(E.effect == eff) & (E.delta == d) & (E.sigma == s)]
            for m in Q4:
                h = g[g.method == m].sort_values("max_depth")
                ax.errorbar(h.max_depth, h.mse, yerr=1.96 * h.mse_se, color=STYLE[m]["color"], marker=STYLE[m]["marker"],
                            ms=4.5, lw=1.5, capsize=2, markeredgecolor=SURF)
            ax.set_xticks(cfg.DEPTHS)
            if i == 0:
                ax.set_title(scen_title(d, s), fontsize=9.5)
            if j == 0:
                ax.set_ylabel(EFF_LABEL[eff] + "\nCATE MSE", fontsize=9)
            if i == len(effs) - 1:
                ax.set_xlabel("maximum depth (≤ 2^depth leaves)")
    top_legend(fig, proc_handles(Q4), 4)
    fig.tight_layout(rect=(0, 0, 1, .965))
    save(fig, figdir, "fig11_mse_vs_depth")


def fig12_depth_decomp(E, figdir):
    effs = present(E)
    G = E.groupby(["effect", "method", "max_depth"])[["mse_approx", "mse_est", "mse"]].mean().reset_index()
    fig, axes = plt.subplots(1, len(effs), figsize=(3.2 * len(effs), 3.6), sharey=True, squeeze=False)
    for j, eff in enumerate(effs):
        ax = axes[0, j]
        for m in (ADAPT, cfg.honest_name(0.5)):
            h = G[(G.effect == eff) & (G.method == m)].sort_values("max_depth")
            c = STYLE[m]["color"]
            ax.plot(h.max_depth, h.mse_approx, color=c, marker="o", ms=4)
            ax.plot(h.max_depth, h.mse_est, color=c, marker="o", ms=4, ls="--", mfc=SURF)
        ax.set_xticks(cfg.DEPTHS); ax.set_title(EFF_LABEL[eff], fontsize=9.5); ax.set_xlabel("maximum depth")
    axes[0, 0].set_ylabel("error (mean over δ>0 scenarios)")
    top_legend(fig, [Line2D([], [], color=C_ADAPT, marker="o", label="adaptive"),
                     Line2D([], [], color=STYLE[cfg.honest_name(0.5)]["color"], marker="o", label="honest q = 0.5"),
                     Line2D([], [], color=INK2, label="approximation error (solid)"),
                     Line2D([], [], color=INK2, ls="--", label="estimation error (dashed)")], 4, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, .92))
    save(fig, figdir, "fig12_depth_decomposition")


def tables_depth(T, E, C):
    k = ["effect", "delta", "sigma", "max_depth", "method"]
    D = E.merge(C[k + ["coverage_pw", "availability_pw"]], on=k)
    G = D.groupby(["effect", "max_depth", "method"])[["mse", "mse_approx", "mse_est", "mse_diff_vs_adaptive", "n_leaves",
                                                     "coverage_pw", "availability_pw"]].mean().reset_index()
    G["_o"] = G.effect.map(EFF.index)
    T.add("T10_depth", "Tree depth: mean over the four δ>0 scenarios (main size/balance rule)",
          G.sort_values(["_o", "method", "max_depth"]).drop(columns="_o").round(4))
    rows = []
    for (eff, d, s), g in D.groupby(["effect", "delta", "sigma"]):
        b = g.loc[g.mse.idxmin()]
        rows.append({"effect": eff, "δ": d, "σ": s, "best method": b.method, "best depth": int(b.max_depth),
                     "best MSE": round(b.mse, 4),
                     "adaptive best depth": int(g[g.method == ADAPT].sort_values("mse").iloc[0].max_depth),
                     "honest q=0.5 best depth": int(g[g.method == cfg.honest_name(0.5)].sort_values("mse").iloc[0].max_depth)})
    R = pd.DataFrame(rows); R["_o"] = R.effect.map(EFF.index)
    T.add("T11_depth_best", "Tree depth: best (method, depth) per scenario", R.sort_values(["_o", "σ", "δ"]).drop(columns="_o"))


# ================================================================ extensions ==
DESIGNS = [("ext_n500", "n = 500"), ("main", "n = 1,000"), ("ext_n2000", "n = 2,000"), ("ext_noise", "n = 1,000\n+5 noise cov.")]


def fig13_ext(EX, CX, figdir):
    """EX/CX: dict design -> summaries (δ > 0 rows are used)."""
    designs = [(k, l) for k, l in DESIGNS if k in EX]
    effs = present(EX["main"])
    m5 = cfg.honest_name(0.5)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))

    ax = axes[0]                      # (a) MSE ratio vs n
    ns = [k for k, _ in designs if k != "ext_noise"]
    for eff in effs:
        y = []
        for k in ns:
            g = EX[k][(EX[k].effect == eff) & (EX[k].delta > 0)].groupby("method").mse.mean()
            y.append(g[m5] / g[ADAPT])
        c, mk, ls = EFF_STYLE[eff]
        ax.plot(range(len(ns)), y, color=c, marker=mk, ls=ls, ms=5)
    ax.axhline(1, color=INK2, lw=1); ax.set_xticks(range(len(ns)), [dict(designs)[k] for k in ns])
    ax.set_ylabel("MSE(honest q=0.5) ÷ MSE(adaptive)\n(mean MSE over δ>0 scenarios)")
    ax.set_title("(a) Honest vs adaptive as n grows", fontsize=10)

    ax = axes[1]                      # (b) best q vs n
    for eff in effs:
        y = []
        for k in ns:
            B = best_honest(EX[k][(EX[k].effect == eff) & (EX[k].delta > 0)])
            y.append(B.q.mean())
        c, mk, ls = EFF_STYLE[eff]
        ax.plot(range(len(ns)), y, color=c, marker=mk, ls=ls, ms=5)
    ax.set_xticks(range(len(ns)), [dict(designs)[k] for k in ns]); ax.set_ylim(0, 1)
    ax.set_ylabel("MSE-optimal q (mean over δ>0 scenarios)"); ax.set_title("(b) Best split fraction vs n", fontsize=10)

    ax = axes[2]                      # (c) coverage by design
    ax.axhline(.95, color=INK2, lw=1, ls=(0, (4, 3)))
    for i, m in enumerate(Q4):
        y = [CX[k][(CX[k].delta > 0) & (CX[k].method == m)].coverage_pw.mean() for k, _ in designs]
        ax.plot(np.arange(len(designs)) + (i - 1.5) * .08, y, color=STYLE[m]["color"], marker=STYLE[m]["marker"],
                lw=0, ms=7, markeredgecolor=SURF)
    ax.set_xticks(range(len(designs)), [l for _, l in designs], fontsize=8.5); ax.set_ylim(.6, 1)
    ax.yaxis.set_major_formatter(PCT); ax.set_ylabel("coverage given available (all shapes, δ>0)")
    ax.set_title("(c) Interval coverage by design", fontsize=10)

    ax = axes[3]                      # (d) noise covariates
    if "ext_noise" in EX:
        x = np.arange(len(effs))
        for o, (k, lab, col) in enumerate([("main", "no extra covariates", MUTED), ("ext_noise", "+5 noise covariates", "#1baf7a")]):
            y = []
            for eff in effs:
                g = EX[k][(EX[k].effect == eff) & (EX[k].delta > 0)].groupby("method").mse.mean()
                y.append(g[m5] / g[ADAPT])
            ax.bar(x + (o - .5) * .38, y, .36, color=col, label=lab)
        ax.axhline(1, color=INK2, lw=1)
        ax.set_ylim(0, 1.3)
        ax.set_xticks(x, [EFF_LABEL[e].replace(" (", "\n(") for e in effs], fontsize=7.5)
        ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    ax.set_ylabel("MSE(honest q=0.5) ÷ MSE(adaptive)"); ax.set_title("(d) Extra noise covariates (n = 1,000)", fontsize=10)
    fig.legend(handles=eff_handles(effs) + proc_handles(Q4), loc="upper center", bbox_to_anchor=(.5, 1.06), ncol=9, fontsize=8.5)
    fig.tight_layout()
    save(fig, figdir, "fig13_extensions")


def tables_ext(T, EX, CX):
    rows = []
    for k, lab in DESIGNS:
        if k not in EX:
            continue
        E, C = EX[k][EX[k].delta > 0], CX[k][CX[k].delta > 0]
        B = best_honest(E)
        for eff in present(E):
            for m in Q4:
                e = E[(E.effect == eff) & (E.method == m)]
                c = C[(C.effect == eff) & (C.method == m)]
                z = e.mse_diff_vs_adaptive / e.mse_diff_vs_adaptive_se
                rows.append({"design": lab.replace("\n", " "), "effect": eff, "method": m, "mean MSE": round(e.mse.mean(), 4),
                             "mean Δ vs adaptive": round(e.mse_diff_vs_adaptive.mean(), 4) if m != ADAPT else "",
                             "honest clearly better (of 4)": int((z < -2).sum()) if m != ADAPT else "",
                             "adaptive clearly better (of 4)": int((z > 2).sum()) if m != ADAPT else "",
                             "coverage": round(c.coverage_pw.mean(), 3), "availability": round(c.availability_pw.mean(), 3),
                             "best q (mean)": round(B[B.effect == eff].q.mean(), 2)})
    T.add("T12_extensions", "Extensions: sample size and noise covariates (means over the 4 δ>0 scenarios per shape)", pd.DataFrame(rows))


# ================================================================ main ========
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "analysis_v3"))
    ap.add_argument("--only", nargs="+", default=cfg.STUDY_ORDER, help="studies to analyse")
    a = ap.parse_args()
    figdir, tabdir = os.path.join(a.out, "figures"), os.path.join(a.out, "tables")
    os.makedirs(figdir, exist_ok=True); os.makedirs(tabdir, exist_ok=True)
    setup_style()
    plt.rcParams["axes.grid.axis"] = "both"
    T = Tables(tabdir)
    only = set(a.only)

    if "main" in only:
        print("main")
        E, C = load(a.results, "main", "errors"), load(a.results, "main", "coverage")
        R, B = load(a.results, "main", "root"), load(a.results, "main", "bias_var")
        print(f"  replicates per cell: {E.n_reps.min()}-{E.n_reps.max()}")
        fig01_qcurve(E, figdir); fig02_decomp(E, figdir); fig03_coverage(C, figdir)
        fig04_null(E, C, figdir); fig05_bias_var(B, figdir); fig06_root(R, figdir)
        tables_main(T, E, C, R)
    if "snr" in only:
        print("snr")
        E = load(a.results, "snr", "errors")
        fig07_snr(E, figdir); fig08_heat(E, figdir); tables_snr(T, E)
    if "h3" in only:
        print("h3")
        E, C = load(a.results, "h3", "errors"), load(a.results, "h3", "coverage")
        fig09_h3_heat(E, figdir, 2.0); fig09_h3_heat(E, figdir, 0.5); fig10_h3_decomp(E, figdir)
        tables_h3(T, E, C)
    if "depth" in only:
        print("depth")
        E, C = load(a.results, "depth", "errors"), load(a.results, "depth", "coverage")
        fig11_depth(E, figdir); fig12_depth_decomp(E, figdir); tables_depth(T, E, C)
    ext = [k for k, _ in DESIGNS if k in only]
    if "main" in ext and len(ext) > 1:
        print("extensions")
        EX = {k: load(a.results, k, "errors") for k in ext}
        CX = {k: load(a.results, k, "coverage") for k in ext}
        fig13_ext(EX, CX, figdir); tables_ext(T, EX, CX)

    T.write(os.path.join(a.out, "tables_v3.md"))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
