"""v4 analysis: figures F1-F8 and tables from the block summaries (A, B, C).

    uv run --offline --no-project --python 3.12 --with numpy --with pandas --with matplotlib python analyze_v4.py

Reads <block>_summary/ (or results/<block>_summary/) next to this file; writes analysis_v4/{figures,tables}
and analysis_v4/tables_v4.md.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "analysis_v4")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
for d in (FIG, TAB):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------- style -----
SURF, INK, INK2, MUTED, GRID, AXIS, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
SNR_LEVELS = [0.0625, 0.25, 1.0, 9.0]
SNR_RAMP = dict(zip(SNR_LEVELS, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))      # ordinal blue ramp
FIT_STYLE = {                                                                         # probe fits
    "honest_f0.2": dict(color="#f0996b", label="honest, fraction 0.2"),
    "honest_f0.5": dict(color="#eb6834", label="honest, fraction 0.5 (default)"),
    "honest_f0.8": dict(color="#a83e12", label="honest, fraction 0.8"),
    "adaptive":    dict(color="#2a78d6", label="adaptive (honesty = FALSE)"),
}
P_COL = {2: "#2a78d6", 10: "#eb6834", 30: "#1baf7a"}                                  # categorical slots 1-3
P_MARK = {2: "o", 10: "s", 30: "^"}
SHAPE_LAB = {"threshold": "threshold", "linear": "linear", "smooth_interaction": "smooth interaction"}
SHAPE_ABBR = {"threshold": "thr", "linear": "lin", "smooth_interaction": "sin"}
METHOD_LAB = {
    "honest_f0.5": "fixed 0.5 (grf default)", "grf_tuned": "grf tuner (0.5-0.8)",
    "sel_grfrange": "R-loss argmin, 0.5-0.8 only", "sel_argmin": "R-loss argmin", "sel_smooth": "R-loss quadratic fit",
    "sel_1se_default": "1-SE rule, toward 0.5", "sel_1se_large": "1-SE rule, largest fraction",
    "best_fixed": "best fixed fraction (per cell)", "oracle": "oracle (per replicate)", "honest_f0.9": "fixed 0.9",
    "adaptive": "adaptive (honesty = FALSE)",
}
DIVERGE = LinearSegmentedColormap.from_list("frac", ["#1c5cab", "#86b6ef", NEUTRAL, "#ef9a99", "#b8302f"])


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 10.5,
        "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.grid.axis": "y", "legend.frameon": False, "legend.fontsize": 9,
        "savefig.bbox": "tight", "savefig.dpi": 200, "lines.linewidth": 2.0,
    })


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("  figure:", name)


def plain(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def header(fig, title, sub="", handles=None, ncol=1, layout=True, top_in=None):
    """Title, subtitle and legend stacked above the axes, with fixed spacing in inches."""
    H = fig.get_figheight()
    need = (0.36 if title else 0) + (0.26 if sub else 0) + (0.36 if handles else 0) + 0.05
    top = 1 - (top_in if top_in is not None else need) / H
    if layout:
        fig.tight_layout(rect=(0, 0, 1, top))
    y = top
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=2,
                   borderaxespad=0.1)
        y += 0.36 / H
    if sub:
        fig.text(0.01, y, sub, fontsize=8.5, color=MUTED, va="bottom", ha="left")
        y += 0.26 / H
    if title:
        fig.text(0.01, y, title, fontsize=12, fontweight="semibold", va="bottom", ha="left")


def log_ticks(ax, ticks, axis="y"):
    if axis == "y":
        ax.set_yticks(ticks); plain(ax, "y")
    else:
        ax.set_xticks(ticks); plain(ax, "x")


def spread(vals, gap):
    """Nudge label positions apart (sorted, at least `gap` apart) - simple direct-label collision avoidance."""
    order = np.argsort(vals); out = np.array(vals, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)


MD: list[str] = []


def table(df: pd.DataFrame, name: str, title: str, md_df: pd.DataFrame | None = None, intro: str = ""):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False, encoding="utf-8-sig")
    MD.append(f"## {name}: {title}\n\n{intro}\n\n{md_table(md_df if md_df is not None else df)}\n")
    print("  table:", name)


# ----------------------------------------------------------------- data -----
def sdir(b):
    for d in (os.path.join(HERE, f"{b}_summary"), os.path.join(HERE, "results", f"{b}_summary")):
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f"{b}_summary not found")


def load(b, name):
    return pd.read_csv(os.path.join(sdir(b), name))


S = {b: load(b, "summary.csv") for b in "ABC"}
BF = {b: load(b, "best_fraction.csv") for b in "ABC"}
PS = {b: load(b, "probe_summary.csv") for b in "ABC"}
for b in "ABC":
    s = S[b]
    s["frac_grid"] = np.where(s.method.str.startswith("honest_f"),
                              pd.to_numeric(s.method.str.replace("honest_f", "", regex=False), errors="coerce"), np.nan)
    s["z_vs_f05"] = s.d_vs_f05 / s.d_vs_f05_se
    PS[b] = PS[b].merge(s[["cell", "shape", "snr", "p", "n", "corr", "mns"]].drop_duplicates("cell"), on="cell")
A = S["A"]
HON_A = A[A.method.str.startswith("honest_f")]


def best_fixed_rows(s: pd.DataFrame) -> pd.DataFrame:
    """Per cell, the honest fraction with the lowest mean MSE, relabelled 'best_fixed'."""
    h = s[s.method.str.startswith("honest_f")]
    r = h.loc[h.groupby("cell").mse.idxmin()].copy()
    r["method"] = "best_fixed"
    return r


def with_best(s):
    return pd.concat([s, best_fixed_rows(s)], ignore_index=True)


setup_style()
print("analysis_v4 ->", OUT)


# --------------------------------------------- F1 / F3 / F8: curves in fraction -----
def curves(col, fname, ylab, title, ylim=None, logy=False, ref=None, star=False, sub=""):
    G = HON_A.groupby(["n", "p", "snr", "frac_grid"])[col].mean().reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharex=True, sharey=True)
    for i, n in enumerate((1000, 4000)):
        for j, p in enumerate((2, 10, 30)):
            ax = axes[i, j]
            ax.axvspan(0.5, 0.8, color=NEUTRAL, zorder=0, lw=0)
            if ref is not None:
                ax.axhline(ref, color=INK2, lw=1.0, ls=(0, (4, 3)) if col != "rel_f05" else "-", zorder=1)
            for snr in SNR_LEVELS:
                g = G[(G.n == n) & (G.p == p) & (G.snr == snr)].sort_values("frac_grid")
                ax.plot(g.frac_grid, g[col], color=SNR_RAMP[snr], marker="o", ms=4.5, lw=1.8,
                        markeredgecolor=SURF, markeredgewidth=0.8, zorder=3)
                if star:
                    b = g.loc[g[col].idxmin()]
                    ax.plot(b.frac_grid, b[col], marker="*", ms=13, color=SNR_RAMP[snr], markeredgecolor=INK,
                            markeredgewidth=0.6, zorder=5)
            ax.set_title(f"n = {n:,}, p = {p}" + ("" if p == 2 else f"  ({p - 2} noise covariates)"))
            if logy:
                ax.set_yscale("log")
                log_ticks(ax, logy if isinstance(logy, list) else [0.4, 0.5, 0.7, 1, 1.5, 2, 3])
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xticks(np.arange(0.1, 1.0, 0.1)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
            if i == 1:
                ax.set_xlabel("honesty.fraction (share of each subsample used for splitting)")
            if j == 0:
                ax.set_ylabel(ylab)
    h = [Line2D([], [], color=SNR_RAMP[s], marker="o", ms=5, lw=1.8, markeredgecolor=SURF, label=f"SNR {s:g}")
         for s in SNR_LEVELS]
    h.append(Patch(color=NEUTRAL, label="grf tuning range 0.5–0.8"))
    if star:
        h.append(Line2D([], [], ls="", marker="*", ms=12, color=MUTED, markeredgecolor=INK, label="best fraction"))
    if ref is not None and col != "rel_f05":
        h.append(Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"nominal {ref:.0%}"))
    header(fig, title, sub, h, ncol=len(h))
    save(fig, fname)


curves("rel_f05", "fig01_mse_vs_fraction", "MSE ÷ MSE at fraction 0.5 (log scale)",
       "F1. CATE MSE relative to the default honesty.fraction 0.5", ylim=(0.33, 3.2), logy=True, ref=1.0, star=True,
       sub="Block A: randomized, 2,000 trees, mean of the ratio over 3 effect shapes, 100 replicates per cell")
curves("cover", "fig03_coverage_vs_fraction", "coverage of 95% intervals for τ(x)",
       "F3. Pointwise coverage of grf's 95% intervals vs honesty.fraction", ylim=(0.2, 1.02), ref=0.95,
       sub="Block A, 2,000 random test points per replicate, mean over 3 shapes; adaptive forests: 0.98-1.00 "
           "(with ~4x wider intervals)")
curves("width", "fig03b_width_vs_fraction", "mean width of 95% intervals",
       "F3b. Interval width vs honesty.fraction", logy=[0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3],
       sub="Block A, mean over 3 shapes; width grows with the fraction because fewer observations estimate each leaf")
curves("calib_power", "fig08_calibration_power_vs_fraction", "power of test_calibration() at 5%",
       "F8. Heterogeneity detection: power of grf's calibration test vs honesty.fraction", ylim=(0, 1.03),
       sub="Block A, share of replicates with differential-forest-prediction p < 0.05, mean over 3 shapes")


# ------------------------------------------------------- F2: best-fraction map -----
def fig02():
    B = BF["A"].copy()
    rows = [(p, sh) for p in (2, 10, 30) for sh in ("threshold", "linear", "smooth_interaction")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.2), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.88, top=0.9, bottom=0.1, wspace=0.08)
    norm = TwoSlopeNorm(vmin=0.1, vcenter=0.5, vmax=0.9)
    for k, n in enumerate((1000, 4000)):
        ax = axes[k]
        M = np.full((len(rows), 4), np.nan)
        for i, (p, sh) in enumerate(rows):
            for j, snr in enumerate(SNR_LEVELS):
                r = B[(B.n == n) & (B.p == p) & (B["shape"] == sh) & (B.snr == snr)].iloc[0]
                sig = (r.best_frac != 0.5) and (r.best_z < -1.96)
                M[i, j] = r.best_frac if sig else 0.5
                txt = f"{r.best_frac:.1f}\n{100 * (r.best_rel_f05 - 1):+.0f}%" if sig else "0.5\n(default)"
                dark = sig and abs(r.best_frac - 0.5) >= 0.3
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.3, color=SURF if dark else INK, linespacing=1.15)
        ax.imshow(M, cmap=DIVERGE, norm=norm, aspect="auto")
        ax.set_xticks(range(4), [f"{s:g}" for s in SNR_LEVELS])
        ax.set_yticks(range(len(rows)), [f"p = {p}, {SHAPE_LAB[sh]}" for p, sh in rows])
        for y in (2.5, 5.5):
            ax.axhline(y, color=SURF, lw=3)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color=SURF, lw=1.5); ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("signal-to-noise ratio Var(τ)/σ²")
        ax.set_title(f"n = {n:,}")
        for s in ax.spines.values():
            s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGE)
    cax = fig.add_axes([0.9, 0.18, 0.015, 0.64])
    cb = fig.colorbar(sm, cax=cax, ticks=[0.1, 0.3, 0.5, 0.7, 0.9])
    cb.set_label("MSE-optimal honesty.fraction"); cb.outline.set_visible(False)
    header(fig, "F2. Where the default 0.5 is wrong: MSE-optimal honesty.fraction and its MSE change vs 0.5",
           "Block A. Cell text: best fraction on the 0.1-0.9 grid and its MSE change vs 0.5; '0.5 (default)' when no "
           "fraction beats 0.5 significantly (paired z < -1.96).", layout=False, top_in=6.2 * 0.1 - 0.36)
    save(fig, "fig02_best_fraction_map")


fig02()


# ------------------------------------------------------------- F4: mechanism -----
def fig04():
    P = PS["A"].copy()
    G = P.groupby(["p", "n", "method"])[["mean_abs_bias_over_se", "mean_sd_over_se", "cover"]].mean().reset_index()
    groups = [(p, n) for p in (2, 10, 30) for n in (1000, 4000)]
    fits = list(FIT_STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    specs = [("mean_abs_bias_over_se", "(a) mean |bias| / SE", "mean over probe points of |bias(x)| / mean SE(x)", None),
             ("mean_sd_over_se", "(b) Monte-Carlo SD / mean SE", "SD of τ̂(x) across replicates ÷ mean SE(x)", 1.0),
             ("cover", "(c) coverage at the probe points", "share of 95% intervals covering τ(x)", 0.95)]
    w = 0.2
    for ax, (col, ttl, ylab, ref) in zip(axes, specs):
        for k, f in enumerate(fits):
            vals = [G[(G.p == p) & (G.n == n) & (G.method == f)][col].iloc[0] for p, n in groups]
            x = np.arange(len(groups)) + (k - 1.5) * w
            ax.bar(x, vals, width=w - 0.03, color=FIT_STYLE[f]["color"], edgecolor=SURF, linewidth=0, zorder=2)
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=3)
        ax.set_xticks(range(len(groups)), [f"p={p}\nn={n // 1000}k" for p, n in groups])
        ax.set_title(ttl); ax.set_ylabel(ylab)
        if col == "cover":
            ax.set_ylim(0, 1.05)
    header(fig, "F4. Why intervals under-cover: bias, not under-estimated variance",
           "Block A, 100 fixed probe points per cell, 100 replicates; mean over shapes and SNR. "
           "SD/SE < 1 means grf's SE is conservative, so under-coverage comes from bias.",
           [Patch(color=FIT_STYLE[f]["color"], label=FIT_STYLE[f]["label"]) for f in fits], ncol=4)
    save(fig, "fig04_bias_variance_mechanism")


fig04()


# ------------------------------------------------------- F5 / F6: selectors -----
SEL_ORDER = ["grf_tuned", "sel_grfrange", "sel_argmin", "sel_smooth", "sel_1se_default", "sel_1se_large",
             "best_fixed", "oracle"]


def strip(df, col, methods, fname, title, sub, xlab, ref, logx=False, xlim=None, color_by="p", annotate_sig=False):
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(methods) + 1.4))
    rng = np.random.default_rng(1)
    cats = sorted(df[color_by].unique())
    cmap = P_COL if color_by == "p" else {c: v for c, v in zip(cats, ["#2a78d6", "#eb6834", "#1baf7a"])}
    marks = P_MARK if color_by == "p" else {c: m for c, m in zip(cats, ["o", "s", "^"])}
    for i, m in enumerate(methods):
        d = df[df.method == m]
        y = len(methods) - 1 - i
        for c in cats:
            dd = d[d[color_by] == c]
            ax.scatter(dd[col], y + rng.uniform(-0.22, 0.22, len(dd)), s=22, color=cmap[c], marker=marks[c],
                       edgecolor=SURF, linewidth=0.6, zorder=3, alpha=0.9)
        med = d[col].median()
        ax.plot([med, med], [y - 0.34, y + 0.34], color=INK, lw=2.2, zorder=4)
        if annotate_sig:
            z = d["z_vs_f05"]
            lab = f"median {med:.2f} · better {int((z < -1.96).sum())} · worse {int((z > 1.96).sum())} of {len(d)}"
        else:
            lab = f"median {med:.2f} · range {d[col].min():.2f}–{d[col].max():.2f}"
        ax.text(1.01, y, lab, transform=ax.get_yaxis_transform(), va="center", fontsize=8.3, color=INK2)
    ax.axvline(ref, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(methods)), [METHOD_LAB[m] for m in methods[::-1]])
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    if logx:
        ax.set_xscale("log")
        log_ticks(ax, [t for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.4)
                       if xlim is None or xlim[0] <= t <= xlim[1]], "x")
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlab)
    lab_of = (lambda c: f"p = {c}") if color_by == "p" else (lambda c: f"covariate corr. {c:g}")
    h = [Line2D([], [], ls="", marker=marks[c], ms=6, color=cmap[c], markeredgecolor=SURF, label=lab_of(c)) for c in cats]
    h.append(Line2D([], [], color=INK, lw=2.2, label="median over cells"))
    header(fig, title, sub, h, ncol=len(h))
    save(fig, fname)


AB = with_best(A)
AB.loc[AB.method == "best_fixed", "z_vs_f05"] = AB[AB.method == "best_fixed"].cell.map(BF["A"].set_index("cell").best_z).fillna(0).values
strip(AB, "rel_f05", SEL_ORDER, "fig05_selectors_mse",
      "F5. Choosing the fraction from data: MSE relative to the default 0.5",
      "Block A, one dot per cell (72 cells, 100 replicates each). 'better/worse' = paired difference vs 0.5 "
      "significant at 5% (|z| > 1.96).",
      "MSE ÷ MSE at fraction 0.5 (log scale)", 1.0, logx=True, xlim=(0.33, 1.4), annotate_sig=True)


def fig05b():
    B = BF["A"]
    meths = [("grf_tuned", "grf tuner"), ("sel_argmin", "R-loss argmin"), ("sel_1se_default", "1-SE rule, toward 0.5"),
             ("sel_1se_large", "1-SE rule, largest")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharex=True, sharey=True)
    for ax, (m, lab) in zip(axes, meths):
        ax.plot([0.05, 0.95], [0.05, 0.95], color=AXIS, lw=1, zorder=1)
        ax.axhspan(0.5, 0.8, color=NEUTRAL, lw=0, zorder=0)
        for p in (2, 10, 30):
            d = B[B.p == p]
            jit = np.random.default_rng(p).uniform(-0.025, 0.025, len(d))
            ax.scatter(d.best_frac + jit, d[f"{m}_frac"], s=24, color=P_COL[p], marker=P_MARK[p], edgecolor=SURF,
                       linewidth=0.6, zorder=3)
        r = np.corrcoef(B.best_frac, B[f"{m}_frac"])[0, 1]
        ax.set_title(lab); ax.text(0.04, 0.96, f"corr. {r:.2f}", transform=ax.transAxes, va="top", fontsize=8.5,
                                   color=INK2)
        ax.set_xlabel("MSE-optimal fraction (cell)")
        ax.set_xlim(0.05, 0.95); ax.set_ylim(0.05, 0.95); ax.grid(axis="x")
    axes[0].set_ylabel("mean chosen fraction (cell)")
    h = [Line2D([], [], ls="", marker=P_MARK[p], ms=6, color=P_COL[p], markeredgecolor=SURF, label=f"p = {p}")
         for p in (2, 10, 30)] + [Patch(color=NEUTRAL, label="grf tuning range"),
                                  Line2D([], [], color=AXIS, lw=1, label="chosen = optimal")]
    header(fig, "F5b. Does the rule move toward the optimum? Mean chosen fraction vs MSE-optimal fraction",
           "Block A, one dot per cell; x jittered slightly.", h, ncol=5)
    save(fig, "fig05b_chosen_vs_best_fraction")


fig05b()

COV_ORDER = ["honest_f0.5", "grf_tuned", "sel_argmin", "sel_1se_default", "sel_1se_large", "best_fixed", "honest_f0.9"]
strip(AB, "cover", COV_ORDER, "fig06_coverage_after_selection",
      "F6. Coverage of 95% intervals for τ(x) after choosing the fraction",
      "Block A, one dot per cell; intervals from grf's variance estimate at the chosen fraction, no adjustment for "
      "selection.", "coverage of nominal 95% intervals", 0.95, xlim=(0.4, 1.01))


# ---------------------------------------------------------- F7: robustness -----
def fig07():
    C = with_best(S["C"])
    meths = [("adaptive", "#2a78d6", "o"), ("honest_f0.5", "#eb6834", "s"), ("sel_1se_default", "#1baf7a", "^"),
             ("best_fixed", "#eda100", "D")]
    G = C[C.method.isin([m for m, _, _ in meths])].groupby(["snr", "mns", "method"])[["mse", "cover"]].mean().reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True)
    mns = [1, 5, 20, 50]
    for j, snr in enumerate((0.25, 1.0)):
        for i, (col, ylab) in enumerate([("mse", "CATE MSE (mean over 3 shapes)"), ("cover", "coverage of 95% intervals")]):
            ax = axes[i, j]
            ends = []
            for m, c, mk in meths:
                g = G[(G.snr == snr) & (G.method == m)].set_index("mns").loc[mns]
                ax.plot(range(4), g[col], color=c, marker=mk, ms=6, lw=2, markeredgecolor=SURF, zorder=3)
                ends.append(g[col].iloc[-1])
            ylim = (0, 0.27) if col == "mse" else (0.25, 1.03)
            pos = spread(ends, 0.055 * (ylim[1] - ylim[0]))
            for (m, _, _), yv in zip(meths, pos):
                ax.text(3.15, yv, METHOD_LAB[m].split(" (")[0], fontsize=8, color=INK2, va="center")
            if col == "cover":
                ax.axhline(0.95, color=INK2, lw=1.0, ls=(0, (4, 3)))
                ax.set_xlabel("min.node.size")
            else:
                ax.set_title(f"SNR {snr:g}")
            ax.set_ylim(*ylim)
            ax.set_xticks(range(4), [str(v) for v in mns]); ax.set_xlim(-0.2, 4.6)
            if j == 0:
                ax.set_ylabel(ylab)
    h = [Line2D([], [], color=c, marker=mk, ms=6, lw=2, markeredgecolor=SURF, label=METHOD_LAB[m]) for m, c, mk in meths]
    h.append(Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label="nominal 95%"))
    header(fig, "F7. Leaf size: adaptive forests with large leaves compete with honest forests on MSE",
           "Block C: randomized, p = 10, n = 1,000, 100 replicates per cell, mean over 3 shapes. "
           "min.node.size 5 is the grf default (= block A).", h, ncol=5)
    save(fig, "fig07_leaf_size")


fig07()
BB = with_best(S["B"])
BB.loc[BB.method == "best_fixed", "z_vs_f05"] = BB[BB.method == "best_fixed"].cell.map(BF["B"].set_index("cell").best_z).fillna(0).values
strip(BB, "rel_f05", SEL_ORDER, "fig07b_observational_selectors",
      "F7b. Observational data (confounder X3, estimated propensity): MSE relative to 0.5",
      "Block B: p = 10, n = 2,000, one dot per cell (3 shapes × SNR 0.25, 1), 100 replicates each.",
      "MSE ÷ MSE at fraction 0.5 (log scale)", 1.0, logx=True, xlim=(0.75, 1.1), color_by="corr", annotate_sig=True)

# ------------------------------------------------------------------ tables -----
# T1: best fraction per cell, block A
B = BF["A"].sort_values(["n", "p", "shape", "snr"])
t1 = pd.DataFrame({
    "n": B.n, "p": B.p, "shape": B["shape"].map(SHAPE_ABBR), "SNR": B.snr, "best fraction": B.best_frac,
    "MSE vs 0.5": B.best_rel_f05.round(3), "z": B.best_z.round(1), "adaptive vs 0.5": B.adaptive_rel_f05.round(2),
    "grf tuner frac": B.grf_tuned_frac.round(2), "grf tuner vs 0.5": B.grf_tuned_rel_f05.round(3),
    "argmin vs 0.5": B.sel_argmin_rel_f05.round(3), "1-SE→0.5 vs 0.5": B.sel_1se_default_rel_f05.round(3),
    "oracle vs 0.5": B.oracle_rel_f05.round(3), "cover 0.5": B.cover_f05.round(3), "cover best": B.cover_best.round(3),
    "cover 1-SE largest": B.sel_1se_large_cover.round(3), "cover adaptive": B.cover_adaptive.round(3)})
table(t1, "T1_best_fraction_blockA", "MSE-optimal fraction, tuner and selectors per cell (block A)",
      intro="'MSE vs 0.5' = mean MSE ÷ mean MSE at fraction 0.5; z = paired z-statistic of the best fraction vs 0.5 "
            "(blank when the best fraction is 0.5).")

# T2: method summary, block A (all cells and by p)
rows = []
for m in ["honest_f0.5", "grf_tuned", "sel_grfrange", "sel_argmin", "sel_smooth", "sel_1se_default", "sel_1se_large",
          "best_fixed", "oracle", "honest_f0.9", "adaptive"]:
    for grp, d in [("all", AB)] + [(f"p={p}", AB[AB.p == p]) for p in (2, 10, 30)] + \
                  [(f"p=2, n={n}", AB[(AB.p == 2) & (AB.n == n)]) for n in (1000, 4000)]:
        x = d[d.method == m]
        rows.append({"method": m, "label": METHOD_LAB[m], "cells": grp, "n_cells": len(x),
                     "median MSE vs 0.5": round(x.rel_f05.median(), 3), "min": round(x.rel_f05.min(), 3),
                     "max": round(x.rel_f05.max(), 3),
                     "sig. better": int((x.z_vs_f05 < -1.96).sum()) if m != "honest_f0.5" else "",
                     "sig. worse": int((x.z_vs_f05 > 1.96).sum()) if m != "honest_f0.5" else "",
                     "mean coverage": round(x.cover.mean(), 3), "min coverage": round(x.cover.min(), 3),
                     "mean width": round(x.width.mean(), 3), "mean chosen frac": round(x.frac_mean.mean(), 3)
                     if m not in ("adaptive",) else ""})
t2 = pd.DataFrame(rows)
table(t2, "T2_methods_blockA", "Fixed fractions, tuner and selectors summarised over block A cells",
      md_df=t2[t2.cells.isin(["all", "p=2", "p=10", "p=30"])].drop(columns=["method"]),
      intro="MSE vs 0.5 per cell = mean MSE ÷ mean MSE at 0.5. 'sig. better/worse' counts cells where the paired "
            "difference vs 0.5 is significant at 5%. The CSV also has p = 2 split by n.")

# T3: probe-point mechanism
P = PS["A"]
t3 = P.groupby(["p", "n", "method"])[["mean_abs_bias_over_se", "mean_sd_over_se", "cover", "share_bias_dominant"]] \
      .mean().round(3).reset_index()
t3s = P.groupby(["snr", "method"])[["mean_abs_bias_over_se", "mean_sd_over_se", "cover"]].mean().round(3).reset_index()
table(t3, "T3_probe_mechanism_blockA", "Bias vs variance at 100 fixed probe points (block A)",
      intro="Mean over shapes and SNR. |bias|/SE: systematic error in SE units; SD/SE: Monte-Carlo SD ÷ mean "
            "estimated SE (> 1 = SE too small); share_bias_dominant: share of points where |bias| > SD.")
table(t3s, "T3b_probe_by_snr_blockA", "Probe-point mechanism by SNR (block A)")

# T4: block B
Bb = BF["B"].sort_values(["shape", "snr", "corr"])
t4 = pd.DataFrame({"shape": Bb["shape"].map(SHAPE_ABBR), "SNR": Bb.snr, "corr": Bb["corr"],
                   "best fraction": Bb.best_frac, "MSE vs 0.5": Bb.best_rel_f05.round(3),
                   "adaptive vs 0.5": Bb.adaptive_rel_f05.round(2), "grf tuner vs 0.5": Bb.grf_tuned_rel_f05.round(3),
                   "argmin vs 0.5": Bb.sel_argmin_rel_f05.round(3), "1-SE→0.5 vs 0.5": Bb.sel_1se_default_rel_f05.round(3),
                   "cover 0.5": Bb.cover_f05.round(3), "cover 1-SE largest": Bb.sel_1se_large_cover.round(3),
                   "cover adaptive": Bb.cover_adaptive.round(3)})
ate_b = S["B"][S["B"].method == "honest_f0.5"].set_index("cell")
t4["ATE coverage"] = Bb.cell.map(ate_b.ate_cover).values
table(t4, "T4_observational_blockB", "Observational design (block B)")

# T5: block C absolute MSE and coverage
C = with_best(S["C"])
t5 = C[C.method.isin(["adaptive", "honest_f0.5", "sel_1se_default", "best_fixed", "oracle"])] \
    .pivot_table(index=["shape", "snr", "mns"], columns="method", values=["mse", "cover"]).round(4)
t5.columns = [f"{a} {b}" for a, b in t5.columns]
t5 = t5.reset_index(); t5["shape"] = t5["shape"].map(SHAPE_ABBR)
table(t5, "T5_leaf_size_blockC", "Absolute MSE and coverage by min.node.size (block C)",
      intro="best_fixed = best honest fraction for that cell. Adaptive with min.node.size 20-50 has the lowest MSE "
            "of all fixed-setting fits in several low-SNR cells.")

# T6: ATE and calibration
allS = pd.concat([S[b] for b in "ABC"], ignore_index=True)
t6 = allS[allS.method.isin(["honest_f0.2", "honest_f0.5", "honest_f0.8", "adaptive", "grf_tuned"])] \
    .groupby(["block", "method"])[["ate_cover", "ate_rmse", "calib_power"]].mean().round(3).reset_index()
table(t6, "T6_ate_calibration", "ATE coverage, ATE RMSE and calibration-test power",
      intro="In randomized blocks (A, C) with W.hat = 0.5 the AIPW ATE does not depend on τ̂ at all "
            "(the τ̂ terms cancel when e(1-e) = (W-e)²), so ATE results are identical across fits by construction.")

# T7: compute
t7 = allS[allS.method.isin(["honest_f0.1", "honest_f0.5", "honest_f0.9", "adaptive", "grf_tuned"])] \
    .groupby(["block", "method"]).secs.mean().round(1).unstack().reset_index()
table(t7, "T7_seconds_per_fit", "Mean seconds per forest fit (2,000 trees, 1 thread)")

with open(os.path.join(OUT, "tables_v4.md"), "w", encoding="utf-8") as f:
    f.write("# v4 tables\n\nGenerated by `analyze_v4.py`. CSV versions in `tables/`.\n\n" + "\n".join(MD))
print("done")
