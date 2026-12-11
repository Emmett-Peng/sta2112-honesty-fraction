"""Shared plotting style (taken from the v1 analyze.py) for analyze_v3.py."""
from __future__ import annotations

import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- style -----
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ACCENT = "#1baf7a"                       # categorical slot 3 (used only for the "+ noise covariates" design flag)

PROCS = ["adaptive", "honest_q0.25", "honest_q0.50", "honest_q0.75", "nosplit"]
HONEST = PROCS[1:4]
STYLE = {   # colour (validated: slot1 blue; honest = one ordered orange ramp; no-split = neutral reference), marker
    "adaptive":     dict(color="#2a78d6", marker="o", label="Adaptive (all data)"),
    "honest_q0.25": dict(color="#f0996b", marker="s", label="Honest q = 0.25"),
    "honest_q0.50": dict(color="#eb6834", marker="^", label="Honest q = 0.50"),
    "honest_q0.75": dict(color="#a83e12", marker="D", label="Honest q = 0.75"),
    "nosplit":      dict(color=MUTED,     marker="X", label="No split (constant)"),   # filled marker: an unfilled "x" vanishes under the surface-coloured ring
}
SNR_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b"]   # blue ramp, ordinal

EFFECTS = ["threshold", "interaction"]
# (delta, sigma) ordered by signal-to-noise ratio delta^2/sigma^2 (ties: smaller sigma first)
SC = [(0.0, 0.5), (0.0, 2.0), (0.5, 2.0), (1.5, 2.0), (0.5, 0.5), (1.5, 0.5)]
NONNULL = [s for s in SC if s[0] > 0]


def snr(d, s):
    return d * d / (s * s)


def sc_label(d, s, three=True):
    t = f"δ={d:g}\nσ={s:g}"
    return t + (f"\nSNR={snr(d, s):.2g}" if three else "")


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
        "savefig.bbox": "tight", "savefig.dpi": 200,
    })


def save(fig, figdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"))
    plt.close(fig)
    print("  figure:", name)


def proc_handles(procs):
    return [Line2D([], [], color=STYLE[p]["color"], marker=STYLE[p]["marker"], lw=1.8, ms=6,
                   ls="--" if p == "nosplit" else "-", markeredgecolor=SURF, label=STYLE[p]["label"])
            for p in procs]


def legend_top(fig, handles, ncol=5, y=1.02):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               handlelength=2.2, columnspacing=1.6)


def plain(ax, axis="y"):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())      # no "6×10⁻¹" minor labels on log axes


NOMINAL_HANDLE = Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label="nominal 95%")


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)
