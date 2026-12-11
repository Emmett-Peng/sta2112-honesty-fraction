"""Re-render the v4 causal-forest figures for the paper, without the slide-style titles.

Runs claude/causal_tree_sim_v4/analyze_v4.py unchanged except for two in-memory patches:
  1. header(): the figure title and subtitle are dropped (captions carry them); legends are kept.
  2. output goes to figures/v4_paper/ of the report (working layout) or to output/ next to this
     script (repository layout, code/report_figures/), instead of analysis_v4/.
The original script and its outputs (used for the slides) are not modified.

    python render_forest_figures.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# forest code: repository layout (code/report_figures -> code/forests_v4) or the project layout
_CANDIDATES = [os.path.join(HERE, "..", "forests_v4", "analyze_v4.py"),
               os.path.join(HERE, "..", "..", "..", "claude", "causal_tree_sim_v4", "analyze_v4.py")]
SRC = next((os.path.normpath(c) for c in _CANDIDATES if os.path.exists(c)), None)
if SRC is None:
    sys.exit("analyze_v4.py not found; expected ../forests_v4/")
_REPORT_FIGS = os.path.join(HERE, "..", "figures")
OUT = os.path.normpath(os.path.join(_REPORT_FIGS, "v4_paper") if os.path.isdir(_REPORT_FIGS)
                       else os.path.join(HERE, "output"))

code = open(SRC, encoding="utf-8").read()
old_out = 'OUT = os.path.join(HERE, "analysis_v4")'
old_hdr = '    """Title, subtitle and legend stacked above the axes, with fixed spacing in inches."""\n'
assert code.count(old_out) == 1 and code.count(old_hdr) == 1, "analyze_v4.py changed; update the patches"
code = code.replace(old_out, f"OUT = {OUT!r}")
code = code.replace(old_hdr, old_hdr + '    title, sub = "", ""\n')
sys.path.insert(0, os.path.dirname(SRC))
exec(compile(code, SRC, "exec"), {"__file__": SRC, "__name__": "__main__"})
