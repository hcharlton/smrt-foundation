"""The label ladder by strand view, old CpG store against the fixed one, same ssl_58 encoders (d768 frozen readout).

val3 AUROC of the rep-0 runs on the even rows (forward view) and the odd rows (reverse view), for the frozen SSL
arm and its frozen random control, on the v2 store (finetune_frozen_full) and on the v3 store
(finetune_frozen_full_cpgv3). Source: stats.json beside this script (check.py).

The statistic here is the endpoint itself, val3 AUROC, split by row parity: the writer emits each CpG site as a
forward-view row (even) and a reverse-view row (odd), so parity is the view. The old and new arms compare per cell
because the v3 store has the same rows in the same order as v2 (only the odd rows' kinetics changed, un-mirrored),
so each replicate chunk is the same molecules. That the rows are physically aligned in v3 and mirrored in v2 is
established by the eta2 profiles and matrices of analysis/strand_view_alignment/plot.py (the fraction of the IPD's
variance explained by the base at each offset); this figure shows what that costs and buys a classifier.

  python analysis/5mc_cpgv3_by_view/plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
CELLS = json.loads((OUT / "stats.json").read_text())["cells"]
ARCH = "d768_L8"
PANELS = {"ssl_58_best": "frozen SSL readout (ssl_58 d768)", "random": "frozen random encoder (control)"}
VIEW_COLOUR = {"forward_view": "#2a78d6", "reverse_view": "#eb6834"}
STORE_STYLE = {"old (cpg_v2)": dict(ls="--", marker="o", mfc="white"), "new (cpg_v3)": dict(ls="-", marker="o")}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (init, title) in zip(axes, PANELS.items()):
    rows = sorted([c for c in CELLS if c["init"] == init and c["arch"] == ARCH], key=lambda c: c["size"])
    for store, style in STORE_STYLE.items():
        for view, colour in VIEW_COLOUR.items():
            xs = [c["size"] for c in rows if store in c]; ys = [c[store][view] for c in rows if store in c]
            ax.plot(xs, ys, color=colour, label=f"{store}, {view.replace('_', ' ')}", **style)
    ax.set_xscale("log"); ax.set_title(title, fontsize=11, loc="left"); ax.set_xlabel("labelled windows"); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("val3 AUROC (rep 0)"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Fixing the CpG reverse view (defect A), same encoders: the reverse rows join the forward rows", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "by_view_ladder.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "by_view_ladder.svg", bbox_inches="tight")
print(f"wrote {OUT}/by_view_ladder.png/.svg")
