"""The probe's label budget: which milestone each budget selects, and how the budgets rank the milestones.

Reads only the four probe_<arch>.parquet files written by check.py (one row per milestone and budget;
a budget of n = n labelled windows per class to fit the probe and n per class to score it).

Per width and budget, in stats.json:
  argmax_step                   the milestone with the highest top-1, the recorded selection rule
  grid_positions_from_recorded  how many milestones of the grid lie between it and the recorded selection
  same_as_reference             whether it is the milestone the 250,000 budget selects on these windows
  spearman_top1 / _auroc        rank correlation of this budget's curve with the 250,000 curve
  reference_top1_lost / _auroc_lost
                                both choices scored by the 250,000 probe: its score at its own argmax
                                minus its score at this budget's argmax. Zero when the choice is the same;
                                small when the two milestones are equally good, however far apart.
  top1_at_recorded / _at_last   this budget's top-1 at the recorded selection and at the last milestone

The levels of the three budgets are not comparable: each scores on its own rows of val1. The order
of the milestones inside a budget is.

Figure: one panel per width, top-1 over pretraining steps, one line per budget, a ring on each
budget's argmax, a dashed line at the recorded selection.

Outputs stats.json and 5mc_probe_label_budget.png / .svg beside this script.
gwf target analysis_5mc_probe_label_budget_plot.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ARCHS = {"d128_L4": "d128", "d256_L8": "d256", "d512_L8": "d512", "d768_L8": "d768"}
REFERENCE = 250_000  # labelled windows per class of the recorded probe
COLOUR = {5_000: "#eb6834", 10_000: "#2a78d6", 250_000: "#52514e"}
PROBE = pl.concat([pl.read_parquet(OUT / f"probe_{arch}.parquet") for arch in ARCHS])
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.facecolor": "white", "axes.grid": False})


def best(curve):
    """The row of a curve with the highest top-1."""
    return curve.sort("top1", descending=True).row(0, named=True)


rows = []
fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
for ax, (arch, label) in zip(axes, ARCHS.items()):
    curves = PROBE.filter(pl.col("arch") == arch).sort("step")
    steps = curves["step"].unique(maintain_order=True).to_list()
    recorded = curves.filter(pl.col("recorded"))["step"][0]
    reference = curves.filter(pl.col("n_per_class") == REFERENCE)
    for n, colour in COLOUR.items():
        curve = curves.filter(pl.col("n_per_class") == n)
        chosen = best(curve)
        by_reference = reference.filter(pl.col("step") == chosen["step"]).row(0, named=True)  # the large probe's score of this choice
        rows.append({
            "arch": arch, "n_per_class": n, "milestones": len(steps),
            "recorded_step": recorded, "argmax_step": chosen["step"],
            "grid_positions_from_recorded": abs(steps.index(chosen["step"]) - steps.index(recorded)),
            "same_as_reference": chosen["step"] == best(reference)["step"],
            "top1_at_argmax": chosen["top1"], "auroc_at_argmax": chosen["auroc"],
            "top1_at_recorded": curve.filter(pl.col("recorded"))["top1"][0],
            "top1_at_last": curve["top1"][-1],
            "spearman_top1": float(spearmanr(curve["top1"], reference["top1"]).statistic),
            "spearman_auroc": float(spearmanr(curve["auroc"], reference["auroc"]).statistic),
            "reference_top1_lost": best(reference)["top1"] - by_reference["top1"],
            "reference_auroc_lost": best(reference)["auroc"] - by_reference["auroc"],
        })
        ax.plot(curve["step"] / 1e6, curve["top1"], color=colour, lw=1.2, marker="o", ms=2.5, label=f"{n:,} per class")
        ax.scatter([chosen["step"] / 1e6], [chosen["top1"]], s=70, facecolors="none", edgecolors=colour, linewidths=1.5)
    ax.axvline(recorded / 1e6, color="#8a8984", ls="--", lw=1)
    ax.set_title(f"{label}: {len(steps)} milestones, recorded selection {recorded / 1e6:.2f}M", loc="left")
    ax.set_xlabel("pretraining step (millions)")
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("probe top-1 on val1")
axes[0].legend(frameon=False, title="labelled windows to fit, and to score")
fig.suptitle("5mC probe on the corrected store: the milestone each label budget selects (ring = argmax of a budget, dashed = recorded selection)",
             fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "5mc_probe_label_budget.png", dpi=200); fig.savefig(OUT / "5mc_probe_label_budget.svg")

stats = {
    "question": "does a linear probe on few labels select the same pretraining checkpoint as the probe on 250,000 windows per class?",
    "selection_rule": "argmax of probe top-1 over the milestones",
    "reference_n_per_class": REFERENCE,
    "labelled_windows_spent": "4 n per budget of n: n per class to fit (train), n per class to score (val1)",
    "rows": rows,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(pl.DataFrame(rows))
print(f"wrote {OUT}/stats.json and 5mc_probe_label_budget.png/.svg")
