"""The m6A endpoint ranked by the stored prob column against the same dump ranked by its logit.

Reads only saturation.parquet (one row per natural-prevalence val3 dump, written by check.py).

Left: per dump, AUPR ranked by logit minus AUPR ranked by prob, against the share of the dump's positives that
carry prob = 1.0 exactly (logit >= 16.64 in float32). A dump with no saturated row sits at the origin; the loss
grows with the share because the whole tie group is scored at one precision.
Right, one panel per architecture: the level ladder of the three Fig 3 series, mean over replicates, ranked by
logit (filled, solid) and by prob (hollow, dashed; the collected value that Fig 3 draws today).

Outputs m6a_prob_saturation.png / .svg beside this script.
gwf target analysis_m6a_prob_saturation_plot.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

OUT = Path(__file__).resolve().parent
DUMPS = pl.read_parquet(OUT / "saturation.parquet")
COLOUR = {"frozen SSL": "#eb6834", "frozen random": "#8a8984", "from scratch": "#4a3aa7", "SSL fine-tuned": "#2a78d6"}
FIG3_SERIES = ["frozen SSL", "SSL fine-tuned", "from scratch"]
ARCHS = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.facecolor": "white", "axes.grid": False})

fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1]}, constrained_layout=True)

ax = axes[0]
for series, colour in COLOUR.items():
    d = DUMPS.filter(pl.col("series") == series)
    ax.scatter(d["share_positives_prob_is_1"], d["aupr_logit_minus_prob"], s=14, color=colour, label=f"{series} ({d.height} dumps)")
ax.set_title(f"per dump: what the tie group costs ({DUMPS.height} dumps)", loc="left")
ax.set_xlabel("share of positives with prob = 1.0 exactly (logit >= 16.64)"); ax.set_ylabel("val3 AUPR ranked by logit minus ranked by prob")
ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper left")

levels = DUMPS.group_by("series", "arch", "size").agg(pl.col("aupr_prob").mean(), pl.col("aupr_logit").mean()).sort("size")
for ax, (arch, label) in zip(axes[1:], ARCHS.items()):
    for series in FIG3_SERIES:
        d = levels.filter((pl.col("series") == series) & (pl.col("arch") == arch))
        x = [LADDER.index(n) for n in d["size"]]
        ax.plot(x, d["aupr_prob"], color=COLOUR[series], ls="--", lw=1, marker="o", ms=5, mfc="white", label=f"{series}, ranked by prob (collected)")
        ax.plot(x, d["aupr_logit"], color=COLOUR[series], lw=1.4, marker="o", ms=4, label=f"{series}, ranked by logit")
    ax.set_title(label, loc="left"); ax.set_xticks(range(len(LADDER))); ax.set_xticklabels(["1k", "5k", "10k", "100k", "8M"])
    ax.set_xlabel("labelled windows"); ax.set_ylim(0.76, 1.0)
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
axes[1].set_ylabel("val3 AUPR at natural prevalence, mean over replicates")
axes[4].legend(frameon=False, loc="lower right")
fig.suptitle("m6A endpoint: the stored float32 prob column ties at 1.0; the logit column of the same dump does not", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "m6a_prob_saturation.png", dpi=200); fig.savefig(OUT / "m6a_prob_saturation.svg")
print(f"wrote {OUT}/m6a_prob_saturation.png/.svg")
