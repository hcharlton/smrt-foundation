"""Monitor: do the endpoint scores written so far look like a label ladder should?

Reads every result.parquet under data/03_runs (the val3 score of the selected state) and draws, per
benchmark and width, the endpoint against the labels spent for the four series of the main design and
the tuned from-scratch baseline: mean over the replicates done so far, band from the lowest to the
highest replicate. What to look for: scores between 0.5 and 1, rising with labels, the pretrained
series above from scratch, narrow bands. A monitor of runs in flight, not a result: cells are
incomplete until the batch ends. Prints the tables and writes monitor_ladder.png beside this script.

  python analysis/monitor_ladder/plot.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "data/03_runs"
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
BENCHMARKS = {
    "cpg": ("5mC", "auroc", "val3 AUROC"),
    "m6a": ("m6A", "auprc", "val3 AUPRC"),
}  # the endpoint metric of each
SERIES = {  # (experiment suffix, init) -> label, colour, line style
    ("finetune", "random"): ("from scratch", "#4a3aa7", "-"),
    ("scratch_tuned", "random"): ("from scratch, searched recipe", "#4a3aa7", ":"),
    ("finetune", "ssl"): ("SSL fine-tuned", "#2a78d6", "-"),
    ("frozen", "ssl"): ("frozen SSL", "#eb6834", "-"),
    ("frozen", "random"): ("frozen random", "#888888", "-"),
}
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(14)
pl.Config.set_tbl_width_chars(170)

# ---- every scored selected state, with its series and its endpoint metric
df_result = (
    pl.scan_parquet(str(RUNS / "**/result.parquet"))
    .filter(pl.col("rule") == "selected")
    .select(
        "experiment",
        "benchmark",
        "arch",
        "init",
        "rung",
        "rung_labels",
        "labels_spent",
        "rep",
        "auroc",
        "auprc",
    )
    .collect()
    .with_columns(
        pl.col("experiment").str.replace(r"^(cpg|m6a)_", "").alias("kind"),
        pl.when(pl.col("benchmark") == "cpg")
        .then(pl.col("auroc"))
        .otherwise(pl.col("auprc"))
        .alias("endpoint"),
    )
)
df_main = df_result.filter(
    pl.struct("kind", "init").is_in([{"kind": k, "init": i} for k, i in SERIES])
)
print(
    f"selected states read: {df_result.height:,}; of the five series drawn: {df_main.height:,}"
)

df_cell = (
    df_main.group_by(
        "benchmark", "kind", "init", "arch", "rung", "rung_labels", "labels_spent"
    )
    .agg(
        pl.len().alias("n"),
        pl.col("endpoint").mean().alias("mean"),
        pl.col("endpoint").std().alias("sd"),
        pl.col("endpoint").min().alias("low"),
        pl.col("endpoint").max().alias("high"),
    )
    .sort("benchmark", "kind", "init", "arch", "rung_labels")
)
print("== mean endpoint per cell (n = replicates done so far)")
for (benchmark, kind, init), df_series in df_cell.group_by(
    "benchmark", "kind", "init", maintain_order=True
):
    print(f"{BENCHMARKS[benchmark][0]}, {SERIES[kind, init][0]}")
    print(
        df_series.with_columns(
            (
                pl.col("mean").round(4).cast(pl.String)
                + " ("
                + pl.col("n").cast(pl.String)
                + ")"
            ).alias("mean (n)")
        ).pivot(on="arch", index="rung", values="mean (n)")
    )

# ---- checks on the numbers
df_odd = df_result.filter(
    ~pl.col("endpoint").is_finite()
    | (pl.col("endpoint") < 0.5)
    | (pl.col("endpoint") > 1)
)
print(
    f"== endpoint not a number or outside 0.5 .. 1: {df_odd.height} of {df_result.height} selected states"
)
if df_odd.height:
    print(
        df_odd.select("experiment", "arch", "init", "rung", "rep", "endpoint").head(20)
    )
df_drop = (
    df_cell.filter(pl.col("n") >= 5)
    .with_columns(
        (
            pl.col("mean")
            - pl.col("mean").shift(1).over("benchmark", "kind", "init", "arch")
        ).alias("step")
    )
    .filter(pl.col("step") < -0.01)
)
print(
    f"== cells of at least 5 replicates whose mean is more than 0.01 below the rung before: {df_drop.height}"
)
if df_drop.height:
    print(
        df_drop.select(
            "benchmark",
            "kind",
            "init",
            "arch",
            "rung",
            "n",
            pl.col("mean").round(4),
            pl.col("step").round(4),
        )
    )

df_pairs = (
    df_main.filter((pl.col("kind") == "finetune") & (pl.col("init") == "ssl"))
    .join(
        df_main.filter((pl.col("kind") == "finetune") & (pl.col("init") == "random")),
        on=["benchmark", "arch", "rung", "rung_labels", "rep"],
        suffix="_scratch",
    )
    .with_columns((pl.col("endpoint") - pl.col("endpoint_scratch")).alias("lift"))
    .group_by("benchmark", "arch", "rung", "rung_labels")
    .agg(
        pl.len().alias("pairs"),
        pl.col("lift").mean().round(4).alias("mean_lift"),
        pl.col("lift").std().round(4).alias("sd_lift"),
        (pl.col("lift") > 0).sum().alias("positive"),
    )
    .sort("benchmark", "arch", "rung_labels")
    .drop("rung_labels")
)
print(
    "== SSL fine-tuned minus from scratch, paired by partition (the same label rows and seed)"
)
print(df_pairs)

# ---- styling, cosmetic only
plt.rcParams.update(
    {
        "font.size": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "axes.edgecolor": "#444444",
    }
)

fig, axes = plt.subplots(
    len(BENCHMARKS),
    len(ARCHS),
    figsize=(18, 8.5),
    sharex=True,
    sharey="row",
    squeeze=False,
)
for row, (benchmark, (title, _, ylabel)) in enumerate(BENCHMARKS.items()):
    for col, arch in enumerate(ARCHS):
        ax = axes[row][col]
        for (kind, init), (label, color, style) in SERIES.items():
            df_line = df_cell.filter(
                (pl.col("benchmark") == benchmark)
                & (pl.col("kind") == kind)
                & (pl.col("init") == init)
                & (pl.col("arch") == arch)
            )
            if df_line.height:
                ax.fill_between(
                    df_line["labels_spent"],
                    df_line["low"],
                    df_line["high"],
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )
                ax.plot(
                    df_line["labels_spent"],
                    df_line["mean"],
                    color=color,
                    linestyle=style,
                    marker="o",
                    markersize=3,
                    label=label,
                )
        ax.set_xscale("log")
        ax.set_title(f"{title}, {arch}", loc="left")
        if row == len(BENCHMARKS) - 1:
            ax.set_xlabel("labels spent (training half + selection half)")
        if col == 0:
            ax.set_ylabel(ylabel)
handles = {
    label: handle
    for ax in axes.flat
    for handle, label in zip(*ax.get_legend_handles_labels())
}
fig.legend(
    handles.values(),
    handles.keys(),
    loc="upper right",
    ncol=len(handles),
    frameon=False,
)
fig.suptitle(
    f"Endpoint of the selected state, runs done so far ({df_main.height:,}): mean, band = lowest to highest replicate",
    x=0.01,
    ha="left",
)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "monitor_ladder.png", dpi=500)
print(f"wrote {OUT / 'monitor_ladder.png'}")
