"""Monitor: does a run behave as it should between its first step and its selected state?

Reads the run, result and records tables under data/03_runs and draws four views of what happens inside
the runs done so far: (a) the selection half against val3, the same state scored on both (the gap that
label blocks from few molecules open); (b) where in the run the selected step falls; (c) the
selection-half AUROC and (d) the training loss over the evaluations of one experiment and width.
What to look for: gaps near zero in the main design, a loss that falls, a selection-half score that
rises and then flattens or turns, no curve that is flat at 0.5. A monitor of runs in flight, not a
result. Prints the tables and writes monitor_training.png beside this script.

  python analysis/monitor_training/plot.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "data/03_runs"
CURVES_OF = (
    "cpg_finetune",
    "d768_L8",
)  # the experiment and width whose curves panels c and d draw
CURVE_RUNGS = ["1k", "10k", "100k", "1M"]
pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(14)
pl.Config.set_tbl_width_chars(170)

# ---- a. the selected state on its selection half and on val3 (AUROC on both, both benchmarks)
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
        "rep",
        "sel_auroc_selected",
        "auroc",
    )
    .collect()
    .with_columns(
        pl.when(pl.col("experiment").str.contains("consecutive"))
        .then(pl.lit("consecutive"))
        .otherwise(pl.lit("spread"))
        .alias("layout"),
        (pl.col("sel_auroc_selected") - pl.col("auroc")).alias("gap"),
    )
)
df_gap = (
    df_result.filter(pl.col("init") != "random")
    .group_by("benchmark", "layout", "rung", "rung_labels")
    .agg(
        pl.len().alias("runs"),
        pl.col("gap").mean().alias("mean"),
        pl.col("gap").std().alias("sd"),
        pl.col("gap").min().alias("low"),
        pl.col("gap").max().alias("high"),
    )
    .sort("benchmark", "layout", "rung_labels")
)
print("== selection half minus val3, AUROC of the selected state, pretrained inits")
print(
    df_gap.select(
        "benchmark",
        "layout",
        "rung",
        "runs",
        pl.col("mean", "sd", "low", "high").round(4),
    )
)

# ---- b. where the selected step falls, as a share of the run's steps
df_run = (
    pl.scan_parquet(str(RUNS / "**/run.parquet"))
    .select(
        "experiment",
        "benchmark",
        "arch",
        "init",
        "recipe",
        "rung",
        "rung_labels",
        "rep",
        "total_steps",
        "selected_step",
        "milestone_step",
    )
    .collect()
    .with_columns((pl.col("selected_step") / pl.col("total_steps")).alias("share"))
)
df_share = (
    df_run.filter(
        pl.col("recipe").is_in(["stable", "frozen"])
        & ~pl.col("experiment").str.contains("consecutive")
    )
    .with_columns(
        pl.when(pl.col("init") == "random")
        .then(pl.lit("random init"))
        .otherwise(pl.lit("pretrained"))
        .alias("encoder")
    )
    .group_by("recipe", "encoder", "rung", "rung_labels")
    .agg(
        pl.len().alias("runs"),
        pl.col("share").median().alias("median"),
        pl.col("share").quantile(0.25).alias("q25"),
        pl.col("share").quantile(0.75).alias("q75"),
        (pl.col("selected_step") == pl.col("total_steps"))
        .mean()
        .alias("selected_is_last"),
    )
    .sort("recipe", "encoder", "rung_labels")
)
print("== selected step as a share of the run's steps, main design")
print(
    df_share.select(
        "recipe",
        "encoder",
        "rung",
        "runs",
        pl.col("median", "q25", "q75", "selected_is_last").round(3),
    )
)

# ---- the milestone the budgeted probe chose (init ssl), as a share of the pretraining run
last_step = {
    "d128_L4": 2_400_000,
    "d256_L8": 4_390_000,
    "d512_L8": 5_230_000,
    "d768_L8": 5_700_000,
}
df_milestone = (
    df_run.filter(pl.col("init") == "ssl")
    .with_columns(
        (
            pl.col("milestone_step")
            / pl.col("arch").replace_strict(last_step, return_dtype=pl.Float64)
        ).alias("position")
    )
    .group_by("benchmark", "arch")
    .agg(
        pl.len().alias("runs"),
        pl.col("milestone_step").n_unique().alias("distinct_milestones"),
        pl.col("position").median().round(2).alias("median_position"),
        (pl.col("position") > 0.99).mean().round(2).alias("chose_the_last"),
        (pl.col("position") < 0.26).mean().round(2).alias("chose_first_quarter"),
    )
    .sort("benchmark", "arch")
)
print(
    "== milestone chosen by the budgeted probe (16 candidates; position 1.0 = the last milestone)"
)
print(df_milestone)

# ---- c, d. the evaluations of one experiment and width: selection-half AUROC and training loss over the run
df_records = (
    pl.scan_parquet(str(RUNS / "**/records.parquet"))
    .filter(
        (pl.col("experiment") == CURVES_OF[0])
        & (pl.col("arch") == CURVES_OF[1])
        & pl.col("is_full_budget")
        & pl.col("rung").is_in(CURVE_RUNGS)
        & pl.col("init").is_in(["ssl", "random"])
    )
    .select(
        "init",
        "rung",
        "rung_labels",
        "rep",
        "eval_point",
        "step",
        "train_loss",
        "sel_auroc",
    )
    .collect()
    .with_columns(
        (pl.col("step") / pl.col("step").max().over("init", "rung", "rep")).alias(
            "progress"
        )
    )
)
df_curve = (
    df_records.group_by("init", "rung", "rung_labels", "eval_point")
    .agg(
        pl.col("rep").n_unique().alias("runs"),
        pl.col("progress").median(),
        pl.col("sel_auroc").median(),
        pl.col("train_loss").median(),
    )
    .sort("init", "rung_labels", "eval_point")
)
print(
    f"== evaluations read for the curves of {CURVES_OF[0]} {CURVES_OF[1]}: {df_records.height:,} rows"
)
print(
    df_curve.group_by("init", "rung", maintain_order=True).agg(
        pl.col("runs").max(),
        pl.len().alias("evaluations"),
        pl.col("train_loss").first().round(3).alias("loss_first"),
        pl.col("train_loss").last().round(3).alias("loss_last"),
        pl.col("sel_auroc").first().round(3).alias("auroc_first"),
        pl.col("sel_auroc").max().round(3).alias("auroc_best"),
        pl.col("sel_auroc").last().round(3).alias("auroc_last"),
    )
)
print(
    f"evaluations with a selection-half AUROC that is not a number: {df_records.filter(~pl.col('sel_auroc').is_finite()).height}"
)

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
GAP_STYLE = {
    ("cpg", "spread"): ("5mC, main design", "#2a78d6", "-"),
    ("cpg", "consecutive"): ("5mC, consecutive arm", "#2a78d6", "--"),
    ("m6a", "spread"): ("m6A, main design", "#eb6834", "-"),
    ("m6a", "consecutive"): ("m6A, consecutive arm", "#eb6834", "--"),
}
SHARE_STYLE = {
    ("stable", "pretrained"): ("fine-tuned, pretrained", "#2a78d6", "-"),
    ("stable", "random init"): ("fine-tuned, from scratch", "#4a3aa7", "-"),
    ("frozen", "pretrained"): ("frozen, pretrained", "#eb6834", "-"),
    ("frozen", "random init"): ("frozen, random", "#888888", "-"),
}
RUNG_COLOR = dict(zip(CURVE_RUNGS, ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]))

fig, ((ax_gap, ax_share), (ax_auroc, ax_loss)) = plt.subplots(2, 2, figsize=(16, 10.5))

for (benchmark, layout), (label, color, style) in GAP_STYLE.items():
    df_line = df_gap.filter(
        (pl.col("benchmark") == benchmark) & (pl.col("layout") == layout)
    )
    if df_line.height:
        ax_gap.fill_between(
            df_line["rung_labels"],
            df_line["mean"] - df_line["sd"].fill_null(0),
            df_line["mean"] + df_line["sd"].fill_null(0),
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax_gap.plot(
            df_line["rung_labels"],
            df_line["mean"],
            color=color,
            linestyle=style,
            marker="o",
            markersize=3,
            label=label,
        )
ax_gap.axhline(0, color="#444444", linewidth=0.8)
ax_gap.set_xscale("log")
ax_gap.set_xlabel("labels of the rung")
ax_gap.set_ylabel("selection-half AUROC minus val3 AUROC")
ax_gap.set_title(
    "a. selection half minus val3, selected state (mean, band = 1 SD; pretrained inits)",
    loc="left",
)
ax_gap.legend(frameon=False)

for (recipe, encoder), (label, color, style) in SHARE_STYLE.items():
    df_line = df_share.filter(
        (pl.col("recipe") == recipe) & (pl.col("encoder") == encoder)
    )
    if df_line.height:
        ax_share.fill_between(
            df_line["rung_labels"],
            df_line["q25"],
            df_line["q75"],
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax_share.plot(
            df_line["rung_labels"],
            df_line["median"],
            color=color,
            linestyle=style,
            marker="o",
            markersize=3,
            label=label,
        )
ax_share.set_xscale("log")
ax_share.set_yscale("log")
ax_share.set_xlabel("labels of the rung")
ax_share.set_ylabel("selected step / steps of the run")
ax_share.set_title(
    "b. where the selected step falls (median, band = quartiles)", loc="left"
)
ax_share.legend(frameon=False)

for ax, column, ylabel, title in (
    (
        ax_auroc,
        "sel_auroc",
        "selection-half AUROC",
        "c. selection-half AUROC over the run (median over runs)",
    ),
    (
        ax_loss,
        "train_loss",
        "training loss",
        "d. training loss over the run (median over runs)",
    ),
):
    for (init, rung), df_line in df_curve.group_by("init", "rung", maintain_order=True):
        ax.plot(
            df_line["progress"],
            df_line[column],
            color=RUNG_COLOR[rung],
            linestyle="-" if init == "ssl" else "--",
            label=f"{rung}, {'SSL' if init == 'ssl' else 'from scratch'} ({df_line['runs'].max()} runs)",
        )
    ax.set_xscale("log")
    ax.set_xlabel("step / steps of the run")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)

fig.suptitle(
    f"Inside the runs done so far ({df_run.height:,}). Panels c and d: {CURVES_OF[0]} {CURVES_OF[1]}, solid = SSL init, dashed = from scratch",
    x=0.01,
    ha="left",
)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "monitor_training.png", dpi=500)
print(f"wrote {OUT / 'monitor_training.png'}")
