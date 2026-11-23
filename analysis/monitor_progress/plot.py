"""Monitor: is the batch writing every run it registered, with every file, and how fast?

Compares the registry (smrt_foundation/config.py: the runs that should exist) with the run folders under
data/03_runs (those that do). A run is done when its run.json is there, the file a run writes last.
Reads only what is on disk, so it can be rerun at any time while the batch is in flight. Prints the
tables and writes monitor_progress.png beside this script.

  python analysis/monitor_progress/plot.py
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from smrt_foundation import config

RUNS = ROOT / config.RUN_ROOT
RUNGS = list(config.LADDER.rungs)
pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(12)
pl.Config.set_tbl_width_chars(160)

# ---- the runs the registry expects, with the files each must write
expected = []
for experiment in config.EXPERIMENTS.values():
    for run in config.runs(experiment):
        files = ["run.json", "records.parquet", "run.parquet"]
        files += ["probe.parquet"] if run.init.rule == "probe" else []
        files += ["result.parquet"] if experiment.scored_rules else []
        files += [f"ckpt_{rule}.pt" for rule in experiment.checkpoint_rules]
        expected.append(
            {
                "experiment": experiment.name,
                "arch": run.arch.name,
                "init": run.init.name,
                "rung": run.rung,
                "queue": experiment.resources[run.rung]["partition"],
                "dir": str(ROOT / config.run_dir(run)),
                "files": files,
                "n_scored": len(experiment.scored_rules),
            }
        )
df_expected = pl.DataFrame(expected)

# ---- what is on disk: one walk over the run folders
on_disk = {root: set(files) for root, _, files in os.walk(RUNS) if files}
found = [on_disk.get(d, set()) for d in df_expected["dir"]]
df_runs = df_expected.with_columns(
    pl.Series("started", [bool(f) for f in found]),
    pl.Series("done", ["run.json" in f for f in found]),
    pl.Series(
        "missing",
        [
            sorted(set(need) - f) if "run.json" in f else []
            for need, f in zip(df_expected["files"], found)
        ],
    ),
    pl.Series(
        "finished_at",
        [
            os.path.getmtime(f"{d}/run.json") if "run.json" in f else None
            for d, f in zip(df_expected["dir"], found)
        ],
    ),
)
unregistered = sorted(
    set(d for d, f in on_disk.items() if "run.json" in f) - set(df_expected["dir"])
)

df_progress = (
    df_runs.group_by("experiment", maintain_order=True)
    .agg(
        pl.len().alias("registered"),
        pl.col("done").sum().alias("done"),
        (pl.col("started") & ~pl.col("done")).sum().alias("folder_without_run_json"),
        (pl.col("missing").list.len() > 0).sum().alias("done_but_file_missing"),
    )
    .with_columns(
        (100 * pl.col("done") / pl.col("registered")).round(1).alias("percent")
    )
)
print("== runs done against the registry")
print(df_progress)
print(
    f"total: {df_runs['done'].sum():,} of {df_runs.height:,} runs done; run folders outside the registry: {len(unregistered)}"
)
if df_runs.filter(pl.col("missing").list.len() > 0).height:
    print("== done runs with an expected file missing")
    print(df_runs.filter(pl.col("missing").list.len() > 0).select("dir", "missing"))

# ---- the tables themselves: one scan each over every run folder
df_run = (
    pl.scan_parquet(str(RUNS / "**/run.parquet"))
    .select(
        "experiment",
        "arch",
        "init",
        "rung",
        "rung_labels",
        "rep",
        "recipe",
        "total_steps",
        "selected_step",
        "sel_auroc_selected",
        "wall_seconds",
        "device",
        "git_hash",
        "git_dirty",
    )
    .collect()
)
df_result = (
    pl.scan_parquet(str(RUNS / "**/result.parquet"))
    .select(
        "experiment",
        "arch",
        "init",
        "rung",
        "rep",
        "rule",
        "subset",
        "n_rows",
        "auroc",
        "auprc",
    )
    .collect()
)

print(
    "== run.parquet: rows, code version and device (git_dirty: a tracked file differed from the commit when the run started)"
)
print(
    df_run.group_by("git_hash", "git_dirty", "device")
    .agg(pl.len().alias("runs"))
    .sort("runs", descending=True)
)
df_scored = df_result.group_by("experiment", "arch", "init", "rung", "rep").agg(
    pl.len().alias("rows")
)
df_rows = (
    df_runs.filter(pl.col("done") & (pl.col("n_scored") > 0))
    .group_by("experiment")
    .agg(pl.len().alias("done_scored_runs"), pl.col("n_scored").first())
)
df_rows = df_rows.join(
    df_scored.group_by("experiment").agg(
        pl.len().alias("runs_with_result"),
        pl.col("rows").min().alias("rows_min"),
        pl.col("rows").max().alias("rows_max"),
    ),
    on="experiment",
    how="left",
)
print("== result.parquet: every scored run has one row per scored state (n_scored)")
print(df_rows.sort("experiment"))
df_bad = df_result.filter(
    ~pl.col("auroc").is_finite()
    | ~pl.col("auprc").is_finite()
    | (pl.col("n_rows") != 1_000_000)
)
print(
    f"result rows with a metric that is not a number or a subset that is not 1,000,000 rows: {df_bad.height} of {df_result.height}"
)
print(
    f"runs whose selection-half AUROC is not a number: {df_run.filter(~pl.col('sel_auroc_selected').is_finite()).height} of {df_run.height}"
)

# ---- pace: runs finished per queue, and a crude projection from the last 6 hours
now = time.time()
df_done = df_runs.filter(pl.col("done"))
df_pace = (
    df_runs.group_by("queue")
    .agg(
        pl.len().alias("registered"),
        pl.col("done").sum().alias("done"),
        (pl.col("finished_at") > now - 6 * 3600).sum().alias("last_6h"),
        (pl.col("finished_at") > now - 24 * 3600).sum().alias("last_24h"),
    )
    .with_columns((pl.col("registered") - pl.col("done")).alias("left"))
    .with_columns(
        (pl.col("left") / (pl.col("last_6h") / 6) / 24)
        .round(1)
        .alias("days_left_at_6h_pace")
    )
    .sort("queue")
)
print(
    "== pace by queue (the projection counts runs, and the runs still to come are longer than those done)"
)
print(df_pace)

df_wall = (
    df_run.filter(pl.col("recipe").is_in(["stable", "frozen"]))
    .group_by("recipe", "arch", "rung", "rung_labels")
    .agg(pl.len().alias("runs"), pl.col("wall_seconds").median().alias("median_s"))
    .sort("recipe", "arch", "rung_labels")
)
print(
    "== median seconds inside a run (run.parquet wall_seconds), by recipe, width and rung"
)
print(df_wall.pivot(on="arch", index=["recipe", "rung"], values="median_s"))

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
QUEUE_COLOR = {"gpu-short": "#2a78d6", "gpu-h200": "#eb6834"}
ARCH_COLOR = {
    "d128_L4": "#9ecae1",
    "d256_L8": "#4292c6",
    "d512_L8": "#2171b5",
    "d768_L8": "#08306b",
}

fig, (ax_time, ax_grid, ax_wall) = plt.subplots(
    1, 3, figsize=(19, 8), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]}
)

# a. runs finished over time, per queue
for queue, color in QUEUE_COLOR.items():
    times = np.sort(df_done.filter(pl.col("queue") == queue)["finished_at"].to_numpy())
    total = df_runs.filter(pl.col("queue") == queue).height
    if len(times):
        ax_time.step(
            [datetime.fromtimestamp(t) for t in times],
            np.arange(1, len(times) + 1),
            where="post",
            color=color,
            label=f"{queue}: {len(times):,} of {total:,}",
        )
    ax_time.axhline(total, color=color, linestyle="--", linewidth=0.8)
ax_time.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
ax_time.set_yscale("log")
ax_time.set_xlabel("time run.json was written")
ax_time.set_ylabel("runs finished (dashed: registered)")
ax_time.set_title("a. runs finished over time", loc="left")
ax_time.legend(loc="lower right", frameon=False)

# b. share of each (experiment, width, rung) that is done
rows = [(e, a) for e in config.EXPERIMENTS for a in config.ARCHS]
df_cell = df_runs.group_by("experiment", "arch", "rung").agg(
    pl.col("done").mean().alias("share")
)
share = {(e, a, r): s for e, a, r, s in df_cell.iter_rows()}
grid = np.array([[share.get((e, a, r), np.nan) for r in RUNGS] for e, a in rows])
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("#eeeeee")
image = ax_grid.imshow(
    np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect="auto"
)
ax_grid.set_xticks(range(len(RUNGS)), RUNGS, rotation=90)
ax_grid.set_yticks(range(len(rows)), [f"{e} {a}" for e, a in rows], fontsize=6)
ax_grid.grid(False)
ax_grid.set_title(
    "b. share of the registered runs done (grey: not registered)", loc="left"
)
fig.colorbar(image, ax=ax_grid, fraction=0.04, pad=0.02)

# c. seconds inside a run, by rung
for (recipe, arch), df_line in df_wall.group_by("recipe", "arch", maintain_order=True):
    ax_wall.plot(
        df_line["rung_labels"],
        df_line["median_s"],
        color=ARCH_COLOR[arch],
        linestyle="-" if recipe == "stable" else "--",
        marker="o",
        markersize=3,
        label=f"{recipe} {arch}",
    )
ax_wall.set_xscale("log")
ax_wall.set_yscale("log")
ax_wall.set_xlabel("labels of the rung")
ax_wall.set_ylabel("median wall seconds of a run")
ax_wall.set_title(
    "c. time inside a run (solid: fine-tuned, dashed: frozen)", loc="left"
)
ax_wall.legend(frameon=False, fontsize=7, ncol=2)

fig.suptitle(
    f"Batch progress, {time.strftime('%Y-%m-%d %H:%M')}: {df_runs['done'].sum():,} of {df_runs.height:,} runs done",
    x=0.01,
    ha="left",
)
fig.tight_layout()
fig.savefig(OUT / "monitor_progress.png", dpi=500)
print(f"wrote {OUT / 'monitor_progress.png'}")
