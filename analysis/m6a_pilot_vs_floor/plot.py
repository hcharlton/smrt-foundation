"""m6A classifiers vs the center-IPD floor and the reference CNN.

Hypothesis: the classifiers (m6a_grid_2_2: random vs ssl_58 init across
the data-scaling ladder, plus the full-budget frozen readout m6a_frozen_full
once its dumps land) sit inside the discriminative window that the no-model
center-IPD floor and the fibertools final 2.2 CNN bracket on full val3 at
natural prevalence - and the SSL-random gap, if any, is largest at small n
(the CpG grid's pattern).

Model points come from the collection parquet
data/02_analysis/pred_metrics.parquet (scripts/pred_collect.py over the
preds_val3 dumps, one row per dump with provenance; since 2026-09-07, no
run-dir globbing here). Dumps flagged non-natural (positive rate inside
0.35-0.65) are excluded with a warning: balanced AUPR is not commensurable
with the floor (the pre-registered rule, docs/fiberseq_m6a_dataset.md).
Replicated cells draw the mean with min-max whiskers. Floor = ranking the
same val3 rows by their center-IPD codec value straight from the shards;
reference = the reference_scores.parquet sidecar (row-level, read here).

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_pilot_vs_floor.svg / .png, stats.json) land beside this script.

  python analysis/m6a_pilot_vs_floor/plot.py
"""

import glob
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
EXPERIMENTS = {"m6a_grid_2_2": "", "m6a_frozen_full": " (frozen)"}  # experiment -> series suffix
M6A_ROOT = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SPLIT = "val3"

INIT_ORDER = ["ssl_58_best", "random", "ssl_58_best (frozen)", "random (frozen)"]
INIT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
FLOOR_COLOR = "#7f7f7f"
REF_COLOR = "#444444"


def load_pred_metrics():
    """Per-dump endpoint rows for the m6A experiments from the collection
    parquet: (series, arch, n, rep, auroc, aupr, n_rows, pos_rate), natural
    dumps only; the excluded keys are returned for the stats record."""
    if not PRED_METRICS.exists():
        raise SystemExit(f"{PRED_METRICS} absent - run pred_collect first")
    pm = (pl.read_parquet(PRED_METRICS)
            .filter((pl.col("split") == SPLIT) & pl.col("experiment").is_in(list(EXPERIMENTS))))
    suffix = pl.DataFrame({"experiment": list(EXPERIMENTS), "suffix": list(EXPERIMENTS.values())})
    pm = pm.join(suffix, on="experiment").with_columns((pl.col("init_name") + pl.col("suffix")).alias("series"))
    excluded = [f"{r['experiment']}/{r['init_name']}/{r['arch']}/n{r['size']}_r{r['rep']}"
                for r in pm.filter(~pl.col("natural")).iter_rows(named=True)]
    rows = pm.filter(pl.col("natural")).select(
        "series", "arch", pl.col("size").alias("n"), "rep", "auroc", pl.col("auprc").alias("aupr"),
        "n_rows", pl.col("prevalence").alias("pos_rate")).sort(["series", "arch", "n", "rep"])
    return rows, excluded


def metrics(y, s):
    return {"n": int(len(y)), "pos_rate": float(np.mean(y)),
            "auroc": float(roc_auc_score(y, s)),
            "aupr": float(average_precision_score(y, s))}


def split_center_ipd(root, split):
    """(scores, labels) for one split: center-IPD codec value per row."""
    with open(root / "pos" / split / "schema.json") as f:
        schema = json.load(f)
    center = schema["center_index"]
    vals, labels = [], []
    for label, leaf in ((1, "pos"), (0, "neg")):
        for p in sorted(glob.glob(str(root / leaf / split / "shard_*.npy"))):
            arr = np.load(p, mmap_mode="r")
            vals.append(np.asarray(arr[:, center, 1], dtype=np.float32))
            labels.append(np.full(arr.shape[0], label, dtype=np.int8))
    return np.concatenate(vals), np.concatenate(labels)


def metric_panel(combo_df, floor_val, ref_val, metric_name, title, sizes,
                 inits, show_legend):
    """One metric: series per init over train size, floor + reference rules."""
    legend = alt.Legend(orient="bottom") if show_legend else None
    color = alt.Color("init:N", title=None,
                      scale=alt.Scale(domain=inits,
                                      range=INIT_COLORS[:len(inits)]),
                      sort=inits, legend=legend)
    x = alt.X("n:Q", title="train size",
              scale=alt.Scale(type="log", padding=28),
              axis=alt.Axis(values=sizes, format="~s"))
    values = [floor_val] + combo_df["value"].to_list() \
        + ([ref_val] if ref_val is not None else [])
    lo = 0.05 * (min(values) // 0.05)
    y = alt.Y("value:Q", title=title, scale=alt.Scale(domain=[lo, 1.0]))

    lines = alt.Chart(combo_df).mark_line(point=True).encode(
        x=x, y=y, color=color)
    layers = []
    replicated = combo_df.filter(pl.col("n_reps") > 1)
    if replicated.height:  # min-max whiskers over reps
        layers.append(alt.Chart(replicated).mark_rule(strokeWidth=1.6).encode(
            x=x, y=alt.Y("value_min:Q", scale=alt.Scale(domain=[lo, 1.0])),
            y2="value_max:Q", color=color))
    layers.append(lines)
    # Value labels above the first series, below the second, so converging
    # points never overprint each other.
    for i, init in enumerate(inits):
        sub = combo_df.filter(pl.col("init") == init)
        if sub.height:
            layers.append(alt.Chart(sub).mark_text(
                dy=-11 if i == 0 else 15, fontSize=9,
            ).encode(x=x, y=y, text=alt.Text("value:Q", format=".4f")))

    rules = [("floor", floor_val, FLOOR_COLOR)]
    if ref_val is not None:
        rules.append(("their CNN", ref_val, REF_COLOR))
    for name, val, col in rules:
        rdf = pl.DataFrame({"value": [val], "label": [name]})
        layers.append(alt.Chart(rdf).mark_rule(
            strokeDash=[4, 4], color=col).encode(y=y))
        layers.append(alt.Chart(rdf).mark_text(
            align="left", baseline="bottom", dy=-3, fontSize=9, color=col,
        ).encode(x=alt.value(6), y=y, text="label:N"))
    return alt.layer(*layers).properties(width=320, height=250, title=title)


def main():
    per_rep, excluded = load_pred_metrics()
    stats = {"split": SPLIT, "source": str(PRED_METRICS.relative_to(ROOT)),
             "experiments": EXPERIMENTS, "combos": {}, "excluded": excluded}
    for key in excluded:
        print(f"EXCLUDED {key}: balanced dump; rerun its pred target with natural_val3")
    if per_rep.is_empty():
        raise SystemExit("every collected dump was excluded; nothing to plot")
    cells = (per_rep.group_by(["series", "arch", "n"])
                    .agg(pl.col("auroc").mean().alias("auroc"), pl.col("aupr").mean().alias("aupr"),
                         pl.col("auroc").min().alias("auroc_min"), pl.col("auroc").max().alias("auroc_max"),
                         pl.col("aupr").min().alias("aupr_min"), pl.col("aupr").max().alias("aupr_max"),
                         pl.len().alias("n_reps"))
                    .sort(["series", "arch", "n"]))
    rows = []
    for c in cells.iter_rows(named=True):
        key = f"{c['series']}/{c['arch']}/n{c['n']}"
        reps = per_rep.filter((pl.col("series") == c["series"]) & (pl.col("arch") == c["arch"])
                              & (pl.col("n") == c["n"]))
        stats["combos"][key] = {"n_reps": c["n_reps"], "auroc": c["auroc"], "aupr": c["aupr"],
                                "reps": reps.select("rep", "auroc", "aupr", "n_rows", "pos_rate").to_dicts()}
        print(f"{key}: AUROC={c['auroc']:.4f} AUPR={c['aupr']:.4f} (reps {c['n_reps']})")
        for metric in ("auroc", "aupr"):
            rows.append({"init": c["series"], "arch": c["arch"], "n": c["n"], "metric": metric,
                         "value": c[metric], "value_min": c[f"{metric}_min"],
                         "value_max": c[f"{metric}_max"], "n_reps": c["n_reps"]})

    ipd, yv = split_center_ipd(M6A_ROOT, SPLIT)
    floor = metrics(yv, ipd)
    stats["center_ipd_floor"] = floor
    print(f"floor ({SPLIT}): AUROC={floor['auroc']:.4f} AUPR={floor['aupr']:.4f}")

    ref = None
    sidecar = M6A_ROOT / "reference_scores.parquet"
    if sidecar.exists():
        df = (pl.scan_parquet(sidecar).filter(pl.col("split") == SPLIT)
              .select("label", "score").collect())
        ref = metrics(df["label"].to_numpy(), df["score"].to_numpy())
        stats["reference_cnn"] = ref
        print(f"reference CNN ({SPLIT}): AUROC={ref['auroc']:.4f} "
              f"AUPR={ref['aupr']:.4f}")
    else:
        print(f"note: {sidecar} absent - reference rule omitted")

    frame = pl.DataFrame(rows)
    archs = sorted(frame["arch"].unique())
    inits = [i for i in INIT_ORDER if i in set(frame["init"])] \
        + sorted(set(frame["init"]) - set(INIT_ORDER))
    sizes = sorted(frame["n"].unique())

    panels = []
    for mi, (metric, mtitle) in enumerate([("aupr", "AUPR"), ("auroc", "AUROC")]):
        for arch in archs:
            sub = frame.filter((pl.col("metric") == metric)
                               & (pl.col("arch") == arch))
            title = mtitle if len(archs) == 1 else f"{mtitle}, {arch}"
            panels.append(metric_panel(
                sub, floor[metric], ref[metric] if ref else None,
                metric, title, sizes, inits, show_legend=(mi == 0)))

    chart = alt.hconcat(*panels).properties(
        title=alt.TitleParams(
            "m6A classifiers vs floor",
            subtitle=[f"full {SPLIT}, natural prevalence; dashed rules: "
                      "center-IPD floor and fibertools final 2.2 CNN; "
                      "whiskers = min-max over reps"],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_pilot_vs_floor.svg"))
    chart.save(str(OUT_DIR / "m6a_pilot_vs_floor.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_pilot_vs_floor.svg/.png and stats.json")


if __name__ == "__main__":
    main()
