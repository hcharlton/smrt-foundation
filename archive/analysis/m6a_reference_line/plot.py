"""m6A reference line: the fibertools final 2.2 CNN on our honest splits.

Hypothesis: their converged 2,737-param CNN, evaluated on our fiber-disjoint
val2/val3 and the cell2 external test, sits clearly above the no-model
center-IPD floor - the two lines bracket the discriminative range every m6A
figure should be read against, and the CNN numbers are the
overparameterization reference for the pilot classifiers. Their shipped
0.9996 AUPR came from fiber-leaky splits; these are the honest-split
replacements.

Both lines are computed EXACTLY on the same rows, per split, at natural
prevalence: the CNN from the reference_scores.parquet sidecars
(`gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`,
scripts/score_m6a_reference.py), the floor by ranking the same split's rows
by their center-IPD codec value read straight from the memmap shards
([:, center_index, kin1] - audit-verified identical to source
features[:, 4, 7]).

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_reference_line.svg / .png, stats.json) land beside this script.

  python analysis/m6a_reference_line/plot.py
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

DATASETS = {
    "m6a_2_2 (train cell)": {
        "root": ROOT / "data/01_processed/val_sets/m6a_2_2.memmap",
        "splits": ("val2", "val3"),
        "tag": "2.2",
    },
    "m6a_2_2_cell2 (external test)": {
        "root": ROOT / "data/01_processed/val_sets/m6a_2_2_cell2.memmap",
        "splits": ("test",),
        "tag": "cell2",
    },
}
MODEL_ORDER = ["reference CNN", "center-IPD floor"]
MODEL_COLORS = alt.Scale(domain=MODEL_ORDER, range=["#1f77b4", "#7f7f7f"])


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


def metrics(y, s):
    return {"n": int(len(y)), "pos_rate": float(np.mean(y)),
            "auroc": float(roc_auc_score(y, s)),
            "aupr": float(average_precision_score(y, s))}


def metric_panel(rows, metric, title, show_legend):
    """One metric across the held-out splits: CNN points vs floor ticks."""
    legend = alt.Legend(orient="bottom") if show_legend else None
    df = pl.DataFrame(rows).filter(pl.col("metric") == metric)
    cnn = df.filter(pl.col("model") == MODEL_ORDER[0])
    floor = df.filter(pl.col("model") == MODEL_ORDER[1])
    lo = 0.05 * (df["value"].min() // 0.05)
    x = alt.X("split:N", title=None, sort=None, axis=alt.Axis(labelAngle=0))
    y = alt.Y("value:Q", title=title, scale=alt.Scale(domain=[lo, 1.0]))
    color = alt.Color("model:N", title=None, scale=MODEL_COLORS,
                      sort=MODEL_ORDER, legend=legend)
    ticks = alt.Chart(floor).mark_tick(thickness=2, size=34).encode(
        x=x, y=y, color=color)
    tick_labels = alt.Chart(floor).mark_text(
        dx=26, align="left", fontSize=9, color="#7f7f7f").encode(
        x=x, y=y, text=alt.Text("value:Q", format=".4f"))
    points = alt.Chart(cnn).mark_circle(size=90).encode(x=x, y=y, color=color)
    labels = alt.Chart(cnn).mark_text(dx=10, align="left", fontSize=10).encode(
        x=x, y=y, text=alt.Text("value:Q", format=".4f"))
    return (ticks + tick_labels + points + labels).properties(
        width=240, height=240, title=title)


def main():
    stats = {"datasets": {}}
    rows = []
    for dataset, spec in DATASETS.items():
        path = spec["root"] / "reference_scores.parquet"
        if not path.exists():
            print(f"SKIP {dataset}: no reference_scores.parquet under "
                  f"{spec['root']} (run the refscores gwf targets first)")
            continue
        lf = pl.scan_parquet(path)
        stats["datasets"][dataset] = {}
        for split in spec["splits"]:
            df = lf.filter(pl.col("split") == split).select("label", "score").collect()
            cnn = metrics(df["label"].to_numpy(), df["score"].to_numpy())
            ipd, y = split_center_ipd(spec["root"], split)
            floor = metrics(y, ipd)
            assert floor["n"] == cnn["n"], (dataset, split, floor["n"], cnn["n"])
            stats["datasets"][dataset][split] = {"reference_cnn": cnn,
                                                 "center_ipd_floor": floor}
            print(f"{dataset} {split} (N={cnn['n']:,}, pos {cnn['pos_rate']:.1%}): "
                  f"CNN AUROC={cnn['auroc']:.4f} AUPR={cnn['aupr']:.4f} | "
                  f"floor AUROC={floor['auroc']:.4f} AUPR={floor['aupr']:.4f}")
            label = f"{split} ({spec['tag']})"
            for metric in ("auroc", "aupr"):
                rows.append({"split": label, "metric": metric,
                             "model": MODEL_ORDER[0], "value": cnn[metric]})
                rows.append({"split": label, "metric": metric,
                             "model": MODEL_ORDER[1], "value": floor[metric]})

    if not rows:
        raise SystemExit("no reference_scores.parquet found; nothing to plot")

    chart = alt.hconcat(
        metric_panel(rows, "aupr", "AUPR", show_legend=True),
        metric_panel(rows, "auroc", "AUROC", show_legend=False),
    ).properties(
        title=alt.TitleParams(
            "m6A reference line on honest splits",
            subtitle=["fibertools final 2.2 CNN vs the no-model center-IPD "
                      "floor, both exact per split at natural prevalence"],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_reference_line.svg"))
    chart.save(str(OUT_DIR / "m6a_reference_line.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_reference_line.svg/.png and stats.json")


if __name__ == "__main__":
    main()
