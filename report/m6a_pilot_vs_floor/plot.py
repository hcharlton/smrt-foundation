"""m6A pilot classifiers vs the center-IPD floor and the reference CNN.

Hypothesis: the pilot classifiers (m6a_grid_2_2, formerly m6a_pilot_2_2:
random vs ssl_58 init
across the data-scaling ladder) land inside the discriminative window that
the no-model center-IPD floor and the fibertools final 2.2 CNN bracket on
full val3 at natural prevalence - and the SSL-random gap, if any, is
largest at small n (the CpG grid's pattern).

DISCOVERY-DRIVEN: globs the experiment dir for natural-prevalence
preds_val3.parquet dumps (written by the pred_m6a_grid_2_2_* gwf targets),
so extending the config later extends this figure with no edits. A dump
whose positive rate looks balanced (0.35-0.65) is excluded with a warning:
balanced AUPR is not commensurable with the floor (the pre-registered rule,
docs/fiberseq_m6a_dataset.md). Floor = ranking the same val3 rows by their
center-IPD codec value straight from the shards; reference = the
reference_scores.parquet sidecar.

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_pilot_vs_floor.svg / .png, stats.json) land beside this script.

  python report/m6a_pilot_vs_floor/plot.py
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

EXP_DIR = ROOT / "scripts/experiments/m6a_grid_2_2"  # renamed from m6a_pilot_2_2
M6A_ROOT = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SPLIT = "val3"

INIT_ORDER = ["ssl_58_best", "random"]
INIT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
FLOOR_COLOR = "#7f7f7f"
REF_COLOR = "#444444"


def discover_preds(exp_dir):
    """{(init, arch, n): path} for every combo dump under the experiment."""
    combos = {}
    for p in sorted(glob.glob(str(exp_dir / "*" / "*" / "n*" / "preds_val3.parquet"))):
        parts = Path(p).parts
        init, arch, n = parts[-4], parts[-3], int(parts[-2][1:])
        combos[(init, arch, n)] = p
    return combos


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
    # Value labels above the first series, below the second, so converging
    # points never overprint each other.
    layers = [lines]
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
    combos = discover_preds(EXP_DIR)
    if not combos:
        raise SystemExit(f"no preds_val3.parquet under {EXP_DIR}/*/*/n*/ - "
                         f"run the pred_m6a_grid_2_2_* targets first")

    stats = {"split": SPLIT, "combos": {}, "excluded": []}
    rows = []
    for (init, arch, n), path in sorted(combos.items()):
        df = pl.scan_parquet(path).select("label", "prob").collect()
        m = metrics(df["label"].to_numpy(), df["prob"].to_numpy())
        key = f"{init}/{arch}/n{n}"
        if 0.35 < m["pos_rate"] < 0.65:
            print(f"EXCLUDED {key}: pos rate {m['pos_rate']:.2f} looks "
                  f"balanced; rerun its pred target with natural_val3")
            stats["excluded"].append(key)
            continue
        stats["combos"][key] = m
        print(f"{key}: AUROC={m['auroc']:.4f} AUPR={m['aupr']:.4f} "
              f"(N={m['n']:,}, pos {m['pos_rate']:.1%})")
        for metric in ("auroc", "aupr"):
            rows.append({"init": init, "arch": arch, "n": n,
                         "metric": metric, "value": m[metric]})
    if not rows:
        raise SystemExit("every discovered dump was excluded; nothing to plot")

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
            "m6A pilot vs floor",
            subtitle=[f"full {SPLIT}, natural prevalence; dashed rules: "
                      "center-IPD floor and fibertools final 2.2 CNN"],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_pilot_vs_floor.svg"))
    chart.save(str(OUT_DIR / "m6a_pilot_vs_floor.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_pilot_vs_floor.svg/.png and stats.json")


if __name__ == "__main__":
    main()
