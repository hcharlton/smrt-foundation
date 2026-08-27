"""m6A reference line: the fibertools final 2.2 CNN on our honest splits.

Hypothesis: their converged 2,737-param CNN, evaluated on our fiber-disjoint
val2/val3 and the cell2 external test, sits clearly above the no-model
center-IPD floor - the two lines bracket the discriminative range every m6A
figure should be read against, and the CNN numbers are the
overparameterization check for d128_L4 (1.23M params, 449x larger).
Their shipped 0.9996 AUPR came from fiber-leaky splits; these are the
honest-split replacements.

Inputs are the reference_scores.parquet sidecars written by
`gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`
(scripts/score_m6a_reference.py). Metrics use every row of each split.
Floor values are the center-IPD ranking probe
(report/m6a_ipd_floor_crosscell, 2M-row samples of the full source files,
experiment_log 2026-08-26) - an approximation to the per-split floor.

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_reference_line.svg / .png, stats.json) land beside this script.

  python report/m6a_reference_line/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

# (dataset, memmap root, held-out splits, floor key)
DATASETS = {
    "m6a_2_2 (train cell)": {
        "root": ROOT / "data/01_processed/val_sets/m6a_2_2.memmap",
        "splits": ("val2", "val3"),
        "floor": "PS00109_2",
    },
    "m6a_2_2_cell2 (external test)": {
        "root": ROOT / "data/01_processed/val_sets/m6a_2_2_cell2.memmap",
        "splits": ("test",),
        "floor": "PS00109_3",
    },
}
# Center-IPD ranking, no model (report/m6a_ipd_floor_crosscell/stats.json).
FLOORS = {
    "PS00109_2": {"auroc": 0.9843, "aupr": 0.8632},
    "PS00109_3": {"auroc": 0.9838, "aupr": 0.8584},
}
MODEL_ORDER = ["reference CNN", "center-IPD floor"]
MODEL_COLORS = alt.Scale(domain=MODEL_ORDER, range=["#1f77b4", "#7f7f7f"])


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
    points = alt.Chart(cnn).mark_circle(size=90).encode(x=x, y=y, color=color)
    labels = alt.Chart(cnn).mark_text(dx=10, align="left", fontSize=10).encode(
        x=x, y=y, text=alt.Text("value:Q", format=".4f"))
    return (ticks + points + labels).properties(width=240, height=240,
                                                title=title)


def main():
    stats = {"floors": FLOORS, "datasets": {}}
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
            y = df["label"].to_numpy()
            s = df["score"].to_numpy()
            m = {"n": int(len(y)), "pos_rate": float(y.mean()),
                 "auroc": float(roc_auc_score(y, s)),
                 "aupr": float(average_precision_score(y, s))}
            stats["datasets"][dataset][split] = m
            print(f"{dataset} {split}: AUROC={m['auroc']:.4f} "
                  f"AUPR={m['aupr']:.4f} (N={m['n']:,}, pos {m['pos_rate']:.1%})")
            label = f"{split} ({'cell2' if 'cell2' in dataset else '2.2'})"
            for metric in ("auroc", "aupr"):
                rows.append({"split": label, "metric": metric,
                             "model": MODEL_ORDER[0], "value": m[metric]})
                rows.append({"split": label, "metric": metric,
                             "model": MODEL_ORDER[1],
                             "value": FLOORS[spec["floor"]][metric]})

    if not rows:
        raise SystemExit("no reference_scores.parquet found; nothing to plot")

    chart = alt.hconcat(
        metric_panel(rows, "aupr", "AUPR", show_legend=True),
        metric_panel(rows, "auroc", "AUROC", show_legend=False),
    ).properties(
        title=alt.TitleParams(
            "m6A reference line on honest splits",
            subtitle=["fibertools final 2.2 CNN scored on our fiber-disjoint "
                      "splits, vs the no-model center-IPD floor",
                      "floor values are full-file sample estimates "
                      "(report/m6a_ipd_floor_crosscell), not per-split"],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_reference_line.svg"))
    chart.save(str(OUT_DIR / "m6a_reference_line.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_reference_line.svg/.png and stats.json")


if __name__ == "__main__":
    main()
