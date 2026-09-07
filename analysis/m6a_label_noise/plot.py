"""m6A suspect-label rates at t95, per split.

Hypothesis: the shipped GMM/ipdSummary labels carry quantifiable noise, and
the fibertools converged semi-supervised 2.2 CNN measures it: at t95 (their
min score with estimated precision >= 0.95) the suspect-positive rate
P(score < t95 | label=1) should land in the ~10-18% band their iteration
curves imply, with suspect negatives P(score >= t95 | label=0) below 1%.
Large deviations flag a conversion or threshold problem, not label noise.

Inputs are the reference_scores.parquet sidecars written by
`gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`
(scripts/score_m6a_reference.py); t95 comes from the parquet metadata.
Rates are computed over every row (no sampling).

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_label_noise.svg / .png, stats.json) land beside this script.

  python analysis/m6a_label_noise/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

DATASETS = {
    "m6a_2_2 (train cell)": ROOT / "data/01_processed/val_sets/m6a_2_2.memmap",
    "m6a_2_2_cell2 (external test)": ROOT / "data/01_processed/val_sets/m6a_2_2_cell2.memmap",
}
EXPECTED_NOTE = ("expected from their iteration curves: ~10-18% suspect "
                 "positives, <1% suspect negatives; deviations flag a "
                 "conversion or threshold problem")
KIND_ORDER = ["suspect positives", "suspect negatives"]
KIND_SCALE = alt.Scale(domain=KIND_ORDER, range=["#1f77b4", "#ff7f0e"])


def suspect_rates(lf, t95):
    """Per-split suspect rates over every row."""
    return (
        lf.group_by("split")
        .agg(
            pl.len().alias("n"),
            (pl.col("label") == 1).sum().alias("n_pos"),
            ((pl.col("score") < t95) & (pl.col("label") == 1)).sum()
            .alias("suspect_pos"),
            ((pl.col("score") >= t95) & (pl.col("label") == 0)).sum()
            .alias("suspect_neg"),
        )
        .with_columns(
            (pl.col("suspect_pos") / pl.col("n_pos")).alias("suspect_pos_rate"),
            (pl.col("suspect_neg") / (pl.col("n") - pl.col("n_pos")))
            .alias("suspect_neg_rate"),
        )
        .sort("split")
        .collect()
    )


def rates_panel(rates, dataset, show_legend):
    """One dataset's suspect rates: grouped bars with direct value labels."""
    long = rates.unpivot(
        on=["suspect_pos_rate", "suspect_neg_rate"],
        index=["split"], variable_name="kind", value_name="rate",
    ).with_columns(
        pl.col("kind").replace({
            "suspect_pos_rate": KIND_ORDER[0],
            "suspect_neg_rate": KIND_ORDER[1]}),
    )
    legend = alt.Legend(orient="bottom") if show_legend else None
    base = alt.Chart(long).encode(
        x=alt.X("split:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("kind:N", sort=KIND_ORDER),
        y=alt.Y("rate:Q", title="fraction of class",
                scale=alt.Scale(domain=[0, 0.25]),
                axis=alt.Axis(format="%")),
    )
    bars = base.mark_bar(width=18).encode(
        color=alt.Color("kind:N", title=None, scale=KIND_SCALE,
                        sort=KIND_ORDER, legend=legend))
    labels = base.mark_text(dy=-6, fontSize=9).encode(
        text=alt.Text("rate:Q", format=".2%"))
    return (bars + labels).properties(
        width=max(110, 70 * rates.height), height=240, title=dataset)


def main():
    stats = {"datasets": {}}
    panels = []
    for i, (dataset, root) in enumerate(DATASETS.items()):
        path = root / "reference_scores.parquet"
        if not path.exists():
            print(f"SKIP {dataset}: no reference_scores.parquet under {root} "
                  f"(run the refscores gwf targets first)")
            continue
        t95 = float(pl.read_parquet_metadata(path)["t95"])
        rates = suspect_rates(pl.scan_parquet(path), t95)
        panels.append(rates_panel(rates, dataset, show_legend=i == 0))
        stats["datasets"][dataset] = {"t95": t95,
                                      "suspect_rates": rates.to_dicts()}
        print(f"{dataset}: t95={t95:.6f}")
        print(rates)

    if not panels:
        raise SystemExit("no reference_scores.parquet found; nothing to plot")

    chart = alt.hconcat(*panels).properties(
        title=alt.TitleParams(
            "suspect labels at t95: fibertools final 2.2 CNN vs shipped labels",
            subtitle=["suspect positives: P(score < t95 | label m6A); "
                      "suspect negatives: P(score >= t95 | label not m6A)",
                      EXPECTED_NOTE],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_label_noise.svg"))
    chart.save(str(OUT_DIR / "m6a_label_noise.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_label_noise.svg/.png and stats.json")


if __name__ == "__main__":
    main()
