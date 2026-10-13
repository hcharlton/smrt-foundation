"""m6A reference-score distributions by label class.

Hypothesis: the fibertools final 2.2 CNN separates our shipped label classes
into a bimodal score distribution, with the label-noise mass visible as
m6A-labeled rows piled below t95 (their min score with estimated precision
>= 0.95) and near-zero not-m6A mass above it. The shape, not a summary rate,
is the sanity check that t95 cuts through a genuine low-density region
rather than the shoulder of a unimodal blob.

Inputs are the reference_scores.parquet sidecars written by
`gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`
(scripts/score_m6a_reference.py); t95 comes from the parquet metadata.
Histograms use a seeded row sample per dataset.

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_reference_scores_dist.svg / .png, stats.json) land beside this
script.

  python analysis/m6a_reference_scores_dist/plot.py [--sample 2000000]
"""

import argparse
import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

DATASETS = {
    "m6a_2_2 (train cell)": ROOT / "data/01_processed/val_sets/m6a_2_2.memmap",
    "m6a_2_2_cell2 (external test)": ROOT / "data/01_processed/val_sets/m6a_2_2_cell2.memmap",
}
SEED = 0
N_BINS = 50
CLASS_SCALE = alt.Scale(domain=["m6A", "not m6A"],
                        range=["#1f77b4", "#ff7f0e"])


def score_histogram(path, sample, seed):
    """Within-class score densities from a seeded row sample."""
    lf = pl.scan_parquet(path)
    n = lf.select(pl.len()).collect().item()
    df = lf.select("label", "score").collect().sample(n=min(sample, n), seed=seed)
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    frames = []
    for cls, mask in (("m6A", df["label"] == 1), ("not m6A", df["label"] == 0)):
        counts, _ = np.histogram(df.filter(mask)["score"].to_numpy(), bins=edges)
        frames.append(pl.DataFrame({
            "score": centers[counts > 0],
            "density": counts[counts > 0] / counts.sum(),
            "class": [cls] * int((counts > 0).sum()),
        }))
    return pl.concat(frames), int(df.height)


def hist_panel(hist, t95, dataset, show_legend):
    """One dataset's score distributions: two step lines + the t95 rule."""
    legend = alt.Legend(orient="bottom") if show_legend else None
    lines = alt.Chart(hist).mark_line(interpolate="step").encode(
        x=alt.X("score:Q", title="reference CNN m6A probability",
                scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("density:Q", title="within-class density",
                scale=alt.Scale(type="log")),
        color=alt.Color("class:N", title=None, scale=CLASS_SCALE, legend=legend),
    )
    rule = alt.Chart(pl.DataFrame({"t95": [t95]})).mark_rule(
        strokeDash=[4, 4], color="gray").encode(x="t95:Q")
    rule_label = alt.Chart(pl.DataFrame({"t95": [t95]})).mark_text(
        text="t95", dy=-6, dx=12, color="gray", fontSize=10,
    ).encode(x="t95:Q", y=alt.value(0))
    return (lines + rule + rule_label).properties(
        width=350, height=250, title=dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2_000_000,
                        help="seeded row sample per dataset")
    args = parser.parse_args()

    stats = {"seed": SEED, "sample": args.sample, "n_bins": N_BINS,
             "datasets": {}}
    panels = []
    for i, (dataset, root) in enumerate(DATASETS.items()):
        path = root / "reference_scores.parquet"
        if not path.exists():
            print(f"SKIP {dataset}: no reference_scores.parquet under {root} "
                  f"(run the refscores gwf targets first)")
            continue
        t95 = float(pl.read_parquet_metadata(path)["t95"])
        hist, n_sampled = score_histogram(path, args.sample, SEED)
        panels.append(hist_panel(hist, t95, dataset, show_legend=i == 0))
        stats["datasets"][dataset] = {"t95": t95, "n_sampled": n_sampled}
        print(f"{dataset}: t95={t95:.6f}, {n_sampled:,} rows sampled")

    if not panels:
        raise SystemExit("no reference_scores.parquet found; nothing to plot")

    chart = alt.hconcat(*panels).properties(
        title=alt.TitleParams(
            "reference scores by our label class",
            subtitle=[f"fibertools final 2.2 CNN; seeded row sample per "
                      f"dataset (seed {SEED}); log density"],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_reference_scores_dist.svg"))
    chart.save(str(OUT_DIR / "m6a_reference_scores_dist.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_reference_scores_dist.svg/.png and stats.json")


if __name__ == "__main__":
    main()
