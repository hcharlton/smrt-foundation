"""m6A center-IPD floor, within-cell vs cross-cell.

Hypothesis: the no-model floor (rank rows by the raw center-T IPD value)
transfers across SMRT cells and platforms. Ranks a seeded row sample of
PS00109_2 (the 2.2 train cell), PS00109_3_val (the held-out 2.2 cell), and
Revio train by features[:, 4, 7] and reports AUROC / AUPR per dataset, next
to the score distributions and ROC / PR curves. (A full-file Revio run of
this ranking first surfaced the high floor: AUROC 0.9875 / AUPR 0.9089,
notebooks/6ma.ipynb.) The labels are themselves derived from IPD (GMM-filtered ipdSummary),
so a high floor is partly the label generator agreeing with itself; the
cross-cell delta is the honest part of the comparison. Reference point:
their supervised CNN scored cross-cell AP 0.859 (train-m6A-calling,
semi_train_2_2_chemistry.npz val_ap[0]).

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (m6a_ipd_floor_crosscell.svg / .png, stats.json) land beside this
script.

  python analysis/m6a_ipd_floor_crosscell/plot.py [--sample 2000000]
"""

import argparse
import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
M6A_DIR = ROOT / "data" / "00_raw" / "labeled" / "m6a"

CELLS = {
    "PS00109_2 (2.2 train cell)": M6A_DIR / "PS00109_2_npy",
    "PS00109_3 (2.2 held-out cell)": M6A_DIR / "PS00109_3_val_npy",
    "Revio train (m84008)": M6A_DIR / "Revio.GM12878.244.ec.6_train_npy",
}
SEED = 0
CHUNK = 1_048_576
REFERENCE_NOTE = ("reference: their supervised CNN cross-cell AP 0.859 "
                  "(train-m6A-calling, semi_train_2_2_chemistry.npz val_ap[0])")


def sample_center_ipd(src_dir, sample, seed):
    """Seeded row sample of (center IPD, label), gathered in one sequential scan."""
    features = np.load(src_dir / "features.npy", mmap_mode="r")
    labels = np.load(src_dir / "labels.npy")
    n = features.shape[0]
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, size=min(sample, n), replace=False))
    ipd = np.empty(len(idx), dtype=np.float64)
    out = 0
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        sel = idx[(idx >= start) & (idx < end)] - start
        if len(sel):
            ipd[out:out + len(sel)] = np.asarray(features[start:end, 4, 7])[sel]
            out += len(sel)
    return ipd, labels[idx]


def curve_frames(cell, ipd, y):
    fpr, tpr, _ = roc_curve(y, ipd)
    prec, rec, _ = precision_recall_curve(y, ipd)
    roc_df = pl.DataFrame({"cell": [cell] * len(fpr),
                           "fpr": fpr.astype(np.float64),
                           "tpr": tpr.astype(np.float64)})
    pr_df = pl.DataFrame({"cell": [cell] * len(prec),
                          "recall": rec.astype(np.float64),
                          "precision": prec.astype(np.float64)})
    return roc_df, pr_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2_000_000)
    args = parser.parse_args()

    stats, roc_frames, pr_frames, dist_frames = {}, [], [], []
    for cell, src in CELLS.items():
        ipd, y = sample_center_ipd(src, args.sample, SEED)
        auroc = roc_auc_score(y, ipd)
        aupr = average_precision_score(y, ipd)
        stats[cell] = {"n": int(len(y)), "pos_rate": float(y.mean()),
                       "auroc": float(auroc), "aupr": float(aupr)}
        print(f"{cell}: N={len(y):,} pos={y.mean():.4f} "
              f"AUROC={auroc:.4f} AUPR={aupr:.4f}")

        r, p = curve_frames(cell, ipd, y)
        roc_frames.append(r)
        pr_frames.append(p)
        # Codec values are discrete: exact per-value class-conditional density.
        dist_frames.append(
            pl.DataFrame({"cell": [cell] * len(y),
                          "ipd255": np.rint(ipd * 255).astype(np.int64),
                          "label": np.where(y, "m6A", "not m6A")})
            .group_by(["cell", "ipd255", "label"]).len()
            .with_columns((pl.col("len") / pl.col("len").sum().over(["cell", "label"]))
                          .alias("density")))

    stats_text = "\n".join(
        f"{cell}:  AUROC {s['auroc']:.4f}   AUPR {s['aupr']:.4f}   "
        f"(N={s['n']:,}, pos {s['pos_rate']:.1%})"
        for cell, s in stats.items())

    dist = alt.Chart(pl.concat(dist_frames)).mark_line(interpolate="step").encode(
        x=alt.X("ipd255:Q", title="center IPD (codec 0-255)"),
        y=alt.Y("density:Q", title="within-class density"),
        color=alt.Color("label:N", title=None),
        strokeDash=alt.StrokeDash("cell:N", title=None),
    ).properties(width=360, height=240, title="center-IPD distributions by class")

    roc = alt.Chart(pl.concat(roc_frames)).mark_line().encode(
        x=alt.X("fpr:Q", title="false positive rate"),
        y=alt.Y("tpr:Q", title="true positive rate"),
        color=alt.Color("cell:N", title=None),
    )
    diag = alt.Chart(pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})).mark_line(
        strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
    roc_text = alt.Chart(pl.DataFrame({"z": [0]})).mark_text(
        align="left", baseline="top", lineBreak="\n", fontSize=11, font="monospace",
    ).encode(x=alt.value(70), y=alt.value(150), text=alt.value(stats_text))
    roc_panel = (roc + diag + roc_text).properties(
        width=360, height=240, title="ROC, center IPD only")

    pr = alt.Chart(pl.concat(pr_frames)).mark_line(interpolate="step-after").encode(
        x=alt.X("recall:Q", title="recall"),
        y=alt.Y("precision:Q", title="precision", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("cell:N", title=None),
    )
    pr_text = alt.Chart(pl.DataFrame({"z": [0]})).mark_text(
        align="left", baseline="top", lineBreak="\n", fontSize=11, font="monospace",
    ).encode(x=alt.value(8), y=alt.value(150), text=alt.value(stats_text))
    pr_panel = (pr + pr_text).properties(
        width=360, height=240, title="precision-recall, center IPD only")

    chart = alt.hconcat(dist, roc_panel, pr_panel).properties(
        title=alt.TitleParams(
            "m6A floor: rank by raw center-T IPD, no model",
            subtitle=[f"seeded sample per cell (seed {SEED}), labels are "
                      "GMM/ipdSummary-derived so the floor is partly circular",
                      REFERENCE_NOTE],
        )
    ).configure_axis(grid=True)

    chart.save(str(OUT_DIR / "m6a_ipd_floor_crosscell.svg"))
    chart.save(str(OUT_DIR / "m6a_ipd_floor_crosscell.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump({"seed": SEED, "sample": args.sample, "cells": stats}, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_ipd_floor_crosscell.svg/.png and stats.json")


if __name__ == "__main__":
    main()
