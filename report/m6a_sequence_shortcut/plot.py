"""m6A sequence-composition shortcut.

Hypothesis: because negatives are nucleosome-interior A/T and positives sit
in accessible chromatin, the two classes differ in local sequence
composition, so a sequence-only model scores above chance without reading
any kinetics. Quantifies the shortcut on a seeded row sample of PS00109_2:
a logistic regression on the one-hot window sequence (15 positions x 4
bases), fit and evaluated on disjoint fiber sets, next to the per-offset
base-frequency difference between classes. Offset 0 is the center T
(constant in both classes by construction).

Self-contained: plain python + polars + altair (vegafusion transformer) +
sklearn. Outputs (m6a_sequence_shortcut.svg / .png, stats.json) land beside
this script.

  python report/m6a_sequence_shortcut/plot.py [--sample 2000000]
"""

import argparse
import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
SRC = ROOT / "data" / "00_raw" / "labeled" / "m6a" / "PS00109_2_npy"

SEED = 0
CHUNK = 262_144
WINDOW = 15
BASES = ["A", "C", "G", "T"]
TRAIN_FIBER_FRAC = 0.8


def sample_rows(sample, seed):
    """Seeded row sample of (tokens, label, fiber), one sequential scan each."""
    features = np.load(SRC / "features.npy", mmap_mode="r")
    labels = np.load(SRC / "labels.npy")
    fibers_mm = np.load(SRC / "fibers.npy", mmap_mode="r")
    n = features.shape[0]
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, size=min(sample, n), replace=False))

    tokens = np.empty((len(idx), WINDOW), dtype=np.int8)
    out = 0
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        sel = idx[(idx >= start) & (idx < end)] - start
        if len(sel):
            block = np.asarray(features[start:end, 0:4, :])[sel]
            tokens[out:out + len(sel)] = np.argmax(block, axis=1)
            out += len(sel)

    fibers = np.empty(len(idx), dtype=fibers_mm.dtype)
    out = 0
    for start in range(0, n, 4_194_304):
        end = min(start + 4_194_304, n)
        sel = idx[(idx >= start) & (idx < end)] - start
        if len(sel):
            fibers[out:out + len(sel)] = np.asarray(fibers_mm[start:end])[sel]
            out += len(sel)
    return tokens, labels[idx], fibers


def fiber_masks(fibers, seed):
    uniq, inv = np.unique(fibers, return_inverse=True)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    n_train = int(len(uniq) * TRAIN_FIBER_FRAC)
    is_train_fiber = np.zeros(len(uniq), dtype=bool)
    is_train_fiber[perm[:n_train]] = True
    train = is_train_fiber[inv]
    return train, ~train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2_000_000)
    args = parser.parse_args()

    tokens, y, fibers = sample_rows(args.sample, SEED)
    train, val = fiber_masks(fibers, SEED)

    onehot = (tokens[:, None, :] == np.arange(4, dtype=np.int8)[None, :, None])
    X = onehot.reshape(len(tokens), 4 * WINDOW).astype(np.float32)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X[train], y[train])
    score = clf.predict_proba(X[val])[:, 1]
    auroc = roc_auc_score(y[val], score)
    aupr = average_precision_score(y[val], score)
    print(f"sequence-only logistic: AUROC={auroc:.4f} AUPR={aupr:.4f} "
          f"(train {train.sum():,} rows, val {val.sum():,} rows, "
          f"val pos {y[val].mean():.4f})")

    # Per-offset base frequency by class, over the full sample.
    freq = {}
    for cls, mask in (("m6A", y), ("not m6A", ~y)):
        freq[cls] = onehot[mask].mean(axis=0)  # (4, WINDOW)
    rows = []
    for b, base in enumerate(BASES):
        for pos in range(WINDOW):
            rows.append({
                "base": base, "offset": pos - WINDOW // 2,
                "freq_m6A": float(freq["m6A"][b, pos]),
                "freq_neg": float(freq["not m6A"][b, pos]),
                "diff": float(freq["m6A"][b, pos] - freq["not m6A"][b, pos]),
            })
    comp = pl.DataFrame(rows)

    stats_text = (f"seq-only logistic (60 one-hot feats, fiber-disjoint split)\n"
                  f"AUROC {auroc:.4f}   AUPR {aupr:.4f}\n"
                  f"train {int(train.sum()):,} rows / val {int(val.sum()):,} rows"
                  f"   val pos {y[val].mean():.1%}")

    diff_lines = alt.Chart(comp).mark_line(point=True).encode(
        x=alt.X("offset:Q", title="offset from center T (their revcomp frame)",
                axis=alt.Axis(values=list(range(-7, 8)))),
        y=alt.Y("diff:Q", title="P(base | m6A) - P(base | not m6A)"),
        color=alt.Color("base:N", title=None),
    )
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(
        strokeDash=[4, 4], color="gray").encode(y="y:Q")
    comp_text = alt.Chart(pl.DataFrame({"z": [0]})).mark_text(
        align="left", baseline="top", lineBreak="\n", fontSize=11, font="monospace",
    ).encode(x=alt.value(8), y=alt.value(8), text=alt.value(stats_text))
    comp_panel = (diff_lines + zero + comp_text).properties(
        width=420, height=260, title="class base-composition difference by offset")

    metrics = pl.DataFrame({
        "metric": ["AUROC", "AUPR", "pos rate (chance AUPR)"],
        "value": [auroc, aupr, float(y[val].mean())],
    })
    bars = alt.Chart(metrics).mark_bar().encode(
        x=alt.X("metric:N", title=None, sort=None),
        y=alt.Y("value:Q", title="value", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", legend=None),
    )
    labels = alt.Chart(metrics).mark_text(dy=-6, fontSize=12).encode(
        x=alt.X("metric:N", sort=None), y="value:Q",
        text=alt.Text("value:Q", format=".4f"))
    bar_panel = (bars + labels).properties(
        width=200, height=260, title="sequence-only performance")

    chart = alt.hconcat(comp_panel, bar_panel).resolve_scale(
        color="independent").properties(
        title=alt.TitleParams(
            "m6A sequence shortcut: what a model can score without kinetics",
            subtitle=[f"PS00109_2, seeded sample (seed {SEED}), "
                      f"{len(y):,} rows; negatives are nucleosome-interior A/T "
                      "so composition differences are chromatin, not chemistry"],
        )
    )

    chart.save(str(OUT_DIR / "m6a_sequence_shortcut.svg"))
    chart.save(str(OUT_DIR / "m6a_sequence_shortcut.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump({"seed": SEED, "sample": args.sample,
                   "auroc": float(auroc), "aupr": float(aupr),
                   "n_train": int(train.sum()), "n_val": int(val.sum()),
                   "val_pos_rate": float(y[val].mean())}, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_sequence_shortcut.svg/.png and stats.json")


if __name__ == "__main__":
    main()
