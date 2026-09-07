"""m6A kinetics context gap: what does the window add over the center IPD?

Hypothesis: linear context integration adds only marginally over the raw
center-T IPD. Ladder on a seeded row sample of PS00109_2, evaluated on a
fiber-disjoint validation subset:

  r1 center IPD          no model, rank by the raw value
  r2 center IPD + PW     logistic, 2 features
  r3 all 15 IPD          logistic, 15 features
  r4 all IPD + PW        logistic, 30 features

The r4-r1 gap is what linear context integration buys; the remaining gap to
their 2.7k-param CNN is nonlinearity. The r4 coefficient profile shows where
the context weight sits.

Self-contained: plain python + polars + altair (vegafusion transformer) +
sklearn. Outputs (m6a_kinetics_context_gap.svg / .png, stats.json) land
beside this script.

  python analysis/m6a_kinetics_context_gap/plot.py [--sample 2000000]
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
CENTER = WINDOW // 2
TRAIN_FIBER_FRAC = 0.8


def sample_rows(sample, seed):
    """Seeded row sample of (kinetics, label, fiber), one sequential scan each."""
    features = np.load(SRC / "features.npy", mmap_mode="r")
    labels = np.load(SRC / "labels.npy")
    fibers_mm = np.load(SRC / "fibers.npy", mmap_mode="r")
    n = features.shape[0]
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, size=min(sample, n), replace=False))

    kin = np.empty((len(idx), 2, WINDOW), dtype=np.float32)
    out = 0
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        sel = idx[(idx >= start) & (idx < end)] - start
        if len(sel):
            kin[out:out + len(sel)] = np.asarray(features[start:end, 4:6, :])[sel]
            out += len(sel)

    fibers = np.empty(len(idx), dtype=fibers_mm.dtype)
    out = 0
    for start in range(0, n, 4_194_304):
        end = min(start + 4_194_304, n)
        sel = idx[(idx >= start) & (idx < end)] - start
        if len(sel):
            fibers[out:out + len(sel)] = np.asarray(fibers_mm[start:end])[sel]
            out += len(sel)
    return kin, labels[idx], fibers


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

    kin, y, fibers = sample_rows(args.sample, SEED)
    train, val = fiber_masks(fibers, SEED)

    rungs = {
        "r1 center IPD (no fit)": None,
        "r2 center IPD+PW": kin[:, :, CENTER],
        "r3 all IPD": kin[:, 0, :],
        "r4 all IPD+PW": kin.reshape(len(kin), 2 * WINDOW),
    }

    results, r4_clf = [], None
    for rung, X in rungs.items():
        if X is None:
            score = kin[val, 0, CENTER]
        else:
            clf = LogisticRegression(max_iter=2000)
            clf.fit(X[train], y[train])
            score = clf.predict_proba(X[val])[:, 1]
            if rung.startswith("r4"):
                r4_clf = clf
        auroc = roc_auc_score(y[val], score)
        aupr = average_precision_score(y[val], score)
        results.append({"rung": rung, "AUROC": auroc, "AUPR": aupr})
        print(f"{rung}: AUROC={auroc:.4f} AUPR={aupr:.4f}")

    res = pl.DataFrame(results).unpivot(
        index="rung", variable_name="metric", value_name="value")

    stats_text = "\n".join(
        f"{r['rung']}:  AUROC {r['AUROC']:.4f}   AUPR {r['AUPR']:.4f}"
        for r in results)
    stats_text += (f"\nval {int(val.sum()):,} rows (fiber-disjoint), "
                   f"pos {y[val].mean():.1%}")

    bars = alt.Chart(res).mark_bar().encode(
        x=alt.X("rung:N", title=None, sort=None,
                axis=alt.Axis(labelAngle=-20)),
        xOffset=alt.XOffset("metric:N"),
        y=alt.Y("value:Q", title="value",
                scale=alt.Scale(domain=[0.8, 1.0], clamp=True)),
        color=alt.Color("metric:N", title=None),
    )
    labels_layer = alt.Chart(res).mark_text(dy=-6, fontSize=10).encode(
        x=alt.X("rung:N", sort=None), xOffset=alt.XOffset("metric:N"),
        y="value:Q", text=alt.Text("value:Q", format=".4f"))
    bar_panel = (bars + labels_layer).properties(
        width=380, height=280,
        title="linear-kinetics ladder (y starts at 0.8)")

    coef = np.abs(r4_clf.coef_[0]).reshape(2, WINDOW)
    coef_df = pl.DataFrame({
        "offset": list(range(-CENTER, CENTER + 1)) * 2,
        "channel": ["IPD"] * WINDOW + ["PW"] * WINDOW,
        "abs_coef": np.concatenate([coef[0], coef[1]]).astype(np.float64),
    })
    coef_lines = alt.Chart(coef_df).mark_line(point=True).encode(
        x=alt.X("offset:Q", title="offset from center T",
                axis=alt.Axis(values=list(range(-7, 8)))),
        y=alt.Y("abs_coef:Q", title="|logistic coefficient| (r4)"),
        color=alt.Color("channel:N", title=None),
    )
    coef_text = alt.Chart(pl.DataFrame({"z": [0]})).mark_text(
        align="left", baseline="top", lineBreak="\n", fontSize=10, font="monospace",
    ).encode(x=alt.value(8), y=alt.value(8), text=alt.value(stats_text))
    coef_panel = (coef_lines + coef_text).properties(
        width=380, height=280, title="where the context weight sits")

    chart = alt.hconcat(bar_panel, coef_panel).properties(
        title=alt.TitleParams(
            "m6A: what context kinetics adds over the center IPD, linearly",
            subtitle=[f"PS00109_2, seeded sample (seed {SEED}), {len(y):,} rows, "
                      f"fiber-disjoint {TRAIN_FIBER_FRAC:.0%}/{1-TRAIN_FIBER_FRAC:.0%} split; "
                      "features in the /255 codec domain"],
        )
    )

    chart.save(str(OUT_DIR / "m6a_kinetics_context_gap.svg"))
    chart.save(str(OUT_DIR / "m6a_kinetics_context_gap.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump({"seed": SEED, "sample": args.sample,
                   "n_val": int(val.sum()), "val_pos_rate": float(y[val].mean()),
                   "rungs": results}, f, indent=4)
    print(f"wrote {OUT_DIR}/m6a_kinetics_context_gap.svg/.png and stats.json")


if __name__ == "__main__":
    main()
