"""Linear baseline for the 5mC benchmark: logistic regression on the raw normalised window, over the label ladder.

One question: how far does a linear model on the whole 32-base window get with the label budgets the networks
see? Source for the talk figure report/slides/5_2_logistic. Comparable with the fine-tune endpoints in
data/02_analysis/ft_metrics.parquet by construction:
- train rows = the fine-tune arms' rows: LabeledMemmapDataset(limit=n, balance=True, offset=rep * n) is the first
  n // 2 rows per class after a per-class offset, all inside shard_00000 (asserted below against the class itself);
  replicates 5 / 5 / 3 / 1 / 1 at 1k / 5k / 10k / 100k / 8M as in the arms;
- normalisation = KineticsNorm fit on the training chunk: log1p, per-channel mean and unbiased sd over non-padded
  positions, applied to every split. At 8M the arms fit it on a random 1M subsample, here on the full chunk;
- scored once on the 1,000,000 balanced val3 rows scripts/ft_eval.py scores (500k per class);
- the L2 strength C is selected on val2 AUROC (1M balanced rows), as the networks' checkpoints are selected on val2.

Two feature sets: kinetics (32 x IPD, PW = 64) and kinetics + one-hot sequence (64 + 32 x ACGT = 192, the same
input the networks get; an N token is all zero). sklearn LogisticRegression, lbfgs, max_iter 2000.

By strand view (added 2026-09-17, docs/indexing_bug_v3.md): shard rows alternate per site, even = forward view, odd =
reverse view, and the reverse view has its kinetics mirrored inside the window (defect A). A linear model has one
weight per window position and cannot condition on the view, so the mirror matters to it in a way it does not to a
network. Two additions: every fit also reports val2 / val3 AUROC on the forward-view and on the reverse-view rows; and
`rows_view_specific` holds fits trained on one view of the same chunk (half the rows) and selected and scored on that
view only. `rows` is unchanged by this (same fits, same selection), so the slides read the same numbers.

stats.json rows: features, n_features, size, rep, offset, C, selected, val2_auroc, val3_auroc, train_auroc, n_iter, plus
val2 / val3 _forward / _reverse. rows_view_specific: the same with train_view and n_train, AUROCs on that view.
Written after every rung, so a stopped run keeps the finished rungs. CPU, about 16 GB peak at the 8M rung, about 35 min.

  OMP_NUM_THREADS=8 python analysis/5mc_raw_logistic/collect.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from smrt_foundation.dataset import LabeledMemmapDataset

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v2.memmap"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap"
LADDER = {1000: 5, 5000: 5, 10000: 3, 100000: 1, 8000000: 1}  # train size -> replicates, as the fine-tune arms
VAL_LIMIT = 1_000_000
C_GRID = (0.01, 0.1, 1.0, 10.0)
FEATURES = {"kinetics": 64, "kinetics + sequence": 192}  # leading columns of the feature matrix
VIEWS = {"forward": 0, "reverse": 1}
EPS = 1e-8  # KineticsNorm's


def chunk(split, n, offset=0):
    """The rows LabeledMemmapDataset(limit=n, balance=True, offset=offset) yields, as one slice per class."""
    pos = np.load(POS / split / "shard_00000.npy", mmap_mode="r")
    neg = np.load(NEG / split / "shard_00000.npy", mmap_mode="r")
    half = n // 2
    assert offset + n - half <= min(len(pos), len(neg)), "chunk leaves shard_00000"
    x = np.concatenate([pos[offset:offset + half], neg[offset:offset + n - half]]).astype(np.float32)
    view = np.r_[offset + np.arange(half), offset + np.arange(n - half)] % 2  # row parity in the shard: 0 = forward view, 1 = reverse view
    return x, np.r_[np.ones(half), np.zeros(n - half)], view


def features(x, mean, sd):
    kin = ((np.log1p(x[:, :, 1:3]) - mean) / (sd + EPS)).reshape(len(x), -1)
    seq = (x[:, :, 0, None] == np.arange(4)).reshape(len(x), -1)
    return np.hstack([kin, seq]).astype(np.float32)


ds = LabeledMemmapDataset(str(POS / "train"), str(NEG / "train"), limit=1000, balance=True, offset=1000)
x, y, _ = chunk("train", 1000, 1000)
assert all(np.array_equal(ds[i][0].numpy(), x[i]) and ds[i][1].item() == y[i] for i in (0, 499, 500, 999)), "slices differ from the dataset class"

(x_val2, y_val2, v_val2), (x_val3, y_val3, v_val3) = chunk("val2", VAL_LIMIT), chunk("val3", VAL_LIMIT)


def fit(X, y, C, k, X2, X3, keep2=slice(None), keep3=slice(None)):
    """One fit on the first k feature columns; AUROC on train and on the (optionally view-restricted) val2 / val3 rows."""
    clf = LogisticRegression(C=C, max_iter=2000).fit(X[:, :k], y)
    s2, s3 = clf.decision_function(X2[:, :k]), clf.decision_function(X3[:, :k])
    out = {"C": C, "val2_auroc": roc_auc_score(y_val2[keep2], s2[keep2]), "val3_auroc": roc_auc_score(y_val3[keep3], s3[keep3]),
           "train_auroc": roc_auc_score(y, clf.decision_function(X[:, :k])), "n_iter": int(clf.n_iter_[0])}
    return out, s2, s3


rows, rows_view_specific = [], []
for n, reps in LADDER.items():
    for rep in range(reps):
        t0 = time.time()
        x, y, view = chunk("train", n, rep * n)
        log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
        mean, sd = log[active].mean(0), log[active].std(0, ddof=1)
        X, X2, X3 = features(x, mean, sd), features(x_val2, mean, sd), features(x_val3, mean, sd)
        del x, log, active
        for name, k in FEATURES.items():
            fits = []
            for C in C_GRID:
                f, s2, s3 = fit(X, y, C, k, X2, X3)
                for v, parity in VIEWS.items():  # the same fit, scored on one view
                    f[f"val2_auroc_{v}"] = roc_auc_score(y_val2[v_val2 == parity], s2[v_val2 == parity])
                    f[f"val3_auroc_{v}"] = roc_auc_score(y_val3[v_val3 == parity], s3[v_val3 == parity])
                fits.append({"features": name, "n_features": k, "size": n, "rep": rep, "offset": rep * n, **f})
            best = max(fits, key=lambda f: f["val2_auroc"])
            rows += [{**f, "selected": f is best} for f in fits]
            print(f"n={n:>9,} rep={rep} {name:<20s} C={best['C']:<5} val2 {best['val2_auroc']:.4f} val3 {best['val3_auroc']:.4f} "
                  f"(forward {best['val3_auroc_forward']:.4f}, reverse {best['val3_auroc_reverse']:.4f}) train {best['train_auroc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            for v, parity in VIEWS.items():  # trained, selected and scored on one view only
                m = view == parity
                fits = [{"features": name, "n_features": k, "size": n, "rep": rep, "offset": rep * n, "train_view": v, "n_train": int(m.sum()),
                         **fit(X[m], y[m], C, k, X2, X3, v_val2 == parity, v_val3 == parity)[0]} for C in C_GRID]
                best = max(fits, key=lambda f: f["val2_auroc"])
                rows_view_specific += [{**f, "selected": f is best} for f in fits]
                print(f"n={n:>9,} rep={rep} {name:<20s} {v}-view model on {v}-view rows: val3 {best['val3_auroc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    stats = {"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT))},
             "val_rows": VAL_LIMIT, "c_grid": list(C_GRID), "selection": "C with the highest val2 AUROC per (features, size, rep)",
             "ladder": {str(k): v for k, v in LADDER.items()}, "rungs_done": sorted({r["size"] for r in rows}),
             "views": "row parity in the shard: even = forward view, odd = reverse view (kinetics mirrored inside the window, docs/indexing_bug_v3.md defect A)",
             "rows": rows, "rows_view_specific": rows_view_specific}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
