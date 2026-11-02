"""Supplement S15 data: logistic regression on the raw normalised 32-base window over the label ladder, corrected CpG store.
Comparable with the fine-tune endpoints of data/02_analysis/ft_metrics.parquet by construction: the arms' label chunks
(the first n // 2 rows per class after a per-class offset of rep x n, replicates 5 / 5 / 3 / 1 / 1, asserted against
LabeledMemmapDataset), the networks' normalisation fit on the chunk (log1p, per-channel mean and unbiased sd over
unpadded positions, applied to every split), the L2 strength C selected on val2 AUROC (1M balanced rows, as the
checkpoints are selected on val2), scored once on the 1,000,000 balanced val3 rows scripts/ft_eval.py scores.
Two feature sets: kinetics (32 x IPD, PW = 64) and kinetics + one-hot sequence (64 + 32 x ACGT = 192, the networks'
input; an N token is all zero). sklearn LogisticRegression, lbfgs, max_iter 2000. One row per (features, size, rep, C)
into raw_logistic.parquet beside this script, rewritten after every rung so a stopped run keeps the finished rungs.
CPU; the old-store run of the same protocol took about 16 GB and 35 minutes with 8 threads.

  OMP_NUM_THREADS=8 python report/supplement/raw_logistic/collect.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # run by path from anywhere

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from smrt_foundation.dataset import LabeledMemmapDataset

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap"
LADDER = {1000: 5, 5000: 5, 10000: 3, 100000: 1, 8000000: 1}  # train size -> replicates, as the fine-tune arms
VAL_LIMIT = 1_000_000
C_GRID = (0.01, 0.1, 1.0, 10.0)
FEATURES = {"kinetics": 64, "kinetics + sequence": 192}  # leading columns of the feature matrix
EPS = 1e-8  # KineticsNorm's


def chunk(split, n, offset=0):
    """The rows LabeledMemmapDataset(limit=n, balance=True, offset=offset) yields, as one slice per class."""
    pos = np.load(POS / split / "shard_00000.npy", mmap_mode="r")
    neg = np.load(NEG / split / "shard_00000.npy", mmap_mode="r")
    half = n // 2
    assert offset + n - half <= min(len(pos), len(neg)), "chunk leaves shard_00000"
    x = np.concatenate([pos[offset:offset + half], neg[offset:offset + n - half]]).astype(np.float32)
    return x, np.r_[np.ones(half), np.zeros(n - half)]


def features(x, mean, sd):
    kin = ((np.log1p(x[:, :, 1:3]) - mean) / (sd + EPS)).reshape(len(x), -1)
    seq = (x[:, :, 0, None] == np.arange(4)).reshape(len(x), -1)
    return np.hstack([kin, seq]).astype(np.float32)


ds = LabeledMemmapDataset(str(POS / "train"), str(NEG / "train"), limit=1000, balance=True, offset=1000)
x, y = chunk("train", 1000, 1000)
assert all(np.array_equal(ds[i][0].numpy(), x[i]) and ds[i][1].item() == y[i] for i in (0, 499, 500, 999)), "slices differ from the dataset class"

(x_val2, y_val2), (x_val3, y_val3) = chunk("val2", VAL_LIMIT), chunk("val3", VAL_LIMIT)

rows = []
for n, reps in LADDER.items():
    for rep in range(reps):
        t0 = time.time()
        x, y = chunk("train", n, rep * n)
        log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
        mean, sd = log[active].mean(0), log[active].std(0, ddof=1)
        X, X2, X3 = features(x, mean, sd), features(x_val2, mean, sd), features(x_val3, mean, sd)
        del x, log, active
        for name, k in FEATURES.items():
            fits = []
            for C in C_GRID:
                clf = LogisticRegression(C=C, max_iter=2000).fit(X[:, :k], y)
                fits.append({"features": name, "n_features": k, "size": n, "rep": rep, "offset": rep * n, "n_train": n, "C": C,
                             "val2_auroc": roc_auc_score(y_val2, clf.decision_function(X2[:, :k])),
                             "val3_auroc": roc_auc_score(y_val3, clf.decision_function(X3[:, :k])),
                             "train_auroc": roc_auc_score(y, clf.decision_function(X[:, :k])), "n_iter": int(clf.n_iter_[0]),
                             "norm_mean_ipd": float(mean[0]), "norm_sd_ipd": float(sd[0]), "norm_mean_pw": float(mean[1]), "norm_sd_pw": float(sd[1]),
                             "store": "cpg_v3", "val_rows": VAL_LIMIT})
            best = max(fits, key=lambda f: f["val2_auroc"])
            rows += [{**f, "selected": f is best} for f in fits]
            print(f"n={n:>9,} rep={rep} {name:<20s} C={best['C']:<5} val2 {best['val2_auroc']:.4f} val3 {best['val3_auroc']:.4f} "
                  f"train {best['train_auroc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        del X, X2, X3
    pl.DataFrame(rows).write_parquet(OUT / "raw_logistic.parquet")
print(f"wrote {OUT}/raw_logistic.parquet, {len(rows)} rows")
