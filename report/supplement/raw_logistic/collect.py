"""Supplement S15 data: a run's protocol with a logistic regression on the raw normalised window in place of the network, on the
409 label partitions of the main design (partitions.parquet; both benchmarks). Fit on the training half under the run's norm,
the L2 strength C chosen by AUROC on the selection half, scored once on the endpoint rows (endpoints.parquet). Two feature
sets: kinetics (64) and kinetics + one-hot sequence (192). One row per (partition, features, C) into raw_logistic.parquet here."""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # the block reader comes from the package
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "8"))  # the job's cores, set before numpy loads

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from smrt_foundation.chunks import Block, read_rows

PARTITIONS = ROOT / "data/02_analysis/partitions.parquet"
ENDPOINTS = ROOT / "data/02_analysis/endpoints.parquet"
OUT = Path(__file__).with_name("raw_logistic.parquet")
C_GRID = (0.01, 0.1, 1.0, 10.0)
FEATURES = {"kinetics": 64, "kinetics + sequence": 192}  # leading columns of the feature matrix
EPS = 1e-8  # KineticsNorm's


def rows_of(blocks):
    """The rows of a positive and a negative block as float32 [rows, 32, 4], positives first, with their labels."""
    pos, neg = (read_rows(str(ROOT / b["root"]), Block(b["offset"], b["length"], b["stride"]))
                for label in ("pos", "neg") for b in blocks if b["label"] == label)
    return np.concatenate([pos, neg]).astype(np.float32), np.r_[np.ones(len(pos)), np.zeros(len(neg))]


def features(x, mean, sd):
    """[rows, 192]: log1p kinetics under the norm (IPD and PW per position), then the one-hot sequence (an N token is all zero)."""
    kin = ((np.log1p(x[:, :, 1:3]) - mean) / (sd + EPS)).reshape(len(x), -1)
    seq = (x[:, :, 0, None] == np.arange(4)).reshape(len(x), -1)
    return np.hstack([kin, seq]).astype(np.float32)


df_partitions = (  # the four blocks of every partition the arms of the main design read (replicates 0 to 24; 25 to 27 are the search's)
    pl.read_parquet(PARTITIONS).filter((pl.col("layout") == "spread") & (pl.col("rep") < 25)).sort("benchmark", "rung_labels", "rep", "half", "label"))
assert df_partitions["partition"].n_unique() == 205 + 204 and df_partitions.height == 4 * 409
endpoint = {benchmark: rows_of(pl.read_parquet(ENDPOINTS).filter(pl.col("benchmark") == benchmark).to_dicts()) for benchmark in ("cpg", "m6a")}
assert [len(y) for _, y in endpoint.values()] == [1_000_000, 1_000_000]

rows = []
for (partition,), df_blocks in df_partitions.group_by("partition", maintain_order=True):
    t0 = time.time()
    blocks = df_blocks.to_dicts()
    (x, y), (x_sel, y_sel) = rows_of([b for b in blocks if b["half"] == "train"]), rows_of([b for b in blocks if b["half"] == "select"])
    x_end, y_end = endpoint[blocks[0]["benchmark"]]
    log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
    mean, sd = log[active].mean(0), log[active].std(0, ddof=1)  # the run's norm (training.fit_norm): the unpadded positions of the training half
    X, X_sel, X_end = features(x, mean, sd), features(x_sel, mean, sd), features(x_end, mean, sd)
    del x, x_sel, log, active
    for name, k in FEATURES.items():
        fits = []
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=2000).fit(X[:, :k], y)
            scores = clf.decision_function(X_end[:, :k]).astype(np.float64)
            fits.append({"benchmark": blocks[0]["benchmark"], "partition": partition, "rung": blocks[0]["rung"], "rung_labels": blocks[0]["rung_labels"],
                         "labels_spent": len(y) + len(y_sel), "rep": blocks[0]["rep"], "features": name, "n_features": k, "C": C,
                         "sel_auroc": float(roc_auc_score(y_sel, clf.decision_function(X_sel[:, :k]))),
                         "auroc": float(roc_auc_score(y_end, scores)), "auprc": float(average_precision_score(y_end, scores)),
                         "train_auroc": float(roc_auc_score(y, clf.decision_function(X[:, :k]))), "n_iter": int(clf.n_iter_[0]),
                         "n_train": len(y), "n_select": len(y_sel), "n_endpoint": len(y_end),
                         "norm_mean_ipd": float(mean[0]), "norm_sd_ipd": float(sd[0]), "norm_mean_pw": float(mean[1]), "norm_sd_pw": float(sd[1])})
        best = int(np.argmax([f["sel_auroc"] for f in fits]))  # the first maximum over the grid: a tie goes to the smaller C
        rows += [{**f, "selected": i == best} for i, f in enumerate(fits)]
        print(f"{partition:<22s} {name:<20s} C={fits[best]['C']:<5} selection half {fits[best]['sel_auroc']:.4f} "
              f"endpoint auroc {fits[best]['auroc']:.4f} auprc {fits[best]['auprc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    del X, X_sel, X_end

pl.DataFrame(rows).write_parquet(OUT.with_suffix(".tmp"))  # written whole and renamed, so a stopped job leaves no partial table
os.replace(OUT.with_suffix(".tmp"), OUT)
print(f"wrote {OUT}, {len(rows)} rows")
