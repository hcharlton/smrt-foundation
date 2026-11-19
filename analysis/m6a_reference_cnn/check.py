"""The shipped fibertools CNN on val3 of the m6A store: AUPR and AUROC at natural prevalence.

The reference line of the m6A benchmark: every val3 window ranked by the score the fibertools semi-supervised 2.2
CNN gave it (reference_scores.parquet, written by the m6a_2_2_refscores target) against the stored label.
Writes stats.json beside this script. CPU, about a minute.
"""

import json
from pathlib import Path

import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STORE = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SIDECAR = STORE / "reference_scores.parquet"  # one row per shard row: split, label, score of the reference CNN
PARTITION = STORE / "partition.csv"           # fiber, split: the fibre-level split of the store
SPLIT = "val3"

# ---- the splits as the store defines them: fibres from the partition, windows from the sidecar
df_fibers = pl.read_csv(PARTITION).group_by("split").agg(pl.len().alias("fibers")).sort("split")
df_windows = (pl.scan_parquet(SIDECAR).group_by("split")
              .agg(pl.len().alias("windows"), (pl.col("label") == 1).sum().alias("positives")).sort("split").collect())
assert df_windows["split"].to_list() == df_fibers["split"].to_list(), "the sidecar and partition.csv name different splits"
df_splits = df_fibers.join(df_windows, on="split")
print(df_splits)

# ---- the reference CNN on the split: rank the stored score against the stored label, every row
df_scores = pl.scan_parquet(SIDECAR).filter(pl.col("split") == SPLIT).select("label", "score").collect()
y, score = df_scores["label"].to_numpy(), df_scores["score"].to_numpy()
reference = {"n": int(len(y)), "pos_rate": float(y.mean()),
             "auroc": float(roc_auc_score(y, score)), "aupr": float(average_precision_score(y, score))}
print(pl.DataFrame([{"model": "fibertools CNN (reference)", "split": SPLIT, **reference}]))

stats = {
    "split": SPLIT,
    "source": str(SIDECAR.relative_to(ROOT)),
    "partition": str(PARTITION.relative_to(ROOT)),
    "model": Path(pl.read_parquet_metadata(SIDECAR)["model_pt"]).name,
    "fibers": int(df_splits.filter(pl.col("split") == SPLIT)["fibers"][0]),
    "reference_cnn": reference,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
