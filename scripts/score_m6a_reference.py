"""
Score every m6A source window with the shipped fibertools reference CNN.

Loads the final semi-supervised 2.2 CNN from the train-m6A-calling repo via
torch.jit.load (TorchScript; no dependency on their package), streams the
SOURCE features.npy mmap in batches (their exact input format, so no
reconstruction step can corrupt the check), and scores all rows. The model
outputs a (N, 2) softmax; column 0 is the m6A probability (their one-hot
convention puts positives in the first column).

The routing from source row to (leaf, shard, shard_row) is re-derived from
schema.json + partition-compatible helpers shared with the converter and the
audit (derive_fiber_split / leaf_source_indices; one implementation, no
drift), so the sidecar joins against scripts/predict.py dumps on
(split, label, shard, row).

Output: <memmap_root>/reference_scores.parquet with columns
source_row, split, label, leaf, shard, shard_row, score (float32), and the
t95 threshold (min score with estimated precision >= 0.95, from their
score-precision table) in the parquet file metadata. Prints per-split
suspect rates and the confusion counts vs our labels at t95.

Usage:
    python -m scripts.score_m6a_reference \\
        --source_dir data/00_raw/labeled/m6a/PS00109_2_npy \\
        --memmap_root data/01_processed/val_sets/m6a_2_2.memmap \\
        --batch 8192 --device cpu
"""

import os
import glob
import argparse
import numpy as np
import polars as pl
import torch

from scripts.npy_to_m6a_memmap import derive_fiber_split, leaf_source_indices
from scripts.audit_m6a_memmap import load_schema

# The checkout of train-m6A-calling that ships the reference CNN: site-specific, the same variable and
# default as M6A_REFERENCE in workflow.py, whose target passes both paths below explicitly.
TRAIN_M6A_REPO = os.environ.get(
    "SMRT_M6A_REFERENCE", "/faststorage/project/mutationalscanning/Workspaces/chcharlton/train-m6A-calling")
DEFAULT_MODEL = os.path.join(
    TRAIN_M6A_REPO, "paper_v1", "models",
    "m6A_2_2_semi_supervised_cnn.best.torch.pickle.pt")
DEFAULT_PRECISION_TABLE = os.path.join(
    TRAIN_M6A_REPO, "paper_v1", "results", "semi_2_2_score_precision.tsv")
T95_PRECISION = 0.95


def load_reference_model(model_pt, device="cpu"):
    model = torch.jit.load(model_pt, map_location=device)
    model.eval()
    return model


def score_source_rows(model, features, n_rows, batch=8192, device="cpu"):
    """(n_rows,) float32 m6A probabilities for features[:n_rows]."""
    scores = np.empty(n_rows, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_rows, batch):
            end = min(start + batch, n_rows)
            x = torch.from_numpy(np.asarray(features[start:end], dtype=np.float32))
            out = model(x.to(device))
            scores[start:end] = out[:, 0].cpu().numpy()
            if (start // batch) % 500 == 0:
                print(f"scored {end:,}/{n_rows:,}", flush=True)
    return scores


def read_t95(precision_table, target=T95_PRECISION):
    """Min score whose estimated precision reaches `target` in their table."""
    tbl = pl.read_csv(precision_table, separator="\t")
    ok = tbl.filter(pl.col("precision") >= target)
    if ok.is_empty():
        raise ValueError(f"no score reaches precision {target} in {precision_table}")
    return float(ok["cnn_score"].min())


def leaf_shard_coords(leaf_dir, n_expected):
    """(shard, shard_row) int32 arrays for leaf positions 0..n_expected-1.

    Positions index the leaf's rows in write order (sorted shard files,
    concatenated), matching scripts/predict.py's divmod identity columns.
    """
    paths = sorted(glob.glob(os.path.join(leaf_dir, "shard_*.npy")))
    lens = [np.load(p, mmap_mode="r").shape[0] for p in paths]
    if sum(lens) != n_expected:
        raise ValueError(f"{leaf_dir}: {sum(lens)} shard rows but "
                         f"{n_expected} routed source rows")
    bounds = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    pos = np.arange(n_expected, dtype=np.int64)
    shard = np.searchsorted(bounds, pos, side="right") - 1
    return shard.astype(np.int32), (pos - bounds[shard]).astype(np.int32)


def build_score_frame(memmap_root, source_dir, scores):
    """Sidecar frame: every source row with its routed shard coordinates.

    `scores` is indexed by source row; the routing re-derivation mirrors
    scripts/audit_m6a_memmap.run_audit row for row.
    """
    schema = load_schema(memmap_root)
    labels = np.load(os.path.join(source_dir, "labels.npy"))
    fibers = np.load(os.path.join(source_dir, "fibers.npy"))
    n_rows = len(labels)
    max_rows = schema.get("max_rows", 0)
    if max_rows and max_rows < n_rows:
        n_rows = max_rows
    labels, fibers = labels[:n_rows], fibers[:n_rows]
    if len(scores) != n_rows:
        raise ValueError(f"{len(scores)} scores for {n_rows} routed source rows")

    _, _, row_split = derive_fiber_split(
        fibers, schema["splits"]["fractions"], schema["splits"]["seed"])
    split_names = list(schema["splits"]["fractions"])

    frames = []
    for is_pos in (True, False):
        for split_idx, split in enumerate(split_names):
            src_idx = leaf_source_indices(row_split, labels, split_idx, is_pos)
            leaf = f"{'pos' if is_pos else 'neg'}/{split}"
            shard, shard_row = leaf_shard_coords(
                os.path.join(memmap_root, "pos" if is_pos else "neg", split),
                len(src_idx))
            frames.append(pl.DataFrame({
                "source_row": src_idx.astype(np.int64),
                "shard": shard,
                "shard_row": shard_row,
                "score": scores[src_idx],
            }).with_columns(
                pl.lit(split).alias("split"),
                pl.lit(int(is_pos), dtype=pl.Int8).alias("label"),
                pl.lit(leaf).alias("leaf"),
            ).select("source_row", "split", "label", "leaf",
                     "shard", "shard_row", "score"))
    frame = pl.concat(frames)
    if frame.height != n_rows:
        raise ValueError(f"leaves cover {frame.height} rows, source has {n_rows}")
    return frame


def print_t95_summary(frame, t95):
    """Per-split suspect rates and the overall confusion counts at t95."""
    summary = (
        frame.group_by("split")
        .agg(
            pl.len().alias("n"),
            (pl.col("label") == 1).sum().alias("n_pos"),
            ((pl.col("score") < t95) & (pl.col("label") == 1)).sum()
            .alias("suspect_pos"),
            ((pl.col("score") >= t95) & (pl.col("label") == 0)).sum()
            .alias("suspect_neg"),
        )
        .with_columns(
            (pl.col("suspect_pos") / pl.col("n_pos")).alias("P(s<t95|pos)"),
            (pl.col("suspect_neg") / (pl.col("n") - pl.col("n_pos")))
            .alias("P(s>=t95|neg)"),
        )
        .sort("split")
    )
    print(f"t95 = {t95:.6f} (min score with precision >= {T95_PRECISION})")
    print(summary)
    tp = frame.filter((pl.col("score") >= t95) & (pl.col("label") == 1)).height
    fp = frame.filter((pl.col("score") >= t95) & (pl.col("label") == 0)).height
    fn = frame.filter((pl.col("score") < t95) & (pl.col("label") == 1)).height
    tn = frame.filter((pl.col("score") < t95) & (pl.col("label") == 0)).height
    print(f"confusion at t95 vs our labels: TP={tp:,} FP={fp:,} FN={fn:,} TN={tn:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score m6A source windows with the fibertools reference CNN")
    parser.add_argument("--source_dir", required=True, help="Unpacked _npy directory")
    parser.add_argument("--memmap_root", required=True, help="Converted memmap root")
    parser.add_argument("--model_pt", default=DEFAULT_MODEL,
                        help="TorchScript .pt of their final CNN")
    parser.add_argument("--precision_table", default=DEFAULT_PRECISION_TABLE,
                        help="Their score -> estimated-precision TSV")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    schema = load_schema(args.memmap_root)
    features = np.load(os.path.join(args.source_dir, "features.npy"), mmap_mode="r")
    n_rows = features.shape[0]
    max_rows = schema.get("max_rows", 0)
    if max_rows and max_rows < n_rows:
        n_rows = max_rows

    model = load_reference_model(args.model_pt, args.device)
    scores = score_source_rows(model, features, n_rows,
                               batch=args.batch, device=args.device)
    frame = build_score_frame(args.memmap_root, args.source_dir, scores)

    t95 = read_t95(args.precision_table)
    print_t95_summary(frame, t95)

    out_path = os.path.join(args.memmap_root, "reference_scores.parquet")
    frame.write_parquet(out_path, metadata={
        "t95": f"{t95!r}",
        "t95_precision": f"{T95_PRECISION!r}",
        "model_pt": os.path.abspath(args.model_pt),
        "precision_table": os.path.abspath(args.precision_table),
        "source_dir": os.path.abspath(args.source_dir),
    })
    mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {frame.height:,} rows to {out_path} ({mb:.1f} MB)")
