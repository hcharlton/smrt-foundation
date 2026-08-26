"""
Fiberseq m6A labeled-memmap creation.

Reads an unpacked fibertools training-data directory (features.npy [N,6,15]
float64, labels.npy [N] bool, fibers.npy [N] unicode; the other members are
ignored) and writes float16 shards for LabeledMemmapDataset under a
fiber-level split, one pos/neg directory tree per split.

Source format (verified against train-m6A-calling, m6adata.py):
  - Channels 0-3 are one-hot A,C,G,T in that order; channels 4/5 are IPD/PW
    as raw uint8 PacBio codec values / 255.0.
  - The window center (index 7) is always T: windows are stored in the
    revcomp frame of the base incorporated opposite the m6A adenine, where
    the kinetic signal lives. Strand handling is done upstream; rows convert
    as-is, one row per site.
  - Labels are the initial ipdSummary-GMM MM/ML-tag calls. They are NOT the
    product of the semi-supervised refinement (verified 2026-08-26).

Output row layout (context 32, window 15): tokens at offsets 8-22 with the
center T at offset 15 (the CpG-C slot), kinetics restored to the raw 0-255
codec domain, and the mask channel 1.0 outside the window (the SSL
ShardWriter padding convention). KineticsNorm applies unchanged.

The shipped train/val files of the source data leak fibers across splits, so
the split here is by fiber: every window of a fiber lands in exactly one
split, and the fiber -> split assignment is persisted to partition.csv
(written last; the gwf sentinel).

Usage:
    python -m scripts.npy_to_m6a_memmap \\
        --input_path data/00_raw/labeled/m6a/PS00109_2_npy \\
        --output_path data/01_processed/val_sets/m6a_2_2.memmap \\
        --config_path configs/data.yaml \\
        --chemistry sequel_ii_2.2
"""

import os
import json
import shutil
import argparse
import numpy as np
import polars as pl
import yaml

from scripts.zarr_to_methyl_memmap_v2 import ShardWriter

DEFAULT_SPLIT_SPEC = "train:0.70,val1:0.10,val2:0.10,val3:0.10"
DEFAULT_PROVENANCE = ("ipdSummary GMM MM/ML tags >= min_ml; "
                      "not semi-supervised-refined (verified 2026-08-26)")
OUTPUT_FEATURES = ["seq", "kin1", "kin2", "mask"]
SPLIT_SCHEME = "fiber_permutation_v1"
CHUNK_ROWS = 131072


def parse_split_spec(spec):
    """'train:0.70,val1:0.10,...' -> ordered {name: fraction}.

    The FIRST entry is the remainder split: the others take
    int(n_fibers * fraction) fibers off the front of the permutation in
    order, and whatever is left goes to the first entry (mirrors the
    permutation_v1 convention in zarr_to_methyl_memmap_v2).
    """
    if isinstance(spec, dict):
        fractions = dict(spec)
    else:
        fractions = {}
        for part in spec.split(","):
            name, frac = part.split(":")
            fractions[name.strip()] = float(frac)
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split_spec fractions sum to {total}, expected 1.0: {fractions}")
    if len(fractions) < 1:
        raise ValueError("split_spec needs at least one split")
    return fractions


def derive_fiber_split(fibers, split_fractions, seed):
    """The single routing derivation, shared by converter, audit, and tests.

    Returns (uniq_fibers, fiber_split, row_split) where fiber_split[i] is the
    split index of uniq_fibers[i] (indices follow split_fractions order, the
    first entry being the remainder split) and row_split maps every row.
    """
    uniq, inv = np.unique(fibers, return_inverse=True)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    names = list(split_fractions)
    fiber_split = np.zeros(len(uniq), dtype=np.uint8)  # 0 = names[0], the remainder
    offset = 0
    for split_idx, name in enumerate(names[1:], start=1):
        k = int(len(uniq) * split_fractions[name])
        fiber_split[perm[offset:offset + k]] = split_idx
        offset += k
    return uniq, fiber_split, fiber_split[inv]


def leaf_source_indices(row_split, labels, split_idx, is_pos):
    """Source-row indices routed to one (split, label) leaf, in write order.

    Write order is source order filtered by the routing mask, so shard row k
    of a leaf is source row leaf_source_indices(...)[k]. The audit relies on
    this being the one definition.
    """
    return np.nonzero((row_split == split_idx) & (labels == is_pos))[0]


class BatchShardWriter(ShardWriter):
    """ShardWriter with a vectorized add for (n, context, n_features) batches."""

    def add_batch(self, rows):
        n = len(rows)
        i = 0
        while i < n:
            take = min(self.shard_size - self.ptr, n - i)
            self.buffer[self.ptr:self.ptr + take] = rows[i:i + take]
            self.ptr += take
            i += take
            if self.ptr >= self.shard_size:
                self._flush()


def validate_source_dir(input_dir):
    """Mmap-open the three needed arrays and check shapes/dtypes."""
    paths = {name: os.path.join(input_dir, f"{name}.npy")
             for name in ("features", "labels", "fibers")}
    for name, p in paths.items():
        if not os.path.exists(p):
            raise ValueError(f"Missing {name}.npy in {input_dir}")
    features = np.load(paths["features"], mmap_mode="r")
    labels = np.load(paths["labels"])
    fibers = np.load(paths["fibers"])
    if features.ndim != 3 or features.shape[1] != 6:
        raise ValueError(f"features must be (N, 6, window), got {features.shape}")
    if features.dtype != np.float64:
        raise ValueError(f"features must be float64, got {features.dtype}")
    if labels.dtype != np.bool_ or labels.shape != (features.shape[0],):
        raise ValueError(f"labels must be (N,) bool, got {labels.shape} {labels.dtype}")
    if fibers.shape != (features.shape[0],) or fibers.dtype.kind != "U":
        raise ValueError(f"fibers must be (N,) unicode, got {fibers.shape} {fibers.dtype}")
    return features, labels, fibers


def convert_chunk(chunk, context, window_offset, center_token):
    """(n, 6, window) float64 source rows -> (n, context, 4) float16 shards.

    Checks the source encoding invariants and raises ValueError on violation.
    """
    n, _, window = chunk.shape
    onehot = chunk[:, 0:4, :]
    if not ((onehot == 0.0) | (onehot == 1.0)).all():
        raise ValueError("one-hot channels contain values outside {0, 1}")
    if not (onehot.sum(axis=1) == 1.0).all():
        raise ValueError("one-hot channels do not sum to 1 at every position")
    tokens = np.argmax(onehot, axis=1)  # identity onto token_map A=0,C=1,G=2,T=3
    if not (tokens[:, window // 2] == center_token).all():
        raise ValueError("window center is not T for every row")

    kin = chunk[:, 4:6, :] * 255.0
    kin_int = np.rint(kin)
    if np.abs(kin - kin_int).max() > 1e-6:
        raise ValueError("kinetics * 255 is not integral")
    if kin_int.min() < 0 or kin_int.max() > 255:
        raise ValueError("kinetics outside the 0-255 codec range")

    out = np.zeros((n, context, len(OUTPUT_FEATURES)), dtype=np.float16)
    out[:, :, 3] = 1.0  # padding everywhere ...
    sl = slice(window_offset, window_offset + window)
    out[:, sl, 0] = tokens
    out[:, sl, 1] = kin_int[:, 0, :]
    out[:, sl, 2] = kin_int[:, 1, :]
    out[:, sl, 3] = 0.0  # ... except the real window
    return out


def convert_npy_to_m6a_memmap(
    input_dir, output_dir, config,
    context=32, shard_size=16384, seed=42,
    split_spec=DEFAULT_SPLIT_SPEC, max_rows=0,
    chemistry="", label_provenance=DEFAULT_PROVENANCE,
    overwrite=False,
):
    token_map = config["data"]["token_map"]
    expected = {"A": 0, "C": 1, "G": 2, "T": 3}
    if {b: token_map[b] for b in expected} != expected:
        raise ValueError(f"token_map is not the identity onto A,C,G,T order: {token_map}")

    features, labels, fibers = validate_source_dir(input_dir)
    window = features.shape[2]
    center_index = (context - 2) // 2          # the CpG-C slot
    window_offset = center_index - window // 2
    if window_offset < 0 or window_offset + window > context:
        raise ValueError(f"window {window} does not fit context {context}")

    n_rows = features.shape[0]
    if max_rows and max_rows < n_rows:
        n_rows = max_rows
    labels = labels[:n_rows]
    fibers = fibers[:n_rows]

    split_fractions = parse_split_spec(split_spec)
    split_names = list(split_fractions)
    uniq, fiber_split, row_split = derive_fiber_split(fibers, split_fractions, seed)

    if os.path.exists(output_dir):
        if not overwrite:
            raise ValueError(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)

    writers = {}
    for is_pos in (True, False):
        for split_idx, split in enumerate(split_names):
            leaf = os.path.join(output_dir, "pos" if is_pos else "neg", split)
            os.makedirs(leaf)
            writers[(is_pos, split_idx)] = BatchShardWriter(
                leaf, shard_size, context, len(OUTPUT_FEATURES))

    for start in range(0, n_rows, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n_rows)
        out = convert_chunk(np.asarray(features[start:end]), context,
                            window_offset, token_map["T"])
        chunk_split = row_split[start:end]
        chunk_labels = labels[start:end]
        for (is_pos, split_idx), writer in writers.items():
            mask = (chunk_split == split_idx) & (chunk_labels == is_pos)
            if mask.any():
                writer.add_batch(out[mask])

    counts = {key: w.finalize() for key, w in writers.items()}

    for (is_pos, split_idx), writer in writers.items():
        schema = {
            "output_shape": ["N", context, len(OUTPUT_FEATURES)],
            "features": OUTPUT_FEATURES,
            "context": context,
            "dtype": "float16",
            "source": "npy_to_m6a_memmap",
            "source_dir": os.path.abspath(input_dir),
            "chemistry": chemistry,
            "window": window,
            "window_offset": window_offset,
            "center_index": center_index,
            "center_base": "T",
            "frame_note": ("windows are in the revcomp frame of the base incorporated "
                           "opposite the m6A adenine; strand handling done upstream"),
            "kinetics_note": "raw 0-255 PacBio codec values (source values * 255)",
            "label": "pos" if is_pos else "neg",
            "split": split_names[split_idx],
            "label_provenance": label_provenance,
            "max_rows": max_rows,
            "splits": {
                "scheme": SPLIT_SCHEME,
                "unit": "fiber",
                "seed": seed,
                "fractions": split_fractions,
                "n_fibers": int(len(uniq)),
            },
        }
        with open(os.path.join(writer.output_dir, "schema.json"), "w") as f:
            json.dump(schema, f, indent=4)

    # partition.csv is written LAST: it is the sentinel gwf watches.
    partition = pl.DataFrame({
        "fiber": uniq,
        "split": [split_names[s] for s in fiber_split],
    }).sort("fiber")
    partition.write_csv(os.path.join(output_dir, "partition.csv"))

    for split_idx, split in enumerate(split_names):
        pos_n = counts[(True, split_idx)]
        neg_n = counts[(False, split_idx)]
        print(f"{split}: pos={pos_n:,} neg={neg_n:,}")
    print(f"Done. {n_rows:,} rows routed, {len(uniq):,} fibers.")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fiberseq m6A npy dir -> labeled memmap")
    parser.add_argument("--input_path", required=True, help="Unpacked _npy directory")
    parser.add_argument("--output_path", required=True, help="Output memmap root")
    parser.add_argument("--config_path", required=True, help="data.yaml config path")
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--shard_size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_spec", default=DEFAULT_SPLIT_SPEC)
    parser.add_argument("--max_rows", type=int, default=0, help="0 = all rows")
    parser.add_argument("--chemistry", default="")
    parser.add_argument("--label_provenance", default=DEFAULT_PROVENANCE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.config_path) as f:
        config = yaml.safe_load(f)

    convert_npy_to_m6a_memmap(
        input_dir=args.input_path,
        output_dir=args.output_path,
        config=config,
        context=args.context,
        shard_size=args.shard_size,
        seed=args.seed,
        split_spec=args.split_spec,
        max_rows=args.max_rows,
        chemistry=args.chemistry,
        label_provenance=args.label_provenance,
        overwrite=args.overwrite,
    )
