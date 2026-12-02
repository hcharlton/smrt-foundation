"""
CpG methylation memmap creation, v3: the reverse view carries the reverse-strand kinetics unflipped.

Successor of the second CpG writer, now in archive/scripts at the git tag archive-part-a (2026-09-19,
scripts/readme.md defect A): same
command line, window discovery, four-way read-level split (permutation_v1, seed), shard layout, dtype
and row order, so a v3 store has the same rows in the same order as the v2 store and only columns 1
and 2 of the odd rows differ. Reads from Zarr, extracts CpG windows and writes sharded .npy files for
LabeledMemmapDataset under train / val1 / val2 / val3.

Two rows per CpG window [win_start, win_end) of a read of length L:
  - forward view: seq, fi, fp of the window, as stored
  - reverse view: the reverse-complemented sequence with ri, rp at [L-win_end, L-win_start). PacBio stores
    the reverse tags from the last base to the first (element j belongs to forward position L-1-j), so
    that slice is already in the order of the reverse-complemented window and is NOT flipped. v2 flipped
    it a second time, which mirrored the kinetics inside the window.
The zarr must hold every read in native orientation (scripts.bam_to_zarr_v3, or any unaligned BAM).

Usage:
    python -m scripts.zarr_to_methyl_memmap_v3 \\
        --input_path data/01_processed/ssl_sets/cpg_pos.zarr \\
        --output_path data/01_processed/val_sets/cpg_pos_v3.memmap \\
        --config_path configs/data.yaml \\
        --context 32
"""

import os
import json
import argparse
import numpy as np
import zarr
import yaml


# --- Reverse complement lookup ---

def build_rc_lookup(token_map, rc_map):
    """Build a numpy array where rc_lookup[token] = complement token."""
    max_tok = max(token_map.values())
    lookup = np.arange(max_tok + 1, dtype=np.uint8)
    for base, idx in token_map.items():
        comp = rc_map.get(base, base)
        if comp in token_map:
            lookup[idx] = token_map[comp]
    return lookup


# --- Shard writer ---

class ShardWriter:
    def __init__(self, output_dir, shard_size, context, n_features):
        self.output_dir = output_dir
        self.shard_size = shard_size
        self.context = context
        self.n_features = n_features
        self.buffer = np.zeros((shard_size, context, n_features), dtype=np.float16)
        self.ptr = 0
        self.shard_idx = 0
        self.total_written = 0

    def add(self, row):
        """Add a single row of shape (context, n_features)."""
        self.buffer[self.ptr] = row
        self.ptr += 1
        if self.ptr >= self.shard_size:
            self._flush()

    def _flush(self):
        if self.ptr == 0:
            return
        path = os.path.join(self.output_dir, f"shard_{self.shard_idx:05d}.npy")
        np.save(path, self.buffer[:self.ptr])
        self.total_written += self.ptr
        self.shard_idx += 1
        self.ptr = 0
        self.buffer[:] = 0

    def finalize(self):
        self._flush()
        return self.total_written


# --- CpG extraction (mirrors unmodified legacy) ---

def find_cpg_positions(seq, context):
    """Find positions of CG dinucleotides whose context window fits in the read.

    Yields (win_start, cg_pos) for each valid CpG.
    Mirrors legacy_dataset_script_unmodified.py lines 95-119.
    """
    pad = (context - 2) // 2
    L = len(seq)
    C_TOKEN, G_TOKEN = 1, 2  # from token_map: C=1, G=2

    for i in range(L - 1):
        if seq[i] == C_TOKEN and seq[i + 1] == G_TOKEN:
            win_start = i - pad
            win_end = i + 2 + pad
            # reverse strand window bounds (for ri/rp)
            rev_start = L - win_end
            rev_end = L - win_start
            # both windows must fit within the read
            if win_start >= 0 and win_end <= L and rev_start >= 0 and rev_end <= L:
                yield win_start, win_end, rev_start, rev_end


def extract_cpg_windows(read_data, feature_idx, context, rc_lookup):
    """Extract CpG windows from a single read.

    Returns list of (fwd_row, rev_row) tuples, each of shape (context, 4).
    Feature layout: [seq, kinetic1, kinetic2, mask=0].

      - Forward view: seq + fi + fp of [win_start, win_end)
      - Reverse view: comp(seq[win_start:win_end])[::-1] + ri[rev_start:rev_end] + rp[rev_start:rev_end],
        the slice as stored (reverse-strand order), no flip
    """
    seq = read_data[:, feature_idx['seq']]
    fi = read_data[:, feature_idx['fi']]
    fp = read_data[:, feature_idx['fp']]
    ri = read_data[:, feature_idx['ri']]
    rp = read_data[:, feature_idx['rp']]

    windows = []
    for win_start, win_end, rev_start, rev_end in find_cpg_positions(seq, context):
        # --- Forward view: [seq, fi, fp, mask=0] ---
        fwd_row = np.zeros((context, 4), dtype=np.float16)
        fwd_row[:, 0] = seq[win_start:win_end]
        fwd_row[:, 1] = fi[win_start:win_end]
        fwd_row[:, 2] = fp[win_start:win_end]
        # mask stays 0.0 (real data)

        # --- Reverse view: [RC(seq) reversed, ri, rp, mask=0] ---
        # Sequence: reverse the window, then complement each token; element k is forward position win_end-1-k
        rev_seq = rc_lookup[seq[win_start:win_end].astype(np.uint8)][::-1]

        # Kinetics: ri / rp are stored in reverse-strand order (element j belongs to forward position L-1-j),
        # so ri[rev_start:rev_end] = ri[L-win_end:L-win_start] is already in the order of rev_seq: element k
        # belongs to forward position win_end-1-k. No flip.
        rev_row = np.zeros((context, 4), dtype=np.float16)
        rev_row[:, 0] = rev_seq
        rev_row[:, 1] = ri[rev_start:rev_end]
        rev_row[:, 2] = rp[rev_start:rev_end]
        # mask stays 0.0

        windows.append((fwd_row, rev_row))

    return windows


# --- Main pipeline ---

def zarr_to_methyl_memmap_v3(
    zarr_path, output_dir, config,
    context=32, shard_size=4194304, max_shards=0,
    val1_pct=0.10, val2_pct=0.10, val3_pct=0.10, seed=42
):
    """Convert Zarr to CpG methylation shards with a four-way read-level split.

    Args:
        zarr_path: Path to Zarr store (from bam_to_zarr.py)
        output_dir: Output directory (will contain train/, val1/, val2/, val3/ subdirs)
        config: Parsed data.yaml config dict
        context: Window size around each CpG
        shard_size: Max rows per shard file
        max_shards: Stop after this many train shards (0 = no limit)
        val1_pct: Fraction of reads for val1 (SSL checkpoint selection)
        val2_pct: Fraction of reads for val2 (FT recipe selection within an experiment)
        val3_pct: Fraction of reads for val3 (cross-experiment final report; one shot)
        seed: Random seed for the permutation
    """
    split_names = ("train", "val1", "val2", "val3")
    split_dirs = {name: os.path.join(output_dir, name) for name in split_names}
    for d in split_dirs.values():
        os.makedirs(d, exist_ok=True)

    # Load Zarr
    root = zarr.open(zarr_path, mode='r')
    z_data = root['data']
    indptr = root['indptr'][:]
    all_feats = root.attrs['features']

    # Feature index map
    feature_idx = {f: all_feats.index(f) for f in ['seq', 'fi', 'fp', 'ri', 'rp']}

    # RC lookup
    token_map = config['data']['token_map']
    rc_map = config['data']['rc_map']
    rc_lookup = build_rc_lookup(token_map, rc_map)

    # Schema
    output_feats = ['seq', 'kin1', 'kin2', 'mask']
    schema = {
        "output_shape": ["N", context, len(output_feats)],
        "features": output_feats,
        "fwd_kinetics": ['fi', 'fp'],
        "rev_kinetics": ['ri', 'rp'],
        "context": context,
        "dtype": "float16",
        "source": "zarr_to_methyl_memmap_v3",
        "rev_kinetics_indexing": "ri[L-win_end:L-win_start]",
        "splits": {
            "train_pct": 1.0 - val1_pct - val2_pct - val3_pct,
            "val1_pct": val1_pct,
            "val2_pct": val2_pct,
            "val3_pct": val3_pct,
            "seed": seed,
            "scheme": "permutation_v1",
        },
    }
    for split_dir in split_dirs.values():
        with open(os.path.join(split_dir, "schema.json"), "w") as f:
            json.dump(schema, f, indent=4)

    # Four-way read-level split: 0=train, 1=val1, 2=val2, 3=val3
    total_reads = len(indptr) - 1
    rng = np.random.RandomState(seed)
    perm = rng.permutation(total_reads)

    n_val1 = int(total_reads * val1_pct)
    n_val2 = int(total_reads * val2_pct)
    n_val3 = int(total_reads * val3_pct)

    split = np.zeros(total_reads, dtype=np.uint8)
    split[perm[:n_val1]] = 1
    split[perm[n_val1:n_val1 + n_val2]] = 2
    split[perm[n_val1 + n_val2:n_val1 + n_val2 + n_val3]] = 3
    # remaining indices stay 0 (train)

    # Writers
    writers = {
        name: ShardWriter(split_dirs[name], shard_size, context, len(output_feats))
        for name in split_names
    }
    split_lookup = ("train", "val1", "val2", "val3")

    # Process reads in batches for Zarr read efficiency
    batch_size = 500

    for batch_start in range(0, total_reads, batch_size):
        if max_shards and writers["train"].shard_idx >= max_shards:
            break

        batch_end = min(batch_start + batch_size, total_reads)
        chunk_start = indptr[batch_start]
        chunk_end = indptr[batch_end]

        if chunk_start == chunk_end:
            continue

        chunk = z_data[chunk_start:chunk_end, :]

        for r in range(batch_start, batch_end):
            read_start = indptr[r] - chunk_start
            read_end = indptr[r + 1] - chunk_start
            read_data = chunk[read_start:read_end, :]

            writer = writers[split_lookup[split[r]]]
            windows = extract_cpg_windows(read_data, feature_idx, context, rc_lookup)

            for fwd_row, rev_row in windows:
                writer.add(fwd_row)
                writer.add(rev_row)

    counts = {name: w.finalize() for name, w in writers.items()}
    print("Done. " + ", ".join(f"{name}: {n} windows" for name, n in counts.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CpG memmap creation v3 (reverse view unflipped)")
    parser.add_argument("--input_path", required=True, help="Zarr store path")
    parser.add_argument("--output_path", required=True, help="Output memmap directory")
    parser.add_argument("--config_path", required=True, help="data.yaml config path")
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--shard_size", type=int, default=4194304)
    parser.add_argument("--max_shards", type=int, default=0)
    parser.add_argument("--val1_pct", type=float, default=0.10)
    parser.add_argument("--val2_pct", type=float, default=0.10)
    parser.add_argument("--val3_pct", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    zarr_to_methyl_memmap_v3(
        zarr_path=args.input_path,
        output_dir=args.output_path,
        config=config,
        context=args.context,
        shard_size=args.shard_size,
        max_shards=args.max_shards,
        val1_pct=args.val1_pct,
        val2_pct=args.val2_pct,
        val3_pct=args.val3_pct,
        seed=args.seed,
    )
