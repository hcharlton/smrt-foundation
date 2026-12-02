"""Zarr to sharded SSL memmap (full-read segments, raw values), v3: both strand views built from their own kinetics.

Successor of the first SSL writer's raw path (2026-09-19, scripts/readme.md defect C; the first writer is in archive/scripts, git tag archive-part-a):
same command line as the memmap_raw gwf target, same shard layout (shard_size, context, [seq, fi, fp, mask]),
dtype float16, pad convention (mask 1.0 = padding) and row order (per read, per segment: forward row, then
reverse row). The zarr must hold every read in native orientation (scripts.bam_to_zarr_v3, defect B).

For the segment [start, end) of a read of length L:
  - forward row: seq, fi, fp at [start, end)
  - reverse row: the reverse-complemented sequence of [start, end) with ri, rp at [L-end, L-start). PacBio
    stores the reverse tags from the last base to the first (element j belongs to forward position L-1-j),
    so that slice is already in the order of the reverse-complemented sequence: element k of the row is
    forward position end-1-k in both columns. The old writer flipped sequence and kinetics by the same index
    (np.flip(read_rev[start:end])), which paired the sequence of one stretch with the kinetics of another.

    python -m scripts.zarr_to_memmap_v3 --input_path <zarr> --output_path <memmap> --config_path configs/data.yaml \\
        --shard_size 16384 --max_shards 0 --context 4096 --fwd_features seq fi fp --rev_features seq ri rp \\
        --reverse_complement
"""

import os
import math
import json
import sys
import numpy as np
import zarr
import argparse
import yaml
from smrt_foundation.normalization import build_rc_lookup


class ShardWriter:
    def __init__(self, output_dir, shard_size, context, num_features):
        self.output_dir = output_dir
        self.shard_size = shard_size
        self.pad_value = 1.0
        self.data_value = 0.0
        self.shape = (shard_size, context, num_features)
        self.buffer = np.zeros(self.shape, dtype=np.float16)
        self.buffer[:, :, -1] = self.pad_value  # padding channel set to padding value
        self.ptr = 0  # tracks sample idx in shard
        self.shard_idx = 0

    def add(self, data):
        """Adds a single segment to the buffer. Flushes if full."""
        if self.ptr >= self.shard_size:
            self._flush()
        # data shape: (segment length, features); buffer shape: (shard, context, features)
        self.buffer[self.ptr, :data.shape[0], :] = data
        self.ptr += 1

    def _flush(self):
        save_path = os.path.join(self.output_dir, f"shard_{self.shard_idx:05d}.npy")
        data_to_save = self.buffer[:self.ptr] if self.ptr < self.shard_size else self.buffer
        np.save(save_path, data_to_save)
        self.shard_idx += 1
        self.ptr = 0
        self.buffer.fill(0.0)
        self.buffer[:, :, -1] = self.pad_value

    def finalize(self):
        if self.ptr > 0:
            self._flush()


def zarr_to_sharded_memmap_v3(
    zarr_path, output_dir, config,
    fwd_features=['seq', 'fi', 'fp'],
    rev_features=['seq', 'ri', 'rp'],
    context=4096, shard_size=16384, max_shards=0,
):
    root = zarr.open(zarr_path, mode='r')
    if root.attrs.get('orientation') != 'native':
        # refused before the output directory exists, so gwf never takes an empty directory for a finished store
        raise ValueError(f"{zarr_path} does not declare orientation='native': build it with scripts.bam_to_zarr_v3 "
                         f"(the original writer keeps the reverse-mapped reads of an aligned BAM as stored, "
                         f"scripts/readme.md defect B)")
    os.makedirs(output_dir, exist_ok=True)

    rc_lookup = build_rc_lookup(config)
    output_feats = fwd_features + ['mask']
    seq_idx_rev = rev_features.index('seq')

    with open(os.path.join(output_dir, "schema.json"), "w") as f:
        json.dump({
            "output_shape": ["Batch", context, len(output_feats)],
            "features": output_feats,
            "normalization": 'raw',
            "reverse_complement": True,
            "rev_kinetics_indexing": "ri[L-end:L-start]",
            "dtype": "float16"
        }, f, indent=4)

    writer = ShardWriter(output_dir, shard_size, context, len(output_feats))
    z_data = root['data']
    indptr = root['indptr'][:]

    # column indices of the features we use, in the loaded array
    all_feats = root.attrs['features']
    load_indices = list(set([all_feats.index(f) for f in fwd_features + rev_features]))
    idx_map = {orig: i for i, orig in enumerate(load_indices)}
    fwd_local = [idx_map[all_feats.index(f)] for f in fwd_features]
    rev_local = [idx_map[all_feats.index(f)] for f in rev_features]

    batch_size = 1000
    total_reads = len(indptr) - 1

    for i in range(0, total_reads, batch_size):
        if max_shards and writer.shard_idx > max_shards: break

        idx_start, idx_end = indptr[i], indptr[min(i + batch_size, total_reads)]
        chunk = z_data[idx_start:idx_end, load_indices].astype(np.float32)
        b_fwd, b_rev = chunk[:, fwd_local], chunk[:, rev_local]

        local_ptr = 0
        for r in range(i, min(i + batch_size, total_reads)):
            r_len = indptr[r + 1] - indptr[r]
            read_fwd = b_fwd[local_ptr:local_ptr + r_len]  # [seq, fi, fp] of one read
            read_rev = b_rev[local_ptr:local_ptr + r_len]  # [seq, ri, rp] of one read, ri / rp in reverse-strand order
            local_ptr += r_len

            num_segs = math.ceil(r_len / context)
            for s in range(num_segs):
                start, end = s * context, min((s + 1) * context, r_len)

                # --- forward view ---
                seg = np.zeros((end - start, len(output_feats)), dtype=np.float16)
                seg[:, :-1] = read_fwd[start:end]
                seg[:, -1] = writer.data_value
                writer.add(seg)

                # --- reverse view of [start, end): reverse-complemented sequence with the reverse-strand
                # kinetics of the same base pairs, ri[r_len-end : r_len-start] as stored, no flip ---
                rev = read_rev[r_len - end:r_len - start].copy()
                rev[:, seq_idx_rev] = rc_lookup[read_rev[start:end, seq_idx_rev][::-1].astype(np.int8)].astype(np.float32)
                seg = np.zeros((end - start, len(output_feats)), dtype=np.float16)
                seg[:, :-1] = rev
                seg[:, -1] = writer.data_value
                writer.add(seg)

    writer.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SSL memmap creation v3 (raw values, both views from their own kinetics)")
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--max_shards", type=int, default=0)
    parser.add_argument("--shard_size", type=int, default=16384)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--fwd_features", nargs='+', default=['seq', 'fi', 'fp'])
    parser.add_argument("--rev_features", nargs='+', default=['seq', 'ri', 'rp'])
    parser.add_argument("--reverse_complement", action="store_true",
                        help="accepted for the memmap_raw command line; the reverse view is always the "
                             "reverse-complemented sequence, so this flag is required")

    args = parser.parse_args()
    if not args.reverse_complement:
        sys.exit("zarr_to_memmap_v3: the reverse view is always the reverse-complemented sequence; pass --reverse_complement")
    with open(args.config_path, 'r') as f: config = yaml.safe_load(f)

    zarr_to_sharded_memmap_v3(
        zarr_path=args.input_path,
        output_dir=args.output_path,
        config=config,
        context=args.context,
        shard_size=args.shard_size,
        max_shards=args.max_shards,
        fwd_features=args.fwd_features,
        rev_features=args.rev_features,
    )
