"""
Reverse-translation audit of an m6A labeled memmap against its source arrays.

Re-derives the fiber routing of scripts/npy_to_m6a_memmap.py from schema.json
and partition.csv (the SAME derive_fiber_split implementation; one code path,
no drift), maps every shard row of every leaf back to its source row, and
REVERSES the conversion: tokens back to one-hot A,C,G,T, kinetics back to the
/255 domain, padding stripped. Any disagreement with the source features.npy
is counted as a mismatch.

Checks, per row:
  - padding geometry: outside the window seq/kin are 0 and mask is 1;
    inside the window mask is 0
  - tokens at the window offsets re-expand to exactly the source one-hot
  - the center token is T at the center index
  - shard kinetics == rint(source * 255), exactly (float16 holds 0-255
    integers exactly)

Structural checks (fatal): re-derived fiber -> split mapping equals
partition.csv; per-leaf shard row totals equal the routing mask counts.

Writes <memmap_root>/audit_report.json and exits nonzero on any mismatch.

Usage:
    python -m scripts.audit_m6a_memmap \\
        --memmap_root data/01_processed/val_sets/m6a_2_2.memmap \\
        --source_dir data/00_raw/labeled/m6a/PS00109_2_npy \\
        --config_path configs/data.yaml --sample 0
"""

import os
import json
import glob
import argparse
import numpy as np
import polars as pl
import yaml

from scripts.npy_to_m6a_memmap import derive_fiber_split, leaf_source_indices

ROW_CHECKS = ("padding", "tokens", "center", "kinetics")


def load_schema(memmap_root):
    paths = sorted(glob.glob(os.path.join(memmap_root, "*", "*", "schema.json")))
    if not paths:
        raise ValueError(f"No schema.json under {memmap_root}")
    with open(paths[0]) as f:
        return json.load(f)


def check_rows(shard_rows, source_rows, schema, token_map, counters):
    """Count, per check, the rows of this batch that fail reverse translation."""
    window = schema["window"]
    off = schema["window_offset"]
    context = schema["context"]
    center = schema["center_index"]
    s = shard_rows.astype(np.float64)
    pad_cols = np.r_[0:off, off + window:context]

    pad_ok = ((s[:, pad_cols, 0:3] == 0.0).all(axis=(1, 2))
              & (s[:, pad_cols, 3] == 1.0).all(axis=1)
              & (s[:, off:off + window, 3] == 0.0).all(axis=1))

    tokens = s[:, off:off + window, 0]
    onehot = (tokens[:, None, :] == np.arange(4)[None, :, None]).astype(np.float64)
    tok_ok = (onehot == source_rows[:, 0:4, :]).all(axis=(1, 2))

    center_ok = s[:, center, 0] == token_map["T"]

    kin_expected = np.rint(source_rows[:, 4:6, :] * 255.0)
    kin_ok = ((s[:, off:off + window, 1] == kin_expected[:, 0, :]).all(axis=1)
              & (s[:, off:off + window, 2] == kin_expected[:, 1, :]).all(axis=1))

    for name, ok in zip(ROW_CHECKS, (pad_ok, tok_ok, center_ok, kin_ok)):
        counters[name] += int((~ok).sum())
    counters["rows_checked"] += len(s)


def run_audit(memmap_root, source_dir, config, sample=0, sample_seed=0):
    """Audit one memmap root against its source dir. Returns the report dict."""
    schema = load_schema(memmap_root)
    token_map = config["data"]["token_map"]
    split_names = list(schema["splits"]["fractions"])
    seed = schema["splits"]["seed"]
    max_rows = schema.get("max_rows", 0)

    features = np.load(os.path.join(source_dir, "features.npy"), mmap_mode="r")
    labels = np.load(os.path.join(source_dir, "labels.npy"))
    fibers = np.load(os.path.join(source_dir, "fibers.npy"))
    n_rows = features.shape[0]
    if max_rows and max_rows < n_rows:
        n_rows = max_rows
    labels, fibers = labels[:n_rows], fibers[:n_rows]

    uniq, fiber_split, row_split = derive_fiber_split(
        fibers, schema["splits"]["fractions"], seed)

    # Structural: partition.csv must equal the re-derived mapping.
    partition = pl.read_csv(os.path.join(memmap_root, "partition.csv"))
    if partition.height != len(uniq):
        raise ValueError(f"partition.csv has {partition.height} fibers, "
                         f"re-derivation has {len(uniq)}")
    derived = pl.DataFrame({
        "fiber": uniq,
        "split": [split_names[s] for s in fiber_split],
    }).sort("fiber")
    if not partition.sort("fiber").equals(derived):
        raise ValueError("partition.csv does not match the re-derived fiber split")

    rng = np.random.RandomState(sample_seed)
    total_routed = 0
    report_leaves = {}
    for is_pos in (True, False):
        for split_idx, split in enumerate(split_names):
            leaf = os.path.join(memmap_root, "pos" if is_pos else "neg", split)
            src_idx = leaf_source_indices(row_split, labels, split_idx, is_pos)
            total_routed += len(src_idx)
            shard_paths = sorted(glob.glob(os.path.join(leaf, "shard_*.npy")))
            shard_lens = [np.load(p, mmap_mode="r").shape[0] for p in shard_paths]
            if sum(shard_lens) != len(src_idx):
                raise ValueError(f"{leaf}: {sum(shard_lens)} shard rows but "
                                 f"{len(src_idx)} routed source rows")

            counters = {name: 0 for name in ROW_CHECKS}
            counters["rows_checked"] = 0
            # Positions within the leaf to verify: all, or a seeded sample
            # proportional to leaf size.
            if sample and sample < len(src_idx):
                n_pick = max(1, int(round(sample * len(src_idx) / max(1, n_rows))))
                positions = np.sort(rng.choice(len(src_idx), size=n_pick, replace=False))
            else:
                positions = None  # full scan

            offset = 0
            for path, length in zip(shard_paths, shard_lens):
                if positions is None:
                    local = np.arange(length)
                else:
                    in_shard = positions[(positions >= offset) & (positions < offset + length)]
                    local = in_shard - offset
                if len(local):
                    shard = np.load(path, mmap_mode="r")
                    check_rows(np.asarray(shard[local]),
                               np.asarray(features[src_idx[offset + local]]),
                               schema, token_map, counters)
                offset += length

            counters["n_rows"] = int(len(src_idx))
            report_leaves[f"{'pos' if is_pos else 'neg'}/{split}"] = counters

    if total_routed != n_rows:
        raise ValueError(f"leaves cover {total_routed} rows, source has {n_rows}")

    total_checked = sum(l["rows_checked"] for l in report_leaves.values())
    total_mismatches = sum(l[c] for l in report_leaves.values() for c in ROW_CHECKS)
    report = {
        "memmap_root": os.path.abspath(memmap_root),
        "source_dir": os.path.abspath(source_dir),
        "n_source_rows": int(n_rows),
        "n_fibers": int(len(uniq)),
        "sample": int(sample),
        "rows_checked": int(total_checked),
        "total_mismatches": int(total_mismatches),
        "leaves": report_leaves,
        "ok": total_mismatches == 0,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reverse-translation audit of an m6A memmap")
    parser.add_argument("--memmap_root", required=True)
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--sample", type=int, default=0,
                        help="0 = verify every row; N = seeded sample of ~N rows overall")
    args = parser.parse_args()

    with open(args.config_path) as f:
        config = yaml.safe_load(f)

    report = run_audit(args.memmap_root, args.source_dir, config, sample=args.sample)
    out_path = os.path.join(args.memmap_root, "audit_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=4)
    for leaf, c in report["leaves"].items():
        bad = {k: v for k, v in c.items() if k in ROW_CHECKS and v}
        status = f"MISMATCH {bad}" if bad else "ok"
        print(f"{leaf}: {c['rows_checked']:,}/{c['n_rows']:,} rows checked, {status}")
    print(f"Audit {'PASSED' if report['ok'] else 'FAILED'}: "
          f"{report['rows_checked']:,} rows, {report['total_mismatches']} mismatches "
          f"-> {out_path}")
    raise SystemExit(0 if report["ok"] else 1)
