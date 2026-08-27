"""Dump per-window predictions from a fine-tuned CpG classifier to parquet.

Standalone inference step: load a best_ckpt.pt (either generation, via
scripts.utils.load_classifier), run a forward pass over one labeled split, and
write one parquet row per window with a stable identifier, the prediction, and
(optionally) the exact post-normalization model input.

    python -m scripts.predict \
        --checkpoint <run_dir>/best_ckpt.pt \
        --pos-data data/01_processed/val_sets/cpg_pos_v2.memmap/val3 \
        --neg-data data/01_processed/val_sets/cpg_neg_v2.memmap/val3 \
        --split-name val3 --limit 200000 \
        --out <run_dir>/preds_val3.parquet

Row identity is (label, shard, row): the dataset is loaded with balance=True
and iterated with shuffle=False, so the mapping from dataset index to shard
coordinates is the same divmod arithmetic as LabeledMemmapDataset.__getitem__.
The shard file basename is recorded too, so ids stay stable if shards are ever
added. Read names do not survive into the memmaps; this is the finest stable
identifier available.

--no-balance skips the equal-shard-count truncation. Natural prevalence needs
--limit 0 as well: a nonzero --limit is still split between the classes by
the dataset's limit arithmetic, so the dump comes out ~50/50 regardless of
balance (the script warns when the two are combined). This is the m6A
evaluation path: AUPR is prevalence-dependent, so numbers meant to sit in one
table with the center-IPD floor and the fibertools reference CNN must come
from `--limit 0 --no-balance` dumps. The identity mapping is unchanged: it
mirrors __getitem__ in either balance mode.

Reproducing a run's training subset: subset selection in finetune.py is
deterministic first-N per class (LabeledMemmapDataset with balance=True), so
`--split-name train --limit <train_size>` on the training dirs re-selects
exactly the rows that run trained on. No seed is involved. When --limit is
smaller than the run's train_size (e.g. 200k of an 8M run) the dump is a
prefix of the training rows, not the whole set.

Feature columns (seq, kin1, kin2, mask; list[f32] length context) are the
model input after the checkpoint's own KineticsNorm. ~40-100 MB per 200k rows;
pass --no-features for KB-scale dumps.
"""

import argparse
import os

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from smrt_foundation.dataset import LabeledMemmapDataset
from scripts.utils.load_classifier import load_classifier_ckpt

FEATURE_NAMES = ['seq', 'kin1', 'kin2', 'mask']


def identity_columns(ds):
    """Vectorised (label, shard, row, shard_file) for dataset indices 0..len-1.

    Mirrors LabeledMemmapDataset.__getitem__: indices below pos_len are
    positives, the rest negatives; within a class, divmod by the class shard
    size gives (shard, row). Valid only for shuffle=False iteration order.
    """
    n = len(ds)
    idx = np.arange(n)
    is_pos = idx < ds.pos_len
    local = np.where(is_pos, idx, idx - ds.pos_len)
    sz = np.where(is_pos, max(ds.pos_sz, 1), max(ds.neg_sz, 1))
    shard = (local // sz).astype(np.int64)
    row = (local % sz).astype(np.int64)
    label = is_pos.astype(np.int8)
    pos_names = [os.path.basename(p) for p in ds.pos_paths]
    neg_names = [os.path.basename(p) for p in ds.neg_paths]
    shard_file = [pos_names[s] if p else neg_names[s]
                  for p, s in zip(is_pos, shard)]
    return label, shard, row, shard_file


def run_inference(model, ds, device, batch_size, keep_features):
    """Forward pass over `ds` in index order. Returns (logits, features|None)."""
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = model.to(device)
    model.eval()
    logits, feats = [], []
    with torch.no_grad():
        for x, _ in dl:
            if keep_features:
                feats.append(x.numpy().astype(np.float32))
            out = model(x.to(device))
            logits.append(out.squeeze(-1).float().cpu().numpy())
    logits = np.concatenate(logits)
    features = np.concatenate(feats) if keep_features else None
    return logits, features


def main():
    ap = argparse.ArgumentParser(
        description="Dump per-window classifier predictions to parquet.",
        epilog="With --limit below a run's train_size, a train dump is a prefix "
               "of the training rows (selection is first-N per class), not the "
               "whole training set.",
    )
    ap.add_argument('--checkpoint', required=True, help='best_ckpt.pt (either generation)')
    ap.add_argument('--pos-data', required=True, help='positive-class shard dir for this split')
    ap.add_argument('--neg-data', required=True, help='negative-class shard dir for this split')
    ap.add_argument('--split-name', required=True,
                    help="recorded in the 'split' column, e.g. train/val2/val3")
    ap.add_argument('--out', required=True, help='output parquet path')
    ap.add_argument('--limit', type=int, default=0,
                    help='total row cap, split between classes as in training (0 = all)')
    ap.add_argument('--batch-size', type=int, default=1024)
    ap.add_argument('--gpu', type=int, default=0, help='cuda device index; -1 for CPU')
    ap.add_argument('--no-features', action='store_true',
                    help='skip the per-window model-input columns (KB-scale dump)')
    ap.add_argument('--no-balance', action='store_true',
                    help='no shard-count truncation: dump at natural prevalence')
    args = ap.parse_args()

    if args.no_balance and args.limit > 0:
        print("WARNING: --no-balance with --limit > 0 still splits the limit "
              "between classes (~50/50 dump); only --limit 0 is "
              "natural-prevalence.")

    device = torch.device(f'cuda:{args.gpu}') if args.gpu >= 0 else torch.device('cpu')
    model, norm, meta = load_classifier_ckpt(args.checkpoint)
    print(f"checkpoint: {args.checkpoint}")
    print(f"  arch={meta.get('arch_name')} init={meta.get('init_name')} "
          f"train_size={meta.get('train_size')} step={meta.get('step')}")

    ds = LabeledMemmapDataset(args.pos_data, args.neg_data,
                              limit=args.limit, norm_fn=norm,
                              balance=not args.no_balance)
    print(f"split {args.split_name}: {len(ds):,} rows "
          f"({ds.pos_len:,} pos + {ds.neg_len:,} neg), limit={args.limit:,}")

    logits, features = run_inference(model, ds, device, args.batch_size,
                                     keep_features=not args.no_features)
    label, shard, row, shard_file = identity_columns(ds)

    columns = {
        'split': pl.Series('split', [args.split_name] * len(ds)),
        'label': pl.Series('label', label),
        'shard': pl.Series('shard', shard),
        'shard_file': pl.Series('shard_file', shard_file),
        'row': pl.Series('row', row),
        'logit': pl.Series('logit', logits.astype(np.float32)),
        'prob': pl.Series('prob', (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)),
    }
    if features is not None:
        for c, name in enumerate(FEATURE_NAMES):
            columns[name] = pl.Series(name, features[:, :, c]).cast(pl.List(pl.Float32))
    # Run metadata as ordinary columns: constant per file, dictionary-encodes to
    # ~nothing in parquet, and makes concat + facet trivial downstream. Legacy
    # ds_grid_v3 checkpoints lack arch_name/init_name/train_size (null there).
    df = pl.DataFrame(columns).with_columns([
        pl.lit(meta.get('arch_name')).alias('arch_name'),
        pl.lit(meta.get('init_name')).alias('init_name'),
        pl.lit(meta.get('train_size'), dtype=pl.Int64).alias('train_size'),
        pl.lit(meta.get('step'), dtype=pl.Int64).alias('step'),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.write_parquet(args.out)
    mb = os.path.getsize(args.out) / 1e6
    print(f"wrote {df.height:,} rows x {df.width} cols to {args.out} ({mb:.1f} MB)")


if __name__ == '__main__':
    main()
