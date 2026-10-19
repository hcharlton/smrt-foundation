"""Collect a fine-tune experiment's per-run results.csv files into two flat
parquets: one row per RUN (trajectory metrics, selection numbers, provenance)
and one row per EVAL POINT (the curves themselves, with the same provenance).

    python -m scripts.grid_collect collect \
        --exp_dir scripts/experiments/finetune_recipe_grid [--arch d128_L4] \
        --out-runs data/02_analysis/finetune_recipe_grid_runs.parquet \
        --out-curves data/02_analysis/finetune_recipe_grid_curves.parquet
    python -m scripts.grid_collect merge \
        --shard-runs a_runs.parquet b_runs.parquet --shard-curves a_curves.parquet b_curves.parquet \
        --out-runs ... --out-curves ...

Built for the recipe grid (workflow.py registers `collect_<exp>` when a
config sets `analysis.collect: true`; grids with more runs than Slurm's
per-job dependency cap are collected per arch with `--arch` and merged), but
`collect` walks any experiment dir:
the 5-part `<recipe>/<init>/<arch>/n<size>[_r<rep>]/results.csv` layout and
the 4-part recipe-less one (recipe = null). Run it on the landed grids to
get the same trajectory metrics for the early-stopped recipe.

Per-run metrics, all from the run's own val2 curve (results.csv), never
from val3:
    n_evals, last_step, total_steps (planned, from the config's scaling
    block), reached_end (last_step >= total_steps),
    best_val_auroc / best_auroc_step, final_val_auroc, still_rising (the
    AUROC max sits at the last eval point),
    sel_step / val_auroc_at_sel / best_val_accuracy (the accuracy-selected
    checkpoint = best_ckpt.pt; first max on ties, as finetune.py saves it),
    amp (mean |dAUROC| between consecutive eval points),
    flips (fraction of consecutive dAUROC pairs that change sign; 0.5 is a
    pure zigzag; null with fewer than 3 points),
    max_drop (largest single-interval AUROC fall),
    drawdown (best - final AUROC),
    vloss_min / vloss_final_over_min (memorisation: how far val loss climbs
    back above its minimum by the last eval).
Provenance: recipe, init_name, arch, size, rep, seed, subset_offset,
head_lr, encoder_lr, max_lr, pct_start, train_top_blocks, train_bs (from the
CSV's own columns where present; legacy CSVs leave the newer ones null;
train_bs added 2026-10-16 for the batch-size axis of the from-scratch search).
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

LEAF_RE = re.compile(r'^n(\d+)(?:_r(\d+))?$')

# results.csv columns that may be absent in older runs; read as these dtypes.
PROVENANCE_DTYPES = {
    'rep': pl.Int64, 'seed': pl.Int64, 'subset_offset': pl.Int64,
    'recipe': pl.Utf8, 'pct_start': pl.Float64, 'train_top_blocks': pl.Int64,
    'head_lr': pl.Float64, 'encoder_lr': pl.Float64, 'max_lr': pl.Float64,
}


def compute_total_steps(train_size, batch_size, scaling):
    """finetune.compute_step_budget's total_steps, restated here so the
    collector needs no torch import: clamp(max_epochs * ceil(n / bs),
    min_steps, max_steps) with bs capped at n."""
    bs = min(batch_size, train_size)
    steps_per_epoch = math.ceil(train_size / bs)
    return min(max(scaling['max_epochs'] * steps_per_epoch, scaling['min_steps']),
               scaling['max_steps'])


def walk_runs(exp_dir, arch=None):
    """Yield (recipe|None, init_name, arch, size, rep, csv_path) per run,
    optionally only for one arch."""
    for csv_path in sorted(Path(exp_dir).rglob('results.csv')):
        rel = csv_path.relative_to(exp_dir).parts
        if len(rel) == 5:
            recipe, init_name, run_arch, leaf, _ = rel
        elif len(rel) == 4:
            recipe = None
            init_name, run_arch, leaf, _ = rel
        else:
            continue
        if arch is not None and run_arch != arch:
            continue
        m = LEAF_RE.match(leaf)
        if not m:
            continue
        yield recipe, init_name, run_arch, int(m.group(1)), int(m.group(2) or 0), csv_path


def read_results(csv_path):
    df = pl.read_csv(csv_path, null_values=[''],
                     schema_overrides={k: v for k, v in PROVENANCE_DTYPES.items()})
    for col, dtype in PROVENANCE_DTYPES.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    return df.sort('step')


def trajectory_metrics(df, total_steps):
    """Per-run metrics from one sorted results.csv frame (see module doc)."""
    a = df['val_auroc'].to_numpy().astype(float)
    acc = df['val_accuracy'].to_numpy().astype(float)
    vl = df['val_loss'].to_numpy().astype(float)
    steps = df['step'].to_numpy()
    k = len(a)
    d = np.diff(a) if k > 1 else np.array([])
    best_i = int(np.argmax(a))
    sel_i = int(np.argmax(acc))          # first max, as finetune.py's `score > best`
    flips = (float(np.mean(np.sign(d[1:]) != np.sign(d[:-1])))
             if k >= 3 else None)
    return {
        'n_evals': k,
        'last_step': int(steps[-1]),
        'total_steps': int(total_steps),
        'reached_end': bool(steps[-1] >= total_steps),
        'best_val_auroc': float(a[best_i]),
        'best_auroc_step': int(steps[best_i]),
        'final_val_auroc': float(a[-1]),
        'still_rising': bool(best_i == k - 1),
        'sel_step': int(steps[sel_i]),
        'val_auroc_at_sel': float(a[sel_i]),
        'best_val_accuracy': float(acc[sel_i]),
        'amp': float(np.mean(np.abs(d))) if k > 1 else None,
        'flips': flips,
        'max_drop': float(np.max(np.clip(-d, 0, None))) if k > 1 else None,
        'drawdown': float(a[best_i] - a[-1]),
        'vloss_min': float(np.min(vl)),
        'vloss_final_over_min': float(vl[-1] - np.min(vl)),
    }


def collect(exp_dir, config, arch=None):
    """(runs_df, curves_df) for every results.csv under exp_dir (one arch
    when `arch` is given)."""
    scaling = config['scaling']
    batch_size = int(config['classifier']['batch_size'])
    run_rows, curve_frames = [], []
    for recipe, init_name, run_arch, size, rep, csv_path in walk_runs(exp_dir, arch):
        df = read_results(csv_path)
        if df.height == 0:
            print(f"  skipping empty {csv_path}", file=sys.stderr)
            continue
        ident = {'recipe': recipe, 'init_name': init_name, 'arch': run_arch,
                 'size': size, 'rep': rep}
        last = df.row(-1, named=True)
        prov = {k: last.get(k) for k in ('seed', 'subset_offset', 'head_lr',
                                          'encoder_lr', 'max_lr', 'pct_start',
                                          'train_top_blocks', 'train_bs')}
        total_steps = compute_total_steps(size, batch_size, scaling)
        run_rows.append({**ident, **prov, **trajectory_metrics(df, total_steps),
                         'results_csv': str(csv_path)})
        curve_frames.append(
            df.drop([c for c in ('rep', 'recipe') if c in df.columns])
              .with_columns([pl.lit(v, dtype=(pl.Utf8 if v is None else None)).alias(k)
                             for k, v in ident.items()])
        )
    if not run_rows:
        sys.exit(f"no results.csv found under {exp_dir}" + (f" for arch {arch}" if arch else ""))
    runs = pl.DataFrame(run_rows, infer_schema_length=None)
    # Explicit dtypes for the columns that are all-null in recipe-less dirs.
    runs = runs.with_columns([
        pl.col('recipe').cast(pl.Utf8), pl.col('pct_start').cast(pl.Float64),
        pl.col('train_top_blocks').cast(pl.Int64), pl.col('flips').cast(pl.Float64),
    ])
    curves = pl.concat(curve_frames, how='diagonal_relaxed')
    return runs, curves


def merge(shard_runs, shard_curves):
    """Concatenate per-shard parquets (same schema by construction)."""
    runs = pl.concat([pl.read_parquet(p) for p in shard_runs], how='diagonal_relaxed')
    curves = pl.concat([pl.read_parquet(p) for p in shard_curves], how='diagonal_relaxed')
    return runs, curves


def _write(runs, curves, out_runs, out_curves):
    for out in (out_runs, out_curves):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    runs.write_parquet(out_runs)
    curves.write_parquet(out_curves)
    n_recipes = runs['recipe'].n_unique()
    print(f"{runs.height} runs ({n_recipes} recipes, {runs['init_name'].n_unique()} inits, "
          f"{runs['arch'].n_unique()} archs) -> {out_runs}")
    print(f"{curves.height} eval points -> {out_curves}")
    print(f"reached_end: {int(runs['reached_end'].sum())}/{runs.height}; "
          f"still_rising: {int(runs['still_rising'].sum())}")


def main():
    ap = argparse.ArgumentParser(description="Collect per-run results.csv files into flat parquets.")
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect', help='walk an experiment dir')
    c.add_argument('--exp_dir', required=True, help='experiment dir (parent of the run tree)')
    c.add_argument('--config', default=None,
                   help='config.yaml for the planned step budget (default <exp_dir>/config.yaml)')
    c.add_argument('--arch', default=None, help='collect this arch only (one shard of a big grid)')
    c.add_argument('--out-runs', required=True, help='one row per run')
    c.add_argument('--out-curves', required=True, help='one row per eval point')
    m = sub.add_parser('merge', help='concatenate per-shard parquets')
    m.add_argument('--shard-runs', nargs='+', required=True)
    m.add_argument('--shard-curves', nargs='+', required=True)
    m.add_argument('--out-runs', required=True)
    m.add_argument('--out-curves', required=True)
    args = ap.parse_args()

    if args.cmd == 'collect':
        exp_dir = Path(args.exp_dir).resolve()
        with open(args.config or exp_dir / 'config.yaml') as fh:
            config = yaml.safe_load(fh)
        runs, curves = collect(exp_dir, config, args.arch)
    else:
        runs, curves = merge(args.shard_runs, args.shard_curves)
    _write(runs, curves, args.out_runs, args.out_curves)


if __name__ == '__main__':
    main()
