"""Collect per-dump endpoint metrics from every prediction dump into one flat
parquet: one row per preds_<split>.parquet (experiment, recipe, init, arch,
size, rep, checkpoint step, row count, prevalence, AUPR, AUROC, ranked_by).

    python -m scripts.pred_collect \
        --exp m6a_grid_2_2=scripts/experiments/m6a_grid_2_2 \
        --exp m6a_frozen_full=scripts/experiments/m6a_frozen_full \
        --out data/02_analysis/pred_metrics.parquet [--split val3] [--workers 4]

The pred-side twin of scripts/ft_collect.py. The m6A benchmark's
pre-registered endpoint is AUPR at natural prevalence on FULL val3
(methodology 2026-08-27/28); that number lives only inside the
natural-prevalence dumps, so the figures used to glob the run dirs and each
recompute it. This collector computes it once, with provenance, and the
figures read the parquet at a fixed path (methodology 2026-09-07).

`natural` marks a dump whose positive rate is outside 0.35-0.65 (the
figures' long-standing balanced-dump guard): the CpG dumps are balanced
200k-row dumps and get natural = false; their endpoint is fteval's AUROC.
Consumers filter on it. Layouts walked: `<init>/<arch>/n<size>[_r<rep>]/`
and `<recipe>/<init>/<arch>/n<size>[_r<rep>]/` (recipe null otherwise).
Missing or empty dumps are skipped with a note, never fabricated.

Rows are ranked by the `logit` column, never by `prob` (since 2026-09-29).
scripts/predict.py stores prob as a float32 sigmoid, which equals 1.0 exactly
for every logit >= 24 ln 2 = 16.64; a confident model puts most of its
positives into that tie group and the ranking inside it is lost, which lowered
the m6A AUPR by up to 0.077 in one dump (analysis/m6a_prob_saturation,
methodology 2026-09-29). AUPR and AUROC depend on the order of the scores
only, so the logit gives the same value as an exact probability would. A dump
without a logit column raises: there is no fallback to prob.
"""
import argparse
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

LEAF_RE = re.compile(r'^n(\d+)(?:_r(\d+))?$')
BALANCED = (0.35, 0.65)


def walk_dumps(exp_dir, split='val3'):
    """Yield (recipe|None, init_name, arch, size, rep, path) per dump."""
    for path in sorted(Path(exp_dir).rglob(f'preds_{split}.parquet')):
        rel = path.relative_to(exp_dir).parts
        if len(rel) == 5:
            recipe, init_name, arch, leaf, _ = rel
        elif len(rel) == 4:
            recipe = None
            init_name, arch, leaf, _ = rel
        else:
            continue
        m = LEAF_RE.match(leaf)
        if not m:
            continue
        yield recipe, init_name, arch, int(m.group(1)), int(m.group(2) or 0), path


def dump_metrics(path):
    """Endpoint metrics of one dump: n_rows, n_pos, prevalence, natural,
    auprc, auroc (both ranked by logit), step. None for an empty dump."""
    lf = pl.scan_parquet(path)
    df = lf.select('label', 'logit').collect()
    if df.height == 0:
        return None
    y = df['label'].to_numpy().astype(np.int8)
    s = df['logit'].to_numpy().astype(np.float64)
    prevalence = float(y.mean())
    step = lf.select(pl.col('step').first()).collect().item() if 'step' in lf.collect_schema().names() else None
    return {
        'step': None if step is None else int(step),
        'n_rows': int(len(y)),
        'n_pos': int(y.sum()),
        'prevalence': prevalence,
        'natural': not (BALANCED[0] < prevalence < BALANCED[1]),
        'auprc': float(average_precision_score(y, s)),
        'auroc': float(roc_auc_score(y, s)),
        'ranked_by': 'logit',
    }


def _job(args):
    ident, path = args
    m = dump_metrics(path)
    return ident, str(path), m


def collect(experiments, split='val3', workers=4):
    """experiments: [(name, exp_dir)] -> DataFrame, one row per dump."""
    jobs = []
    for name, exp_dir in experiments:
        for recipe, init_name, arch, size, rep, path in walk_dumps(exp_dir, split):
            ident = {'experiment': name, 'recipe': recipe, 'init_name': init_name,
                     'arch': arch, 'size': size, 'rep': rep, 'split': split}
            jobs.append((ident, path))
    rows = []
    # spawn, not fork: a forked child inherits polars' thread pool state and
    # deadlocks on its first parquet read whenever the parent has already
    # touched polars (pytest does; so does any notebook).
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=ctx) as pool:
        for ident, path, m in pool.map(_job, jobs, chunksize=1):
            if m is None:
                print(f'  skipping empty {path}', file=sys.stderr)
                continue
            rows.append({**ident, **m, 'path': path})
    if not rows:
        sys.exit(f'no preds_{split}.parquet found under {[d for _, d in experiments]}')
    df = pl.DataFrame(rows, infer_schema_length=None)
    return (df.with_columns(pl.col('recipe').cast(pl.Utf8), pl.col('step').cast(pl.Int64))
              .sort(['experiment', 'init_name', 'arch', 'size', 'rep']))


def main():
    ap = argparse.ArgumentParser(description='Collect prediction-dump endpoint metrics into one parquet.')
    ap.add_argument('--exp', action='append', required=True, metavar='NAME=DIR',
                    help='experiment name and its run-tree dir (repeatable)')
    ap.add_argument('--split', default='val3')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    experiments = []
    for spec in args.exp:
        if '=' not in spec:
            sys.exit(f'--exp expects NAME=DIR, got {spec!r}')
        name, d = spec.split('=', 1)
        experiments.append((name, Path(d).resolve()))
    df = collect(experiments, args.split, args.workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.write_parquet(args.out)
    print(f'{df.height} dumps -> {args.out}')
    print(df.group_by('experiment').agg(pl.len().alias('dumps'), pl.col('natural').sum().alias('natural'),
                                        pl.col('rep').max().alias('max_rep')).sort('experiment'))


if __name__ == '__main__':
    main()
