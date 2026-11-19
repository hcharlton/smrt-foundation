"""Join fine-tune fteval CSVs into the single analysis parquet.

The non-scattered interface for by-hand analysis: one row per
(experiment, init, arch, size, rep), wide metric columns, no aggregation --
means/SDs over replicates are the analyst's choice downstream. Registered as
the `ft_collect` gwf target (workflow.py), whose declared inputs are every
experiment's inter_ssl_eval.csv, so it runs after the ftevals.

    python -m scripts.ft_collect \
        --exp finetune_example=scripts/experiments/finetune_example/inter_ssl_eval.csv \
        --exp m6a_grid_2_2=scripts/experiments/m6a_grid_2_2/inter_ssl_eval.csv \
        --out data/02_analysis/ft_metrics.parquet

CSVs written before the replicate change lack the rep/seed/subset_offset
columns; those rows are the canonical single runs, so the gaps are filled
with their factual values (rep 0, seed 42, offset 0) rather than nulls.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

LEGACY_FILL = {'rep': 0, 'seed': 42, 'subset_offset': 0}


def main():
    ap = argparse.ArgumentParser(description="Join fteval CSVs into one parquet.")
    ap.add_argument('--exp', action='append', required=True, metavar='NAME=CSV',
                    help='experiment name and its inter_ssl_eval.csv; repeatable')
    ap.add_argument('--out', required=True, help='output parquet path')
    args = ap.parse_args()

    frames = []
    for spec in args.exp:
        name, sep, csv_path = spec.partition('=')
        if not sep or not name or not csv_path:
            sys.exit(f"--exp expects NAME=CSV, got {spec!r}")
        path = Path(csv_path)
        if not path.exists():
            sys.exit(f"missing fteval CSV for {name!r}: {path}")
        frames.append(pl.read_csv(path).with_columns(pl.lit(name).alias('experiment')))

    df = pl.concat(frames, how='diagonal_relaxed')
    df = df.with_columns([
        (pl.col(c).fill_null(v) if c in df.columns else pl.lit(v).alias(c))
        for c, v in LEGACY_FILL.items()
    ])
    df = (
        df.select(['experiment'] + [c for c in df.columns if c != 'experiment'])
        .sort(['experiment', 'init_name', 'arch', 'size', 'rep'])
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    print(f"wrote {df.height} rows x {df.width} cols to {out}")
    print(df.group_by('experiment').len().sort('experiment'))


if __name__ == '__main__':
    main()
