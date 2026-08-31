"""AUROC vs model size at a fixed train size - headline cross-section.

Endpoint discipline (reworked 2026-08-31, methodology entry of same date):
every point is the held-out val3 AUROC of the val2-selected checkpoint,
read from the fteval outputs (inter_ssl_eval.csv; scripts/ft_eval.py
evaluate, balanced val3, limit 1M). No number in this figure comes from
the selection split: the previous version plotted the best val2 AUROC
across eval points, an oracle that is upward-biased for unstable runs -
exactly the low-n ssl trajectories. This matches the m6A benchmark's
discipline (selection on val2, endpoints on held-out val3; one figure =
one row set and one eval semantics).

Series: random and ssl_58_best under the shared joint-FT recipe
(finetune_example), plus the frozen-encoder anchor (finetune_lown_frozen,
ssl features + trained head only) where rows exist at the requested size -
the recipe-robust measure of what the SSL representation is worth at that
label budget. A missing CSV or an empty size just drops the series.

Note d128_L4 is 4 layers deep while the other archs are 8, so d_model is
a size proxy, not a parameter count.

Self-contained: plain python + polars + altair, no repo imports. Outputs
(5mc_auroc_vs_model_size_n<train-size>.svg / .png, stats_n<train-size>.json)
are written beside this script; the size suffix keeps cross-sections at
different train sizes from overwriting each other.

  python report/5mc_model_size_scaling/plot.py [--train-size 10000]
"""

import argparse
import json
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

PATHS = {
    'joint': ROOT / 'scripts/experiments/finetune_example/inter_ssl_eval.csv',
    'frozen': ROOT / 'scripts/experiments/finetune_lown_frozen/inter_ssl_eval.csv',
}
SERIES_COLORS = {  # matches init colors elsewhere; frozen green as in the trajectory figure
    'random': '#4c78a8',
    'ssl_58_best': '#f58518',
    'ssl_58_best (frozen)': '#54a24b',
}


def load_fteval(path, series_suffix=''):
    """fteval rows -> (series, arch, size, auroc); None when the CSV is absent."""
    if not path.exists():
        return None
    return (
        pl.read_csv(path)
        .select(
            (pl.col('init_name') + pl.lit(series_suffix)).alias('series'),
            'arch', 'size',
            pl.col('test_auroc').alias('auroc'),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train-size', type=int, default=10000)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    parts = []
    joint = load_fteval(PATHS['joint'])
    if joint is None:
        sys.exit(f'{PATHS["joint"]} absent - run fteval_finetune_example first')
    parts.append(joint)
    frozen = load_fteval(PATHS['frozen'], ' (frozen)')
    if frozen is None:
        print(f'note: {PATHS["frozen"]} absent, no frozen-anchor series')
    else:
        parts.append(frozen)

    df = (
        pl.concat(parts)
        .filter(pl.col('size') == args.train_size)
        .with_columns(
            pl.col('arch').str.extract(r'^d(\d+)').cast(pl.Int64).alias('d_model')
        )
        .sort('d_model')
    )
    if df.is_empty():
        sys.exit(f'no fteval rows at train_size={args.train_size}')
    for series, sub in sorted(df.group_by('series'), key=lambda kv: kv[0]):
        print(f'{series[0]}: {len(sub)} archs ({", ".join(sub["arch"])})')

    domain = [s for s in SERIES_COLORS if s in df['series'].unique()]
    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            alt.X('d_model:Q')
               .scale(type='log')
               .axis(values=sorted(df['d_model'].unique()), labelAngle=-35)
               .title('model size (d_model)'),
            alt.Y('auroc:Q').scale(zero=False).title('AUROC (held-out val3, fteval)'),
            alt.Color('series:N', sort=domain)
               .scale(domain=domain, range=[SERIES_COLORS[s] for s in domain])
               .title('series'),
            tooltip=['arch', 'series', 'auroc:Q'],
        )
        .properties(
            width=340, height=280,
            title=f'CpG methylation AUROC vs model size, n_train = {args.train_size:,}',
        )
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        out = args.out_dir / f'5mc_auroc_vs_model_size_n{args.train_size}.{ext}'
        chart.save(out)
        print(f'saved {out}')
    stats = {'train_size': args.train_size,
             'metric': 'test_auroc (fteval: val2-selected ckpt, balanced val3, limit 1M)',
             'sources': {k: str(v.relative_to(ROOT)) for k, v in PATHS.items()},
             'rows': df.sort(['series', 'd_model']).to_dicts()}
    stats_out = args.out_dir / f'stats_n{args.train_size}.json'
    stats_out.write_text(json.dumps(stats, indent=2))
    print(f'saved {stats_out}')


if __name__ == '__main__':
    main()
