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

Replicates (2026-09-01): fteval emits one row per (init, arch, size, rep);
rep r trains on a disjoint chunk with seed 42+r. Cells with several reps
draw the mean with min-max whiskers plus faint per-rep points; a cell with
one rep stays a bare point (single run - the fteval `rep` column is absent
entirely in pre-replicate CSVs, read as rep 0). No CIs at n <= 5.

Series: random and ssl_58_best under the shared joint-FT recipe
(finetune_example; early-stopped, the landed grid), plus both inits under
the full-budget frozen readout (finetune_frozen_full, 2026-09-04: encoder
frozen, head trained to the planned step budget with no early stop, same
chunks and seeds per rep). ssl (frozen) is the recipe-robust measure of what
the SSL representation is worth at that label budget; random (frozen) is
its feature-quality control (random features under the identical head).
Until 2026-09-07 the frozen series was the truncated ssl-only anchor
(finetune_lown_frozen, 1k/5k, early-stopped); its rows remain in
data/02_analysis/ft_metrics.parquet. A missing CSV or an empty size just
drops the series.

Note d128_L4 is 4 layers deep while the other archs are 8, so d_model is
a size proxy, not a parameter count.

The dashed rule is the no-model IPD floor (analysis/5mc_ipd_floor: rank
val3 rows by the raw codec IPD at the best single window position;
AUROC is prevalence-invariant so the full-split floor is commensurable
with the balanced fteval endpoints) - the same anchor bar the m6A
figures carry. Omitted with a note if the floor stats are absent.

Self-contained: plain python + polars + altair, no repo imports. Outputs
(5mc_auroc_vs_model_size_n<train-size>.svg / .png, stats_n<train-size>.json)
are written beside this script; the size suffix keeps cross-sections at
different train sizes from overwriting each other. By default every train
size present in the fteval rows is rendered; --train-size restricts to one.

  python analysis/5mc_model_size_scaling/plot.py [--train-size 10000]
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
    'frozen': ROOT / 'scripts/experiments/finetune_frozen_full/inter_ssl_eval.csv',
}
FLOOR_STATS = ROOT / 'analysis/5mc_ipd_floor/stats.json'
SERIES_COLORS = {  # matches init colors elsewhere; frozen greens as in the trajectory figure
    'random': '#4c78a8',
    'ssl_58_best': '#f58518',
    'random (frozen)': '#72b7b2',
    'ssl_58_best (frozen)': '#54a24b',
}


def load_fteval(path, series_suffix=''):
    """fteval rows -> (series, arch, size, rep, auroc); None when the CSV is absent."""
    if not path.exists():
        return None
    df = pl.read_csv(path)
    if 'rep' not in df.columns:  # pre-replicate CSV: every row is the single run
        df = df.with_columns(pl.lit(0, dtype=pl.Int64).alias('rep'))
    return df.select(
        (pl.col('init_name') + pl.lit(series_suffix)).alias('series'),
        'arch', 'size', 'rep',
        pl.col('test_auroc').alias('auroc'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train-size', type=int, default=None,
                        help='render only this size (default: every size present)')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    parts = []
    joint = load_fteval(PATHS['joint'])
    if joint is None:
        sys.exit(f'{PATHS["joint"]} absent - run fteval_finetune_example first')
    parts.append(joint)
    frozen = load_fteval(PATHS['frozen'], ' (frozen)')
    if frozen is None:
        print(f'note: {PATHS["frozen"]} absent, no frozen-readout series')
    else:
        parts.append(frozen)

    df = (
        pl.concat(parts)
        .with_columns(
            pl.col('arch').str.extract(r'^d(\d+)').cast(pl.Int64).alias('d_model')
        )
        .sort('d_model')
    )
    sizes = [args.train_size] if args.train_size else sorted(df['size'].unique())

    floor = None
    if FLOOR_STATS.exists():
        floor = json.loads(FLOOR_STATS.read_text())['floor']
    else:
        print(f'note: {FLOOR_STATS} absent, no floor rule')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for train_size in sizes:
        sub = df.filter(pl.col('size') == train_size)
        if sub.is_empty():
            sys.exit(f'no fteval rows at train_size={train_size}')
        agg = (
            sub.group_by(['series', 'arch', 'd_model'])
            .agg(
                pl.col('auroc').mean().alias('auroc'),
                pl.col('auroc').std().alias('auroc_sd'),
                pl.col('auroc').min().alias('auroc_min'),
                pl.col('auroc').max().alias('auroc_max'),
                pl.len().alias('n_reps'),
            )
            .sort(['series', 'd_model'])
        )
        for series, rows in sorted(agg.group_by('series'), key=lambda kv: kv[0]):
            reps = ', '.join(f'{a}x{n}' for a, n in rows.select('arch', 'n_reps').iter_rows())
            print(f'n={train_size}: {series[0]}: {len(rows)} archs ({reps})')

        domain = [s for s in SERIES_COLORS if s in agg['series'].unique()]
        color = (
            alt.Color('series:N', sort=domain)
               .scale(domain=domain, range=[SERIES_COLORS[s] for s in domain])
               .title('series')
        )
        x = (
            alt.X('d_model:Q')
               .scale(type='log')
               .axis(values=sorted(agg['d_model'].unique()), labelAngle=-35)
               .title('model size (d_model)')
        )
        lines = (
            alt.Chart(agg)
            .mark_line(point=True)
            .encode(
                x,
                alt.Y('auroc:Q').scale(zero=False)
                   .title('AUROC (held-out val3, fteval)'),
                color,
                tooltip=['arch', 'series', alt.Tooltip('auroc:Q', format='.4f'),
                         'n_reps:Q'],
            )
        )
        replicated = agg.filter(pl.col('n_reps') > 1)
        rep_points = sub.join(
            replicated.select('series', 'arch'), on=['series', 'arch'], how='inner'
        )
        y_title = 'AUROC (held-out val3, fteval)'
        whiskers = (
            alt.Chart(replicated)
            .mark_rule(strokeWidth=1.6)
            .encode(x, alt.Y('auroc_min:Q').title(y_title),
                    alt.Y2('auroc_max:Q'), color)
        )
        points = (
            alt.Chart(rep_points)
            .mark_point(size=14, opacity=0.45, filled=True)
            .encode(x, alt.Y('auroc:Q').title(y_title), color,
                    tooltip=['arch', 'series', 'rep:Q',
                             alt.Tooltip('auroc:Q', format='.4f')])
        )
        layers = [whiskers, points, lines] if replicated.height else [lines]
        if floor is not None:
            fdf = pl.DataFrame({'y': [floor['auroc']], 'label': ['IPD floor']})
            layers = [
                alt.Chart(fdf).mark_rule(strokeDash=[4, 4], color='#9c9c9c')
                   .encode(y='y:Q'),
                alt.Chart(fdf).mark_text(align='left', baseline='bottom', dy=-3,
                                         fontSize=9, color='#9c9c9c')
                   .encode(x=alt.value(6), y='y:Q', text='label:N'),
                *layers,
            ]
        chart = alt.layer(*layers).properties(
            width=340, height=280,
            title=f'CpG methylation AUROC vs model size, n_train = {train_size:,}',
        )

        for ext in ('svg', 'png'):
            out = args.out_dir / f'5mc_auroc_vs_model_size_n{train_size}.{ext}'
            chart.save(out)
            print(f'saved {out}')
        stats = {'train_size': train_size,
                 'metric': 'test_auroc (fteval: val2-selected ckpt, balanced val3, limit 1M)',
                 'replicates': ('mean over reps; whiskers = min-max; a cell with '
                                'n_reps 1 is a single run (rep 0)'),
                 'sources': {k: str(v.relative_to(ROOT)) for k, v in PATHS.items()},
                 'ipd_floor': floor,
                 'rows': agg.to_dicts(),
                 'rep_rows': sub.sort(['series', 'd_model', 'rep']).to_dicts()}
        stats_out = args.out_dir / f'stats_n{train_size}.json'
        stats_out.write_text(json.dumps(stats, indent=2))
        print(f'saved {stats_out}')


if __name__ == '__main__':
    main()
