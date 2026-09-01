"""SSL-minus-random val3 AUROC gap vs train size, per architecture.

The 5mC counterpart of report/m6a_pilot_gap. Each benchmark's gap figure
reads its own pre-registered val3 endpoint artifact: m6A globs the full
natural-prevalence preds_val3 dumps; here the endpoints are the fteval
rows (inter_ssl_eval.csv - val2-selected checkpoint evaluated on held-out
val3, balanced, limit 1M; headline-figure discipline, methodology
2026-08-31). Fixed path, no glob. A (arch, size) point is emitted only
when BOTH inits have a row (the m6a_pilot_gap guard). Dashed rule at zero:
d128 sits below it at n {1k, 5k} (negative transfer, negative_results
2026-08-31).

Outputs (5mc_grid_gap.svg / .png, stats.json) land beside this script.

  python report/5mc_grid_gap/plot.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
FTEVAL = ROOT / 'scripts/experiments/finetune_example/inter_ssl_eval.csv'


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split('_')[0].lstrip('d')))


if not FTEVAL.exists():
    sys.exit(f'{FTEVAL} absent - run fteval_finetune_example first')
df = (
    pl.read_csv(FTEVAL)
    .pivot(values='test_auroc', index=['arch', 'size'], on='init_name')
    .filter(pl.col('ssl_58_best').is_not_null() & pl.col('random').is_not_null())
    .with_columns((pl.col('ssl_58_best') - pl.col('random')).alias('gap'))
    .sort(['arch', 'size'])
)
sizes = sorted(df['size'].unique())
order = arch_order(df['arch'].unique())
print(df.select('arch', 'size', pl.col('gap').round(4)))

zero = alt.Chart(pl.DataFrame({'y': [0.0]})).mark_rule(
    strokeDash=[5, 4], color='#9c9c9c').encode(y='y:Q')
lines = (
    alt.Chart(df)
    .mark_line(point=True)
    .encode(
        alt.X('size:Q').scale(type='log')
           .axis(values=sizes, format='~s', labelAngle=-35)
           .title('labelled training examples'),
        alt.Y('gap:Q').title('AUROC gap (ssl_58_best - random), val3'),
        alt.Color('arch:N', sort=order).title('architecture'),
        tooltip=['arch', 'size', alt.Tooltip('gap:Q', format='.4f')],
    )
)
chart = (
    alt.layer(zero, lines)
    .properties(width=360, height=280,
                title='CpG methylation: SSL lift vs labelled data size')
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_grid_gap.{ext}')
    print(f'saved 5mc_grid_gap.{ext}')
stats = {'source': str(FTEVAL.relative_to(ROOT)),
         'metric': 'test_auroc gap (fteval: val2-selected ckpt, balanced val3, limit 1M)',
         'rows': df.to_dicts()}
(OUT_DIR / 'stats.json').write_text(json.dumps(stats, indent=2))
print('saved stats.json')
