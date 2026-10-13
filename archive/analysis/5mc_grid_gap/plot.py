"""SSL-minus-random val3 AUROC gap vs train size, per architecture.

The 5mC counterpart of analysis/m6a_pilot_gap. Each benchmark's gap figure
reads its own pre-registered val3 endpoint artifact: m6A globs the full
natural-prevalence preds_val3 dumps; here the endpoints are the fteval
rows (inter_ssl_eval.csv - val2-selected checkpoint evaluated on held-out
val3, balanced, limit 1M; headline-figure discipline, methodology
2026-08-31). Fixed path, no glob. Dashed rule at zero: d128 sits below it
at n {1k, 5k} (negative transfer, negative_results 2026-08-31).

Replicates (2026-09-01): the gap is PAIRED per replicate - both inits at
rep r train on the same disjoint chunk, so the pivot runs per (arch, size,
rep) and a gap is emitted only when BOTH inits have that rep (the
m6a_pilot_gap both-inits guard, one level finer). Cells with several reps
draw the mean gap with min-max whiskers and faint per-rep points; stats
carry sd and sign consistency (n_pos of n_reps). A pre-replicate CSV has
no rep column and reads as rep 0 throughout.

Recipes (2026-09-07): one panel per recipe, same y. Left, the landed joint
recipe (finetune_example, early-stopped); right, the full-budget frozen
readout (finetune_frozen_full: encoder frozen, head trained to the planned
budget, no early stop, both inits, same chunks and seeds per rep), where the
paired gap is a pure feature-quality comparison: ssl features minus random
features under the identical head.

Outputs (5mc_grid_gap.svg / .png, stats.json) land beside this script.

  python analysis/5mc_grid_gap/plot.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RECIPES = {  # panel title -> fteval CSV, drawn left to right
    'joint (early-stopped grid)': ROOT / 'scripts/experiments/finetune_example/inter_ssl_eval.csv',
    'frozen readout (full budget)': ROOT / 'scripts/experiments/finetune_frozen_full/inter_ssl_eval.csv',
}


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split('_')[0].lstrip('d')))


def paired_gaps(path, recipe):
    """(per_rep, agg) for one fteval CSV; None when the file is absent."""
    if not path.exists():
        return None
    raw = pl.read_csv(path)
    if 'rep' not in raw.columns:  # pre-replicate CSV: every row is the single run
        raw = raw.with_columns(pl.lit(0).alias('rep'))
    per_rep = (
        raw.pivot(values='test_auroc', index=['arch', 'size', 'rep'], on='init_name')
        .filter(pl.col('ssl_58_best').is_not_null() & pl.col('random').is_not_null())
        .with_columns((pl.col('ssl_58_best') - pl.col('random')).alias('gap'),
                      pl.lit(recipe).alias('recipe'))
        .sort(['arch', 'size', 'rep'])
    )
    agg = (
        per_rep.group_by(['recipe', 'arch', 'size'])
        .agg(
            pl.col('gap').mean().alias('gap'),
            pl.col('gap').std().alias('gap_sd'),
            pl.col('gap').min().alias('gap_min'),
            pl.col('gap').max().alias('gap_max'),
            (pl.col('gap') > 0).sum().alias('n_pos'),
            pl.len().alias('n_reps'),
        )
        .sort(['arch', 'size'])
    )
    return per_rep, agg


loaded = {}
for recipe, path in RECIPES.items():
    got = paired_gaps(path, recipe)
    if got is None:
        print(f'note: {path} absent, no {recipe!r} panel')
        continue
    loaded[recipe] = got
if not loaded:
    sys.exit('no fteval CSV found for any recipe')
per_rep_all = pl.concat([pr for pr, _ in loaded.values()])
agg_all = pl.concat([ag for _, ag in loaded.values()])
sizes = sorted(agg_all['size'].unique())
order = arch_order(agg_all['arch'].unique())
for recipe, (_, agg) in loaded.items():
    print(f'== {recipe}')
    print(agg.select('arch', 'size', pl.col('gap').round(4), 'n_pos', 'n_reps'))

y_title = 'AUROC gap (ssl_58_best - random), val3'
y_lim = [float(min(agg_all['gap_min'].min(), 0.0)) - 0.01, float(agg_all['gap_max'].max()) + 0.01]
x = (
    alt.X('size:Q').scale(type='log')
       .axis(values=sizes, format='~s', labelAngle=-35)
       .title('labelled training examples')
)
color = alt.Color('arch:N', sort=order).title('architecture')
zero = alt.Chart(pl.DataFrame({'y': [0.0]})).mark_rule(
    strokeDash=[5, 4], color='#9c9c9c').encode(y='y:Q')


def panel(recipe, per_rep, agg):
    y = alt.Y('gap:Q').scale(domain=y_lim).title(y_title)
    lines = (
        alt.Chart(agg)
        .mark_line(point=True)
        .encode(x, y, color,
                tooltip=['arch', 'size', alt.Tooltip('gap:Q', format='.4f'),
                         'n_pos:Q', 'n_reps:Q'])
    )
    replicated = agg.filter(pl.col('n_reps') > 1)
    whiskers = (
        alt.Chart(replicated)
        .mark_rule(strokeWidth=1.6)
        .encode(x, alt.Y('gap_min:Q').scale(domain=y_lim).title(y_title),
                alt.Y2('gap_max:Q'), color)
    )
    points = (
        alt.Chart(per_rep.join(replicated.select('arch', 'size'),
                               on=['arch', 'size'], how='inner'))
        .mark_point(size=14, opacity=0.45, filled=True)
        .encode(x, y, color,
                tooltip=['arch', 'size', 'rep:Q', alt.Tooltip('gap:Q', format='.4f')])
    )
    layers = [zero, whiskers, points, lines] if replicated.height else [zero, lines]
    return alt.layer(*layers).properties(width=300, height=280, title=recipe)


chart = (
    alt.hconcat(*[panel(r, pr, ag) for r, (pr, ag) in loaded.items()])
    .properties(title='CpG methylation: SSL lift vs labelled data size, by recipe')
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_grid_gap.{ext}')
    print(f'saved 5mc_grid_gap.{ext}')
stats = {'sources': {r: str(p.relative_to(ROOT)) for r, p in RECIPES.items() if r in loaded},
         'metric': 'test_auroc gap (fteval: val2-selected ckpt, balanced val3, limit 1M)',
         'replicates': ('gap paired per rep (both inits share the chunk); mean over '
                        'reps, whiskers = min-max, n_pos = reps with positive gap; '
                        'n_reps 1 = single run'),
         'rows': agg_all.to_dicts(),
         'rep_rows': per_rep_all.to_dicts()}
(OUT_DIR / 'stats.json').write_text(json.dumps(stats, indent=2))
print('saved stats.json')
