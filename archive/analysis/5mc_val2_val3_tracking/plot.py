"""Does val3 track each run's own best val2? One point per replicate run.

Support for the early-stop-lottery diagnosis (log 2026-09-01): if the
within-cell val3 spread came from checkpoint selection or val2 -> val3
generalization noise, points would scatter off the diagonal; instead they
hug it, so a low replicate was already a worse RUN on val2 and survival
time, not selection, drives the spread.

x = the run's best val2 AUROC across its eval points (results.csv - the
selection-split oracle, used here for dynamics, never as an endpoint);
y = held-out val3 AUROC of the val2-accuracy-selected checkpoint (fteval).
Replicated finetune_example cells only: n {1k, 5k, 10k} x 4 archs x
2 inits x {5, 5, 3} reps = 104 runs.

  python analysis/5mc_val2_val3_tracking/plot.py
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
EXP = ROOT / 'scripts/experiments/finetune_example'
SIZES = {1000: 5, 5000: 5, 10000: 3}
SERIES_COLORS = {'random': '#4c78a8', 'ssl_58_best': '#f58518'}

ev = pl.read_csv(EXP / 'inter_ssl_eval.csv')
rows = []
for init in SERIES_COLORS:
    for arch in ('d128_L4', 'd256_L8', 'd512_L8', 'd768_L8'):
        for size, n_reps in SIZES.items():
            for rep in range(n_reps):
                leaf = f'n{size}' if rep == 0 else f'n{size}_r{rep}'
                rc = pl.read_csv(EXP / init / arch / leaf / 'results.csv')
                sel = ev.filter((pl.col('init_name') == init) & (pl.col('arch') == arch)
                                & (pl.col('size') == size) & (pl.col('rep') == rep))
                rows.append({'init': init, 'arch': arch, 'size': size, 'rep': rep,
                             'best_val2': rc['val_auroc'].max(),
                             'val3': sel['test_auroc'][0]})
df = pl.DataFrame(rows)

cell_r = [
    {'init': init, 'arch': arch, 'size': size,
     'r': float(np.corrcoef(g['best_val2'].to_numpy(), g['val3'].to_numpy())[0, 1])}
    for (init, arch, size), g in sorted(df.group_by(['init', 'arch', 'size']))
]
cent = df.with_columns([
    (pl.col('best_val2') - pl.col('best_val2').mean().over(['init', 'arch', 'size'])).alias('x'),
    (pl.col('val3') - pl.col('val3').mean().over(['init', 'arch', 'size'])).alias('y'),
])
pooled_r = float(np.corrcoef(cent['x'].to_numpy(), cent['y'].to_numpy())[0, 1])
print(f'pooled within-cell r = {pooled_r:+.3f}; '
      f'per-cell r range [{min(c["r"] for c in cell_r):+.2f}, {max(c["r"] for c in cell_r):+.2f}]')

lo, hi = df['best_val2'].min() - 0.01, df['best_val2'].max() + 0.01
diag = alt.Chart(pl.DataFrame({'v': [lo, hi]})).mark_line(
    strokeDash=[4, 4], color='#9c9c9c').encode(
    alt.X('v:Q').scale(domain=[lo, hi]).title('best val2 AUROC (any eval point)'),
    alt.Y('v:Q').scale(domain=[lo, hi]).title('val3 AUROC (val2-selected ckpt, fteval)'))
points = (
    alt.Chart(df)
    .mark_point(filled=True, size=42, opacity=0.75)
    .encode(
        alt.X('best_val2:Q').scale(domain=[lo, hi]).title('best val2 AUROC (any eval point)'),
        alt.Y('val3:Q').scale(domain=[lo, hi]).title('val3 AUROC (val2-selected ckpt, fteval)'),
        alt.Color('init:N').scale(domain=list(SERIES_COLORS),
                                  range=list(SERIES_COLORS.values())).title('init'),
        alt.Shape('size:O').title('n_train'),
        tooltip=['init', 'arch', 'size:O', 'rep:Q',
                 alt.Tooltip('best_val2:Q', format='.3f'),
                 alt.Tooltip('val3:Q', format='.3f')],
    )
)
chart = alt.layer(diag, points).properties(
    width=320, height=320,
    title=alt.TitleParams(
        '5mC replicates: held-out val3 vs the run\'s best val2',
        subtitle=f'104 runs, pooled within-cell r = {pooled_r:+.2f}; '
                 'a low replicate was already a worse run, not a selection accident'),
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_val2_val3_tracking.{ext}')
    print(f'saved 5mc_val2_val3_tracking.{ext}')
(OUT_DIR / 'stats.json').write_text(json.dumps(
    {'source': str(EXP.relative_to(ROOT)) + ' (results.csv per rep + inter_ssl_eval.csv)',
     'pooled_within_cell_r': pooled_r, 'per_cell_r': cell_r}, indent=2))
print('saved stats.json')
