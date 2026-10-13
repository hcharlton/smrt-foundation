"""Low-n finetune trajectories: val2 AUROC per eval step, every combo.

One hypothesis: the low-n runs are dominated by early-stopping and unstable
dynamics rather than the planned schedule - the ssl_58_best d128 curves
should look qualitatively different (no early leap, oscillation) from the
larger archs. Pure results.csv read, no computation. The filled point marks
the step the best checkpoint was selected at (max val_accuracy, the
selection metric). Text kept minimal by request.

Outputs (5mc_lown_trajectories.svg / .png) land beside this script.

  python analysis/5mc_lown_trajectories/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
EXP = ROOT / 'scripts/experiments/finetune_example'
SIZES = (1000, 5000)


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split('_')[0].lstrip('d')))


frames = []
for p in sorted(EXP.rglob('results.csv')):
    init, arch, n = p.parts[-4], p.parts[-3], int(p.parts[-2][1:])
    if n not in SIZES:
        continue
    df = pl.read_csv(p).select('step', 'val_auroc', 'val_accuracy').with_columns(
        pl.lit(init).alias('init'), pl.lit(arch).alias('arch'), pl.lit(n).alias('n'))
    best = df.sort('val_accuracy', descending=True).head(1)['step'][0]
    frames.append(df.with_columns((pl.col('step') == best).alias('selected')))
df = pl.concat(frames)

base = alt.Chart(df).encode(
    alt.X('step:Q').title('step'),
    alt.Y('val_auroc:Q').scale(zero=False).title('val2 AUROC'),
    alt.Color('init:N').title('init'),
)
lines = base.mark_line(point={'size': 18})
sel = base.transform_filter(alt.datum.selected).mark_point(
    filled=True, size=140, shape='diamond')
chart = (
    alt.layer(lines, sel)
    .properties(width=180, height=150)
    .facet(row=alt.Row('n:N').title('train size'),
           column=alt.Column('arch:N', sort=arch_order(df['arch'].unique()),
                             title='architecture'))
    .properties(title='5mC low-n finetune trajectories (diamond = selected checkpoint)')
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_lown_trajectories.{ext}')
    print(f'saved 5mc_lown_trajectories.{ext}')
