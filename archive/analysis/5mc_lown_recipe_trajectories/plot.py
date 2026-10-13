"""Low-n finetune trajectories across the recipe arms.

Companion to analysis/5mc_lown_trajectories, extended over the recipe arms:
baseline (head 3e-3 / enc 3e-4, finetune_example), uniform 3e-4
(finetune_lown_sane_lr), the early-stopped frozen anchor
(finetune_lown_frozen) and, since 2026-09-07, the full-budget frozen
readout (finetune_frozen_full: same recipe, no early stop, both inits).
One hypothesis: where does each recipe's instability and ceiling sit per
(arch, n) - specifically whether uniform 3e-4 smooths the ssl-d128 curves
on GPU the way it did in the CPU diagnostic, and what the early stop cut
off the frozen runs. Discovery-driven: renders whatever combo results.csv
exist, rep 0 only (the `n<size>_r<rep>` replicate dirs are skipped so each
panel stays one curve per recipe and init). Diamond = selected checkpoint
(max val_accuracy). Text kept minimal.

Outputs (5mc_lown_recipe_trajectories.svg / .png) land beside this script.

  python analysis/5mc_lown_recipe_trajectories/plot.py
"""

import re
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RECIPES = {  # dir -> label, drawn in this order
    'finetune_example': 'baseline h3e-3',
    'finetune_lown_sane_lr': 'uniform 3e-4',
    'finetune_lown_frozen': 'frozen',
    'finetune_frozen_full': 'frozen, full budget',
}
COLORS = {'baseline h3e-3': '#e45756', 'uniform 3e-4': '#4c78a8',
          'frozen': '#54a24b', 'frozen, full budget': '#b279a2'}
SIZES = (1000, 5000)
LEAF_RE = re.compile(r'^n(\d+)(?:_r(\d+))?$')


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split('_')[0].lstrip('d')))


frames = []
for exp, label in RECIPES.items():
    for p in sorted((ROOT / 'scripts/experiments' / exp).rglob('results.csv')):
        m = LEAF_RE.match(p.parts[-2])
        if m is None or m.group(2):  # not a combo leaf, or a replicate dir
            continue
        init, arch, n = p.parts[-4], p.parts[-3], int(m.group(1))
        if n not in SIZES:
            continue
        df = pl.read_csv(p).select('step', 'val_auroc', 'val_accuracy').with_columns(
            pl.lit(label).alias('recipe'), pl.lit(init).alias('init'),
            pl.lit(arch).alias('arch'), pl.lit(n).alias('n'))
        best = df.sort('val_accuracy', descending=True).head(1)['step'][0]
        frames.append(df.with_columns((pl.col('step') == best).alias('selected')))
df = pl.concat(frames)
print(f'{df.n_unique(subset=["recipe", "init", "arch", "n"])} runs discovered')

base = alt.Chart(df).encode(
    alt.X('step:Q').title('step'),
    alt.Y('val_auroc:Q').scale(zero=False).title('val2 AUROC'),
    alt.Color('recipe:N', sort=list(COLORS))
       .scale(domain=list(COLORS), range=list(COLORS.values())).title('recipe'),
    alt.Detail('init:N'),
)
# init is double-encoded: strokeDash on the lines (legend suppressed -
# vl-convert renders strokeDash legend symbols as blank/identical circles)
# and point SHAPE (circle = ssl, square = random), whose legend is reliable.
lines = base.mark_line().encode(
    alt.StrokeDash('init:N', sort=['ssl_58_best', 'random']).legend(None))
pts = base.mark_point(filled=True, size=22).encode(
    alt.Shape('init:N', sort=['ssl_58_best', 'random'])
       .scale(domain=['ssl_58_best', 'random'], range=['circle', 'square'])
       .title('init'))
sel = base.transform_filter(alt.datum.selected).mark_point(
    filled=True, size=130, shape='diamond')
chart = (
    alt.layer(lines, pts, sel)
    .properties(width=190, height=160)
    .facet(row=alt.Row('n:N').title('train size'),
           column=alt.Column('arch:N', sort=arch_order(df['arch'].unique()),
                             title='architecture'))
    # Independent x per facet: early-terminated panels (step ~14) would
    # otherwise be crushed against panels that ran to step ~90. y stays
    # shared for cross-panel comparability.
    .resolve_scale(x='independent')
    .properties(title='5mC low-n trajectories by recipe (diamond = selected checkpoint)')
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_lown_recipe_trajectories.{ext}')
    print(f'saved 5mc_lown_recipe_trajectories.{ext}')
