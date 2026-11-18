"""The winner of the from-scratch recipe search per (width, rung): the recipe with the highest mean, over
the search replicates, of its selected AUROC on the selection half; a tie goes to grid order. One row
per (arch, rung, recipe) with the score of each replicate, their mean and the winner flag.

    python -m scripts.scratch_winners
"""
import polars as pl

from smrt_foundation import config, selection

search = config.EXPERIMENTS['cpg_scratch_search']
replicates = search.search.replicates
recipes = list(dict.fromkeys(run.recipe for run in config.runs(search)))        # grid order

df_runs = pl.read_parquet(f'{config.RUN_ROOT}/{search.name}/**/run.parquet')
assert df_runs.height == sum(1 for _ in config.runs(search)), 'search runs on disk and the registry differ'

df_scores = df_runs.group_by('arch', 'rung', 'recipe', maintain_order=True).agg(
    *[pl.col('sel_auroc_selected').filter(pl.col('rep') == rep).first().alias(f'sel_auroc_r{rep}') for rep in replicates],
    pl.col('sel_auroc_selected').mean().alias('mean'))

cells = []
for _, df_cell in df_scores.group_by('arch', 'rung', maintain_order=True):
    scores = {row['recipe']: [row[f'sel_auroc_r{rep}'] for rep in replicates] for row in df_cell.to_dicts()}
    winner = selection.choose_recipe({name: scores[name] for name in recipes})
    cells.append(df_cell.with_columns((pl.col('recipe') == winner).alias('winner')))
df_winners = pl.concat(cells)

df_winners.write_parquet(config.WINNERS)
print(df_winners.filter('winner'))
