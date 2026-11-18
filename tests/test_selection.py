"""The selection rules of smrt_foundation/selection.py: first maxima over steps, milestones and
recipes, and the logistic-regression probe."""
import os

import polars as pl
import pytest
import torch

from smrt_foundation import config, selection


def records(scores, budget=500, metric='auroc'):
    return [{'step': step, 'budget_rows': budget, f'sel_{metric}': score} for step, score in scores]


def test_select_step_is_the_first_maximum():
    rows = records([(2, 0.6), (5, 0.8), (9, 0.8), (20, 0.7)]) + records([(2, 0.9), (5, 0.1), (9, 0.2), (20, 0.3)], budget=100)
    assert selection.select_step(rows, 500, 'auroc') == 5                  # the tie at 0.8 goes to the lower step
    assert selection.select_step(rows, 100, 'auroc') == 2                  # a nested budget is read on its own rows
    assert selection.select_step(list(reversed(rows)), 500, 'auroc') == 5  # independent of the order of the records
    assert selection.last_step(rows) == 20


def test_select_step_ignores_a_diverged_evaluation():
    nan = float('nan')
    assert selection.select_step(records([(2, nan), (5, 0.6), (9, nan)]), 500, 'auroc') == 5
    assert selection.select_step(records([(2, nan), (5, nan)]), 500, 'auroc') == 2


def test_choose_milestone_and_oracle_step():
    assert selection.choose_milestone({30_000: 0.71, 10_000: 0.70, 20_000: 0.71}) == 20_000
    curve = pl.DataFrame({'step': [0, 10_000, 20_000, 30_000], 'probe_top1': [0.60, 0.72, 0.72, 0.71]})
    assert selection.oracle_step(curve) == 10_000
    assert selection.oracle_step(curve.sort('step', descending=True)) == 10_000


def test_oracle_step_on_the_collected_curve():
    if not os.path.exists(config.PROBE_CURVES):
        pytest.skip('the collected probe curve is not on this machine')
    curve = pl.read_parquet(config.PROBE_CURVES)
    steps = [selection.oracle_step(curve.filter(pl.col('arch') == arch)) for arch in config.ARCHS]
    assert steps == [2_260_000, 4_360_000, 5_020_000, 3_850_000]


def halves(seed, shift=3.0, shuffle=False):
    generator = torch.Generator().manual_seed(seed)
    y = torch.cat([torch.ones(200), torch.zeros(200)])
    features = torch.randn(400, 8, generator=generator) + shift * y[:, None]
    if shuffle:
        y = y[torch.randperm(400, generator=generator)]
    return features[::2], y[::2], features[1::2], y[1::2]


def test_probe_auroc():
    assert selection.probe_auroc(*halves(0)) == 1.0                        # separable features
    assert abs(selection.probe_auroc(*halves(0, shuffle=True)) - 0.5) < 0.12
    overlapping = halves(1, shift=0.5)
    first, second = selection.probe_auroc(*overlapping), selection.probe_auroc(*overlapping)
    assert first == second and 0.5 < first < 1.0                           # nothing in the probe is random


def test_choose_recipe():
    scores = {'a': [0.70, 0.72, 0.71], 'b': [0.75, 0.74, 0.76], 'c': [0.80, 0.60, 0.70]}
    assert selection.choose_recipe(scores) == 'b'
    assert selection.choose_recipe({'a': [0.7, 0.7, 0.7], 'b': [0.6, 0.7, 0.8]}) == 'a'    # a tie goes to grid order
    assert selection.choose_recipe({'a': [0.9, float('nan'), 0.9], 'b': [0.6, 0.6, 0.6]}) == 'b'
