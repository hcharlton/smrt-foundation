"""scripts/pred_collect.py: per-dump endpoint metrics with provenance, both
run-tree layouts, the natural-prevalence flag, the merge of experiments, and the
ranking by logit (a float32 prob column ties at 1.0 from logit 16.64)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pred_collect import collect, dump_metrics, walk_dumps  # noqa: E402


def _dump(root, parts, prevalence, n=2000, seed=0, step=123, scale=1.0):
    """A dump as scripts/predict.py writes it: float32 logit and its float32 sigmoid. `scale` multiplies the
    logits, so a large value gives the confident model whose prob column saturates."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(np.int8)
    logit = (scale * (3.0 * y - 1.5 + rng.normal(0, 2, n))).astype(np.float32)
    with np.errstate(over='ignore'):  # exp overflows to inf for a very negative logit and prob becomes 0, as in predict.py
        prob = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({'split': ['val3'] * n, 'label': y, 'logit': logit, 'prob': prob, 'step': [step] * n}).write_parquet(d / 'preds_val3.parquet')
    return y, logit, prob


class TestPredCollect:
    def test_metrics_match_sklearn_and_flag_prevalence(self, tmp_path):
        y, logit, _ = _dump(tmp_path, ('random', 'd768_L8', 'n1000'), prevalence=0.13)
        m = dump_metrics(tmp_path / 'random/d768_L8/n1000/preds_val3.parquet')
        assert m['n_rows'] == 2000 and m['n_pos'] == int(y.sum()) and m['step'] == 123
        assert abs(m['auprc'] - average_precision_score(y, logit)) < 1e-12
        assert abs(m['auroc'] - roc_auc_score(y, logit)) < 1e-12
        assert m['natural'] is True and m['ranked_by'] == 'logit'
        _dump(tmp_path, ('random', 'd768_L8', 'n5000'), prevalence=0.5, seed=1)
        assert dump_metrics(tmp_path / 'random/d768_L8/n5000/preds_val3.parquet')['natural'] is False

    def test_ranks_by_logit_when_prob_saturates(self, tmp_path):
        """A confident model: most positives carry prob = 1.0 exactly. The collected value is the logit ranking,
        and the prob ranking of the same dump is lower (the defect of analysis/m6a_prob_saturation)."""
        y, logit, prob = _dump(tmp_path, ('random', 'd768_L8', 'n1000'), prevalence=0.13, scale=12.0)
        assert (prob[y == 1] == 1.0).mean() > 0.5 and len(np.unique(logit)) > len(np.unique(prob))
        m = dump_metrics(tmp_path / 'random/d768_L8/n1000/preds_val3.parquet')
        assert abs(m['auprc'] - average_precision_score(y, logit)) < 1e-12
        assert m['auprc'] - average_precision_score(y, prob) > 0.01

    def test_dump_without_logit_raises(self, tmp_path):
        d = tmp_path / 'random/d768_L8/n1000'
        d.mkdir(parents=True)
        pl.DataFrame({'label': [0, 1], 'prob': [0.1, 0.9]}).write_parquet(d / 'preds_val3.parquet')
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            dump_metrics(d / 'preds_val3.parquet')

    def test_layouts_reps_and_experiment_merge(self, tmp_path):
        a = tmp_path / 'm6a_grid'
        b = tmp_path / 'recipe_grid'
        _dump(a, ('random', 'd128_L4', 'n1000'), 0.13, seed=2)
        _dump(a, ('random', 'd128_L4', 'n1000_r3'), 0.13, seed=3)
        _dump(a, ('ssl_58_best', 'd128_L4', 'n1000'), 0.13, seed=4)
        _dump(b, ('h3em4_e3em5_w0.3_top2', 'random', 'd768_L8', 'n5000'), 0.5, seed=5)
        (a / 'random' / 'd128_L4' / 'notaleaf').mkdir(parents=True)
        pl.DataFrame({'label': [0], 'prob': [0.1]}).write_parquet(a / 'random/d128_L4/notaleaf/preds_val3.parquet')
        walked = list(walk_dumps(a))
        assert [(i, ar, s, r) for _, i, ar, s, r, _ in walked] == [
            ('random', 'd128_L4', 1000, 0), ('random', 'd128_L4', 1000, 3), ('ssl_58_best', 'd128_L4', 1000, 0)]
        df = collect([('m6a_grid', a), ('recipe_grid', b)], workers=2)
        assert df.height == 4
        assert df.filter(pl.col('experiment') == 'm6a_grid')['rep'].to_list() == [0, 3, 0]
        row = df.filter(pl.col('experiment') == 'recipe_grid').row(0, named=True)
        assert row['recipe'] == 'h3em4_e3em5_w0.3_top2' and row['arch'] == 'd768_L8' and row['natural'] is False
        assert df.filter(pl.col('experiment') == 'm6a_grid')['recipe'].null_count() == 3
        assert set(df.columns) >= {'experiment', 'recipe', 'init_name', 'arch', 'size', 'rep', 'split',
                                   'step', 'n_rows', 'n_pos', 'prevalence', 'natural', 'auprc', 'auroc', 'ranked_by', 'path'}

    def test_no_dumps_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            collect([('empty', tmp_path)], workers=1)
