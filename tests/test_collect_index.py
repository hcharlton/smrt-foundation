"""scripts/collect_index.py: the analysis-interface index over synthetic parquets;
purpose lookup by name pattern, the unregistered fallback, the CLI guard."""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.collect_index import build_index, describe, purpose  # noqa: E402


class TestCollectIndex:
    def test_purpose_patterns(self):
        assert purpose('ft_results.parquet').startswith('the endpoint of every fine-tuning run')
        assert purpose('ft_runs.parquet').startswith('one row per fine-tuning run')
        assert purpose('ssl_loss_curves.parquet').startswith('the pretraining loss')
        assert purpose('ssl_probe_curves.parquet').startswith('one row per pretraining milestone')
        assert purpose('something_else.parquet').startswith('unregistered')

    def test_describe_and_index(self, tmp_path):
        a = tmp_path / 'ft_runs.parquet'
        pl.DataFrame({'init': ['random', 'ssl'], 'arch': ['d128_L4'] * 2, 'selected_step': [10, 20]}).write_parquet(a)
        b = tmp_path / 'ft_results.parquet'
        pl.DataFrame({'experiment': ['e'] * 3, 'auroc': [0.5, 0.6, 0.7]}).write_parquet(b)
        d = describe('ft_collect', str(a))
        assert d['rows'] == 2 and d['columns'] == ['init', 'arch', 'selected_step'] and d['target'] == 'ft_collect'
        md = build_index([('ft_collect', str(a)), ('ft_collect', str(b))])
        assert '| ft_runs.parquet | ft_collect | 2 |' in md
        assert '| ft_results.parquet | ft_collect | 3 |' in md
        assert '- ft_results.parquet: experiment, auroc' in md
        assert 'one row per fine-tuning run' in md

    def test_missing_parquet_exits(self, tmp_path, monkeypatch):
        from scripts import collect_index
        monkeypatch.setattr(sys, 'argv', ['collect_index', '--parquet', f'x={tmp_path}/nope.parquet', '--out', f'{tmp_path}/INDEX.md'])
        with pytest.raises(SystemExit):
            collect_index.main()
