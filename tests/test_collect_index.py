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
        assert purpose('ft_metrics.parquet').startswith('held-out val3 metrics')
        assert 'of finetune_example:' in purpose('finetune_example_runs.parquet')
        assert 'of m6a_stable_joint (' in purpose('m6a_stable_joint_curves.parquet')
        assert purpose('ssl_probe_curves.parquet').startswith('one row per pretraining milestone')
        assert purpose('something_else.parquet').startswith('unregistered')

    def test_describe_and_index(self, tmp_path):
        a = tmp_path / 'finetune_x_runs.parquet'
        pl.DataFrame({'init_name': ['random', 'ssl'], 'arch': ['d128_L4'] * 2, 'amp': [0.1, 0.2]}).write_parquet(a)
        b = tmp_path / 'ft_metrics.parquet'
        pl.DataFrame({'experiment': ['e'] * 3, 'test_auroc': [0.5, 0.6, 0.7]}).write_parquet(b)
        d = describe('collect_finetune_x', str(a))
        assert d['rows'] == 2 and d['columns'] == ['init_name', 'arch', 'amp'] and d['target'] == 'collect_finetune_x'
        md = build_index([('collect_finetune_x', str(a)), ('ft_collect', str(b))])
        assert '| finetune_x_runs.parquet | collect_finetune_x | 2 |' in md
        assert '| ft_metrics.parquet | ft_collect | 3 |' in md
        assert '- ft_metrics.parquet: experiment, test_auroc' in md
        assert 'one row per run of finetune_x' in md

    def test_missing_parquet_exits(self, tmp_path, monkeypatch):
        from scripts import collect_index
        monkeypatch.setattr(sys, 'argv', ['collect_index', '--parquet', f'x={tmp_path}/nope.parquet', '--out', f'{tmp_path}/INDEX.md'])
        with pytest.raises(SystemExit):
            collect_index.main()
