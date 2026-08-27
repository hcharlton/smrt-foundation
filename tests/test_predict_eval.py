"""Tests for the analysis step (Phase D): predict.py + load_classifier + ft_eval.

Covers:
  - predict.identity_columns round trip: with balance=True and shuffle=False,
    the vectorised (label, shard, row, shard_file) mapping points at exactly
    the tensor LabeledMemmapDataset.__getitem__ returns for that index.
  - ft_eval._collect_results dispatches on layout depth: 5-level legacy
    (recipe/init/arch/n<size>) and 4-level finetune.py (recipe='flat') in one
    walk, other depths ignored, recipe filtering only on the legacy layout.
  - load_classifier_ckpt on both checkpoint generations: the Phase C CPU smoke
    checkpoint ('arch' key, scratch/ft_smoke) and a legacy supervised_53
    checkpoint ('arch_cfg' key). Both skip if the artifact is absent.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from smrt_foundation.dataset import LabeledMemmapDataset
from smrt_foundation.normalization import KineticsNorm
from scripts.predict import identity_columns
from scripts.ft_eval import _collect_results
from scripts.utils.load_classifier import load_classifier_ckpt

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CKPT = ROOT / 'scratch/ft_smoke/smoke_out/best_ckpt.pt'
LEGACY_CKPT = (ROOT / 'scripts/experiments/supervised_53_finetune_revamp'
               / 'lpft_lldr/random/d128_L4/n10000/best_ckpt.pt')

CONTEXT = 32
N_FEATS = 4
SHARD_SZ = 8


def _write_shards(dirpath, n_shards, class_id):
    """Shards whose every row is a unique constant class*1000 + shard*100 + row."""
    os.makedirs(dirpath)
    for s in range(n_shards):
        arr = np.zeros((SHARD_SZ, CONTEXT, N_FEATS), dtype=np.float16)
        for r in range(SHARD_SZ):
            arr[r] = class_id * 1000 + s * 100 + r
        np.save(os.path.join(dirpath, f'shard_{s:05d}.npy'), arr)


@pytest.fixture
def shard_dirs(tmp_path):
    pos = tmp_path / 'pos'
    neg = tmp_path / 'neg'
    _write_shards(pos, n_shards=2, class_id=1)
    _write_shards(neg, n_shards=3, class_id=2)  # extra shard exercises balance
    return str(pos), str(neg)


class TestIdentityRoundTrip:
    """predict.identity_columns vs LabeledMemmapDataset.__getitem__."""

    @pytest.mark.parametrize('limit', [0, 20, 7])
    def test_round_trip(self, shard_dirs, limit):
        pos, neg = shard_dirs
        ds = LabeledMemmapDataset(pos, neg, limit=limit, balance=True)
        label, shard, row, shard_file = identity_columns(ds)
        assert len(label) == len(ds)
        for idx in range(len(ds)):
            x, y = ds[idx]
            src_dir = pos if label[idx] == 1 else neg
            direct = np.load(os.path.join(src_dir, shard_file[idx]),
                             mmap_mode='r')[row[idx]]
            assert torch.equal(x, torch.from_numpy(np.array(direct)).float()), idx
            assert y.item() == float(label[idx]), idx

    def test_balance_truncates_neg(self, shard_dirs):
        pos, neg = shard_dirs
        ds = LabeledMemmapDataset(pos, neg, limit=0, balance=True)
        _, shard, _, _ = identity_columns(ds)
        # 3 neg shards truncated to the 2 pos shards; shard index never reaches 2
        assert len(ds) == 2 * 2 * SHARD_SZ
        assert shard.max() == 1

    def test_no_balance_dumps_every_row(self, shard_dirs):
        """predict --no-balance: no truncation, natural prevalence, ids valid.

        The m6A natural-prevalence evaluation path (docs/fiberseq_m6a_dataset.md):
        every row of both dirs survives, class counts equal the leaf totals, and
        the (label, shard, row) mapping still addresses the right tensor."""
        pos, neg = shard_dirs
        ds = LabeledMemmapDataset(pos, neg, limit=0, balance=False)
        label, shard, row, shard_file = identity_columns(ds)
        assert len(ds) == (2 + 3) * SHARD_SZ
        assert int((label == 1).sum()) == 2 * SHARD_SZ
        assert int((label == 0).sum()) == 3 * SHARD_SZ
        assert shard.max() == 2  # the third neg shard survives
        for idx in range(len(ds)):
            x, y = ds[idx]
            src_dir = pos if label[idx] == 1 else neg
            direct = np.load(os.path.join(src_dir, shard_file[idx]),
                             mmap_mode='r')[row[idx]]
            assert torch.equal(x, torch.from_numpy(np.array(direct)).float()), idx
            assert y.item() == float(label[idx]), idx


class TestCollectResults:
    """ft_eval._collect_results: both layouts in one walk."""

    @pytest.fixture
    def ft_exp_dir(self, tmp_path):
        rows = 'step,val_accuracy\n10,0.7\n20,0.8\n'
        legacy = tmp_path / 'recipeA/ssl_58_best/d128_L4/n100'
        flat = tmp_path / 'random/d32_L2/n200'
        filtered = tmp_path / 'recipeB/ssl_58_best/d128_L4/n100'
        too_deep = tmp_path / 'a/b/c/d/e'
        for d in (legacy, flat, filtered, too_deep):
            d.mkdir(parents=True)
            (d / 'results.csv').write_text(rows)
        return tmp_path

    def test_both_layouts_collected(self, ft_exp_dir):
        df = _collect_results(ft_exp_dir, recipes=['recipeA'])
        combos = set(df.select(['recipe', 'init_name', 'arch', 'size']).unique().iter_rows())
        assert combos == {
            ('recipeA', 'ssl_58_best', 'd128_L4', 100),
            ('flat', 'random', 'd32_L2', 200),
        }
        assert df.height == 4  # two eval rows per collected results.csv
        assert all(p.endswith('best_ckpt.pt') for p in df['ckpt_path'])

    def test_recipe_filter_only_hits_legacy_layout(self, ft_exp_dir):
        df = _collect_results(ft_exp_dir, recipes=[])
        # No legacy recipe admitted; the flat layout is always collected.
        assert set(df['recipe']) == {'flat'}


class TestLoadClassifierCkpt:
    @pytest.mark.skipif(not SMOKE_CKPT.exists(),
                        reason='Phase C smoke fixture not in scratch/ft_smoke')
    def test_finetune_arch_key(self):
        model, norm, meta = load_classifier_ckpt(SMOKE_CKPT)
        assert 'arch' in meta and 'arch_cfg' not in meta
        assert meta['arch_name'] == 'd32_L2'
        assert meta['train_size'] == 2000
        assert isinstance(norm, KineticsNorm)
        x = torch.zeros(2, CONTEXT, N_FEATS)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1)

    @pytest.mark.skipif(not LEGACY_CKPT.exists(),
                        reason='legacy supervised_53 d128 checkpoint not on disk')
    def test_legacy_arch_cfg_key(self):
        model, norm, meta = load_classifier_ckpt(LEGACY_CKPT)
        assert 'arch_cfg' in meta and 'arch' not in meta
        assert isinstance(norm, KineticsNorm)
        x = torch.zeros(2, CONTEXT, N_FEATS)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1)
