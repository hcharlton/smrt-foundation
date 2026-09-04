"""Recipe grids (2026-09-04): the torch-free axis expansion shared by
workflow.py and scripts/finetune.py, the trainer's --override path, the
partial-freeze optimizer knob (train_top_blocks), and the provenance columns.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils.recipe_grid import (  # noqa: E402
    _GWF_NAME, expand_recipe_axes, format_axis_value, format_override, parse_override,
)
from smrt_foundation.model import DirectClassifierSmallRF  # noqa: E402
from tests.test_finetune_revamp import _run_finetune  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRID_CONFIG = ROOT / 'scripts' / 'experiments' / 'finetune_recipe_grid' / 'config.yaml'


class TestExpandRecipeAxes:
    def test_absent_axes_is_the_single_unnamed_recipe(self):
        assert expand_recipe_axes(None) == {None: {}}
        assert expand_recipe_axes({}) == {None: {}}

    def test_product_names_and_overrides(self):
        r = expand_recipe_axes({
            'head_lr': ['3e-3', 3e-4], 'encoder_lr': [3e-5],
            'pct_start': [0.1, 0.3], 'train_top_blocks': [None, 2],
        })
        assert len(r) == 8
        assert list(r)[0] == 'h3em3_e3em5_w0.1_topall'
        assert r['h3em3_e3em5_w0.1_topall'] == {
            'head_lr': 0.003, 'encoder_lr': 3e-5, 'pct_start': 0.1, 'train_top_blocks': None}
        assert r['h3em4_e3em5_w0.3_top2']['train_top_blocks'] == 2
        assert all(_GWF_NAME.match(name) for name in r)

    def test_yaml_strings_are_coerced_to_floats(self):
        r = expand_recipe_axes({'head_lr': ['3e-3']})
        assert r == {'h3em3': {'head_lr': 0.003}}
        assert isinstance(r['h3em3']['head_lr'], float)

    def test_duplicate_axis_values_raise(self):
        with pytest.raises(ValueError, match='duplicate'):
            expand_recipe_axes({'head_lr': [3e-3, '3e-3']})

    def test_axis_value_formats(self):
        assert format_axis_value('head_lr', 0.003) == 'h3em3'
        assert format_axis_value('encoder_lr', 2.5e-4) == 'e2.5em4'
        assert format_axis_value('pct_start', 0.1) == 'w0.1'
        assert format_axis_value('train_top_blocks', None) == 'topall'
        assert format_axis_value('train_top_blocks', 3) == 'top3'

    def test_committed_grid_config(self):
        cfg = yaml.safe_load(open(GRID_CONFIG))
        recipes = expand_recipe_axes(cfg['recipe_axes'])
        assert len(recipes) == 5 * 5 * 2 * 4 == 200
        assert all(key in cfg['classifier'] for key in cfg['recipe_axes'])
        assert cfg['scaling']['early_stop_patience'] == 0
        assert cfg['scaling']['max_epochs'] == 60
        assert cfg['train_sizes'] == [5000]
        assert cfg['analysis'] == {'preds': False, 'fteval': False}


class TestOverrides:
    @pytest.mark.parametrize('value', [None, 2, 0.003, 3e-5, 0.1, 'accuracy'])
    def test_format_parse_round_trip(self, value):
        key, text = format_override('k', value).split('=', 1)
        assert key == 'k'
        parsed = parse_override(text)
        assert parsed == value and type(parsed) is type(value)

    def test_apply_overrides_types_and_provenance(self):
        import scripts.finetune as ft
        cfg = {'classifier': dict(ft.DEFAULT_CLASSIFIER)}
        ov = ft.apply_overrides(cfg, ['head_lr=0.0003', 'train_top_blocks=2', 'pct_start=0.3',
                                      'encoder_lr=3e-05'])
        assert ov == {'head_lr': 0.0003, 'train_top_blocks': 2, 'pct_start': 0.3,
                      'encoder_lr': 3e-05}
        assert cfg['classifier']['head_lr'] == 0.0003
        assert cfg['classifier']['train_top_blocks'] == 2

    def test_apply_overrides_rejects_unknown_key(self):
        import scripts.finetune as ft
        cfg = {'classifier': dict(ft.DEFAULT_CLASSIFIER)}
        with pytest.raises(KeyError, match='not a classifier key'):
            ft.apply_overrides(cfg, ['bogus=1'])

    def test_apply_overrides_rejects_malformed(self):
        import scripts.finetune as ft
        cfg = {'classifier': dict(ft.DEFAULT_CLASSIFIER)}
        with pytest.raises(ValueError, match='KEY=VALUE'):
            ft.apply_overrides(cfg, ['head_lr'])


def _classifier(**overrides):
    import scripts.finetune as ft
    c = dict(ft.DEFAULT_CLASSIFIER)
    c.update(head_lr=3e-4, encoder_lr=3e-5)
    c.update(overrides)
    return c


def _trainable(model):
    return {n for n, p in model.named_parameters() if p.requires_grad}


def _n_opt_params(opt):
    return sum(p.numel() for g in opt.param_groups for p in g['params'])


def _group_lrs(opt):
    """Base LRs per group. The cosine scheduler is attached inside
    build_optimizer and applies warmup step 0 (factor 0) at construction, so
    `lr` reads 0.0; LambdaLR keeps the configured value in `initial_lr`."""
    return [g['initial_lr'] for g in opt.param_groups]


class TestPartialFreeze:
    """train_top_blocks=k: head + top k transformer blocks train, the rest of
    the encoder is frozen; the optimizer holds exactly the trainable set."""

    def _model(self):
        return DirectClassifierSmallRF(32, 4, 2, 32)

    def test_top_k_blocks_and_head_trainable(self):
        import scripts.finetune as ft
        m = self._model()
        opt, _, head_lr, enc_lr = ft.build_optimizer(m, _classifier(train_top_blocks=2), 100)
        names = _trainable(m)
        assert names
        assert all(n.startswith(('head.', 'encoder.blocks.2.', 'encoder.blocks.3.')) for n in names)
        assert any(n.startswith('encoder.blocks.2.') for n in names)
        assert any(n.startswith('encoder.blocks.3.') for n in names)
        assert any(n.startswith('head.') for n in names)
        frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
        assert any(n.startswith('encoder.blocks.0.') for n in frozen)
        assert any(n.startswith('encoder.blocks.1.') for n in frozen)
        assert any(n.startswith('encoder.cnn.') for n in frozen)
        assert any(n.startswith('encoder.embed.') for n in frozen)
        assert (head_lr, enc_lr) == (3e-4, 3e-5)
        assert _group_lrs(opt) == [3e-4, 3e-5]
        assert _n_opt_params(opt) == sum(p.numel() for p in m.parameters() if p.requires_grad)

    def test_none_trains_everything(self):
        import scripts.finetune as ft
        m = self._model()
        opt, _, _, _ = ft.build_optimizer(m, _classifier(train_top_blocks=None), 100)
        assert all(p.requires_grad for p in m.parameters())
        assert len(opt.param_groups) == 2
        assert _n_opt_params(opt) == sum(p.numel() for p in m.parameters())

    def test_tied_lrs_single_group_over_trainable_only(self):
        import scripts.finetune as ft
        m = self._model()
        opt, _, head_lr, enc_lr = ft.build_optimizer(
            m, _classifier(head_lr=3e-4, encoder_lr=3e-4, train_top_blocks=1), 100)
        assert len(opt.param_groups) == 1
        assert _group_lrs(opt) == [3e-4] and head_lr == enc_lr == 3e-4
        assert _n_opt_params(opt) == sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert all(n.startswith(('head.', 'encoder.blocks.3.')) for n in _trainable(m))

    def test_tied_lrs_without_freezing_uses_head_lr_not_max_lr(self):
        """The single-group branch used to read max_lr; every config that
        reaches it ties all three, so lr=head_lr is the same number there and
        the right one for grid cells whose max_lr is inert."""
        import scripts.finetune as ft
        m = self._model()
        opt, _, _, _ = ft.build_optimizer(
            m, _classifier(max_lr=3e-3, head_lr=1e-4, encoder_lr=1e-4), 100)
        assert len(opt.param_groups) == 1
        assert _group_lrs(opt) == [1e-4]
        assert _n_opt_params(opt) == sum(p.numel() for p in m.parameters())

    def test_conflicts_with_freeze_encoder(self):
        import scripts.finetune as ft
        with pytest.raises(ValueError, match='conflicts'):
            ft.build_optimizer(self._model(), _classifier(freeze_encoder=True, train_top_blocks=1), 100)

    @pytest.mark.parametrize('k', [0, 5])
    def test_out_of_range_raises(self, k):
        import scripts.finetune as ft
        with pytest.raises(ValueError, match='outside'):
            ft.build_optimizer(self._model(), _classifier(train_top_blocks=k), 100)

    def test_frozen_path_unchanged(self):
        import scripts.finetune as ft
        m = self._model()
        opt, _, head_lr, enc_lr = ft.build_optimizer(m, _classifier(freeze_encoder=True), 100)
        assert enc_lr == 0.0 and head_lr == 3e-4
        assert len(opt.param_groups) == 1
        assert all(n.startswith('head.') for n in _trainable(m))
        assert _n_opt_params(opt) == sum(p.numel() for n, p in m.named_parameters() if n.startswith('head.'))


class TestRecipeProvenance:
    def test_csv_and_checkpoint_carry_recipe(self, tmp_path, monkeypatch):
        recipe = 'h3em4_e3em5_w0.3_top2'
        _, rows = _run_finetune(
            tmp_path, monkeypatch, [1.0, 0.9], {},
            plan_extra={'recipe': recipe, 'recipe_overrides': {'head_lr': 3e-4, 'train_top_blocks': 2}},
            c_extra={'pct_start': 0.3, 'train_top_blocks': 2},
        )
        header, data = rows[0], rows[1:]
        idx = {k: header.index(k) for k in ('recipe', 'pct_start', 'train_top_blocks')}
        assert data
        for row in data:
            assert row[idx['recipe']] == recipe
            assert row[idx['pct_start']] == '0.3'
            assert row[idx['train_top_blocks']] == '2'
        ckpt = torch.load(tmp_path / 'best_ckpt.pt', weights_only=False)
        assert ckpt['recipe'] == recipe
        assert ckpt['recipe_overrides'] == {'head_lr': 3e-4, 'train_top_blocks': 2}

    def test_recipe_less_run_leaves_columns_blank(self, tmp_path, monkeypatch):
        _, rows = _run_finetune(tmp_path, monkeypatch, [1.0, 0.9], {})
        header, data = rows[0], rows[1:]
        idx = {k: header.index(k) for k in ('recipe', 'train_top_blocks')}
        for row in data:
            assert row[idx['recipe']] == ''
            assert row[idx['train_top_blocks']] == ''
        ckpt = torch.load(tmp_path / 'best_ckpt.pt', weights_only=False)
        assert ckpt['recipe'] is None
        assert ckpt['recipe_overrides'] == {}
