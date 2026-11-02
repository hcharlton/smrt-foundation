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
    _GWF_NAME, cell_recipes, expand_recipe_axes, format_axis_value, format_override, parse_override,
    recipe_name,
)
from smrt_foundation.model import DirectClassifierSmallRF  # noqa: E402
from tests.test_finetune_revamp import _run_finetune  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRID_CONFIG = ROOT / 'scripts' / 'experiments' / 'finetune_recipe_grid' / 'config.yaml'
SEARCH_CONFIG = ROOT / 'scripts' / 'experiments' / 'finetune_scratch_search_cpgv3' / 'config.yaml'
TUNED_CONFIG = ROOT / 'scripts' / 'experiments' / 'finetune_scratch_tuned_cpgv3' / 'config.yaml'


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
        # the from-scratch search axes (2026-10-16): weight decay 0 as the integer 0 -> wd0
        assert format_axis_value('max_lr', 3e-4) == 'lr3em4'
        assert format_axis_value('weight_decay', 0) == 'wd0'
        assert format_axis_value('weight_decay', 0.02) == 'wd0.02'
        assert format_axis_value('batch_size', 512) == 'bs512'

    def test_recipe_name_is_the_grid_name(self):
        overrides = {'max_lr': 3e-4, 'weight_decay': 0.02, 'batch_size': 512}
        assert recipe_name(overrides) == 'lr3em4_wd0.02_bs512'
        grid = expand_recipe_axes({'max_lr': ['3e-4'], 'weight_decay': [0.02], 'batch_size': [512]})
        assert grid == {'lr3em4_wd0.02_bs512': overrides}
        with pytest.raises(ValueError, match='not a valid gwf name'):
            recipe_name({'max_lr': 'a-b'})

    def test_committed_search_config(self):
        cfg = yaml.safe_load(open(SEARCH_CONFIG))
        recipes = expand_recipe_axes(cfg['recipe_axes'])
        assert len(recipes) == 40
        assert all(_GWF_NAME.match(name) for name in recipes)
        assert list(recipes)[0] == 'lr3em5_wd0_bs64' and list(recipes)[-1] == 'lr3em3_wd0.3_bs512'
        assert cfg['classifier']['head_lr'] is None and cfg['classifier']['encoder_lr'] is None
        assert cfg['scaling']['min_steps'] == cfg['scaling']['max_steps'] == 40000
        assert cfg['analysis'] == {'preds': False, 'fteval': False, 'collect': True}
        assert list(cfg['inits']) == ['random'] and cfg['train_sizes'] == [1000, 5000, 10000]

    def test_committed_tuned_config_names_one_search_recipe_per_cell(self):
        search = expand_recipe_axes(yaml.safe_load(open(SEARCH_CONFIG))['recipe_axes'])
        cfg = yaml.safe_load(open(TUNED_CONFIG))
        assert 'recipe_axes' not in cfg
        cells = cell_recipes(cfg)
        assert len(cells) == 12 and all(len(v) == 1 for v in cells.values())
        assert all(next(iter(v)) in search for v in cells.values())
        assert cfg['replicates_by_train_size'] == {1000: 5, 5000: 5, 10000: 3}
        assert cfg['scaling']['val_limit'] == 1000000
        assert cfg['scaling']['min_steps'] == cfg['scaling']['max_steps'] == 40000
        assert cfg['analysis'] == {'preds': False, 'collect': True,
                                   'fteval_resources': {'partition': 'gpu-short', 'walltime': '02:00:00'}}

    def test_committed_grid_config(self):
        cfg = yaml.safe_load(open(GRID_CONFIG))
        recipes = expand_recipe_axes(cfg['recipe_axes'])
        assert len(recipes) == 5 * 5 * 2 * 4 == 200
        assert all(key in cfg['classifier'] for key in cfg['recipe_axes'])
        assert cfg['scaling']['early_stop_patience'] == 0
        assert cfg['scaling']['max_epochs'] == 60
        assert cfg['train_sizes'] == [5000]
        assert cfg['analysis'] == {'preds': False, 'fteval': False, 'collect': True}
        assert cfg['group'] == 'recipe_grid'


class TestCellRecipes:
    """cell_recipes (2026-10-16): the per-cell recipe map shared by register_finetune and
    register_analysis; recipe_axes broadcasts, recipes_by_cell names one recipe per cell."""
    BASE = {'architectures': {'d128_L4': {}, 'd768_L8': {}}, 'train_sizes': [1000, 5000]}

    def test_axes_broadcast_to_every_cell(self):
        cells = cell_recipes({**self.BASE, 'recipe_axes': {'max_lr': ['3e-4', 1e-3]}})
        assert set(cells) == {('d128_L4', 1000), ('d128_L4', 5000), ('d768_L8', 1000), ('d768_L8', 5000)}
        assert all(list(v) == ['lr3em4', 'lr1em3'] for v in cells.values())

    def test_no_key_is_the_unnamed_recipe_everywhere(self):
        cells = cell_recipes(dict(self.BASE))
        assert all(v == {None: {}} for v in cells.values()) and len(cells) == 4

    def test_by_cell_names_one_recipe_and_skips_absent_cells(self):
        cells = cell_recipes({**self.BASE, 'recipes_by_cell': {
            'd128_L4': {1000: {'max_lr': '3e-4', 'weight_decay': 0, 'batch_size': 64}},
            'd768_L8': {5000: {'max_lr': 1e-3, 'weight_decay': 0.3, 'batch_size': 512}}}})
        assert cells[('d128_L4', 1000)] == {'lr3em4_wd0_bs64': {'max_lr': 3e-4, 'weight_decay': 0, 'batch_size': 64}}
        assert isinstance(cells[('d128_L4', 1000)]['lr3em4_wd0_bs64']['max_lr'], float)
        assert cells[('d768_L8', 5000)] == {'lr1em3_wd0.3_bs512': {'max_lr': 1e-3, 'weight_decay': 0.3, 'batch_size': 512}}
        assert cells[('d128_L4', 5000)] == {} and cells[('d768_L8', 1000)] == {}

    def test_both_keys_raise(self):
        with pytest.raises(ValueError, match='exclusive'):
            cell_recipes({**self.BASE, 'recipe_axes': {'max_lr': [1e-3]}, 'recipes_by_cell': {'d128_L4': {}}})

    def test_unknown_cell_raises(self):
        with pytest.raises(ValueError, match='outside'):
            cell_recipes({**self.BASE, 'recipes_by_cell': {'d128_L4': {10000: {'max_lr': 1e-3}}}})
        with pytest.raises(ValueError, match='outside'):
            cell_recipes({**self.BASE, 'recipes_by_cell': {'d256_L8': {1000: {'max_lr': 1e-3}}}})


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


def _write_run(root, parts, aurocs, accs=None, losses=None, extra=None):
    """Write a minimal results.csv at root/<parts>/results.csv."""
    import csv as _csv
    import scripts.finetune as ft
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    accs = accs or [0.5] * len(aurocs)
    losses = losses or [1.0 - 0.01 * i for i in range(len(aurocs))]
    extra = extra or {}
    with open(d / 'results.csv', 'w', newline='') as f:
        w = _csv.writer(f)
        w.writerow(ft.CSV_HEADER)
        for i, (a, acc, vl) in enumerate(zip(aurocs, accs, losses)):
            row = {k: '' for k in ft.CSV_HEADER}
            row.update({'arch_name': parts[-2], 'init_name': parts[-3], 'train_size': 5000,
                        'train_bs': 512, 'max_lr': 3e-3, 'head_lr': 3e-4, 'encoder_lr': 3e-5,
                        'label_smoothing': 0.0, 'eval_point': i + 1, 'step': 10 * (i + 1),
                        'train_loss': 0.5, 'val_loss': vl, 'val_f1': 0.5, 'val_auroc': a,
                        'val_auprc': 0.5, 'val_accuracy': acc, 'epochs_completed': 1.0,
                        'rep': 0, 'seed': 42, 'subset_offset': 0, **extra})
            w.writerow([row[k] for k in ft.CSV_HEADER])
    return d


class TestGridCollect:
    CONFIG = {'classifier': {'batch_size': 512},
              'scaling': {'max_epochs': 6, 'min_steps': 10, 'max_steps': 400000}}
    # 6 epochs x ceil(5000/512)=10 steps -> total_steps 60; steps 10..60 reach it.

    def test_metrics_and_layouts(self, tmp_path):
        from scripts.grid_collect import collect, trajectory_metrics
        import polars as pl
        # Zigzag run: up, down, up, down, up.
        zig = [0.60, 0.70, 0.62, 0.72, 0.64, 0.74]
        _write_run(tmp_path, ('h3em4_e3em5_w0.3_top2', 'random', 'd128_L4', 'n5000'), zig,
                   accs=[0.5, 0.6, 0.55, 0.65, 0.5, 0.5],
                   extra={'recipe': 'h3em4_e3em5_w0.3_top2', 'pct_start': 0.3, 'train_top_blocks': 2})
        # Monotone run in a recipe-less (4-part) layout, cut short at step 30.
        _write_run(tmp_path, ('ssl_58_best', 'd768_L8', 'n5000_r1'), [0.60, 0.65, 0.70])
        runs, curves = collect(tmp_path, self.CONFIG)
        assert runs.height == 2 and curves.height == 9
        z = runs.filter(pl.col('recipe') == 'h3em4_e3em5_w0.3_top2').row(0, named=True)
        assert (z['init_name'], z['arch'], z['size'], z['rep']) == ('random', 'd128_L4', 5000, 0)
        assert z['pct_start'] == 0.3 and z['train_top_blocks'] == 2 and z['head_lr'] == 3e-4
        assert z['n_evals'] == 6 and z['last_step'] == 60 and z['total_steps'] == 60
        assert z['reached_end'] is True and z['still_rising'] is True
        assert abs(z['amp'] - (0.10 + 0.08 + 0.10 + 0.08 + 0.10) / 5) < 1e-9
        assert z['flips'] == 1.0                      # every consecutive delta changes sign
        assert abs(z['max_drop'] - 0.08) < 1e-9
        assert abs(z['drawdown'] - 0.0) < 1e-9        # best is the last point
        assert z['sel_step'] == 40 and abs(z['val_auroc_at_sel'] - 0.72) < 1e-9
        assert abs(z['best_val_accuracy'] - 0.65) < 1e-9
        m = runs.filter(pl.col('recipe').is_null()).row(0, named=True)
        assert (m['init_name'], m['arch'], m['rep']) == ('ssl_58_best', 'd768_L8', 1)
        assert m['reached_end'] is False and m['last_step'] == 30
        assert m['flips'] == 0.0 and m['max_drop'] == 0.0
        assert m['train_top_blocks'] is None and m['pct_start'] is None
        # Curves carry the identity columns and keep every eval point.
        assert set(['recipe', 'init_name', 'arch', 'size', 'rep', 'step', 'val_auroc']) <= set(curves.columns)
        assert curves.filter(pl.col('recipe').is_null()).height == 3

    def test_arch_filter_and_merge(self, tmp_path):
        from scripts.grid_collect import collect, merge
        import polars as pl
        _write_run(tmp_path, ('h3em4_e3em5_w0.3_top2', 'random', 'd128_L4', 'n5000'), [0.6, 0.7, 0.8],
                   extra={'recipe': 'h3em4_e3em5_w0.3_top2'})
        _write_run(tmp_path, ('h3em4_e3em5_w0.3_top2', 'random', 'd768_L8', 'n5000'), [0.5, 0.6],
                   extra={'recipe': 'h3em4_e3em5_w0.3_top2'})
        a_runs, a_curves = collect(tmp_path, self.CONFIG, arch='d128_L4')
        b_runs, b_curves = collect(tmp_path, self.CONFIG, arch='d768_L8')
        assert a_runs['arch'].to_list() == ['d128_L4'] and b_runs['arch'].to_list() == ['d768_L8']
        assert a_curves.height == 3 and b_curves.height == 2
        for i, (r, c) in enumerate([(a_runs, a_curves), (b_runs, b_curves)]):
            r.write_parquet(tmp_path / f'{i}_runs.parquet'); c.write_parquet(tmp_path / f'{i}_curves.parquet')
        runs, curves = merge([tmp_path / '0_runs.parquet', tmp_path / '1_runs.parquet'],
                             [tmp_path / '0_curves.parquet', tmp_path / '1_curves.parquet'])
        full_runs, full_curves = collect(tmp_path, self.CONFIG)
        assert runs.height == full_runs.height == 2 and curves.height == full_curves.height == 5
        assert sorted(runs['arch'].to_list()) == ['d128_L4', 'd768_L8']
        with pytest.raises(SystemExit, match='d999'):
            collect(tmp_path, self.CONFIG, arch='d999')

    def test_short_curves_have_null_flips(self):
        from scripts.grid_collect import trajectory_metrics
        import polars as pl
        df = pl.DataFrame({'step': [10, 20], 'val_auroc': [0.6, 0.7],
                           'val_accuracy': [0.5, 0.6], 'val_loss': [1.0, 0.9]})
        m = trajectory_metrics(df, 60)
        assert m['flips'] is None and abs(m['amp'] - 0.1) < 1e-9 and m['reached_end'] is False
