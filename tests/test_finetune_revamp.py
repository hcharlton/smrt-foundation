"""Tests for the fine-tune revamp (supervised_53_finetune_revamp / F-series).

Covers:
  - SmrtEncoder.forward_to_layer parity at the final layer (Phase 0.3)
  - DirectClassifierMidLayer accepts a layer_idx and reads from there (F1)
  - DirectClassifierWithDecoder loads ssl_58-style decoder weights (F3)
  - DirectClassifierBigHead has the expected 3-layer head structure (F4)
  - LP-FT + LLDR optimizer wiring produces strictly-decreasing per-layer LRs (F2)
  - select_best_ssl_checkpoint smoke (Phase 3.0) — temp dir with a fake CSV.
  - finetune.py early stopping on stale val loss (patience/min_evals knobs),
    with the original 17 results.csv columns unchanged (replicate provenance
    columns appended at the tail).
  - load_config rejects an unknown select_metric.
  - Replicate knobs: LabeledMemmapDataset offset (disjoint chunks, offset=0
    identity, loud pool-exhaustion errors), rep/seed/subset_offset in the
    results.csv rows, and the auroc-selected sibling checkpoint.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from smrt_foundation.model import (
    SmrtEncoder, SmrtEncoderSmallRF,
    DirectClassifierMidLayer, DirectClassifierWithDecoder,
    DirectClassifierBigHead, SmrtDecoder,
)


D_MODEL = 32
N_LAYERS = 4
N_HEAD = 2
CONTEXT = 32
BATCH = 4


@pytest.fixture
def sample_input():
    x = torch.zeros(BATCH, CONTEXT, 4)
    x[..., 0] = torch.randint(0, 5, (BATCH, CONTEXT)).float()
    x[..., 1] = torch.randn(BATCH, CONTEXT)
    x[..., 2] = torch.randn(BATCH, CONTEXT)
    return x


class TestForwardToLayer:
    """Phase 0.3: SmrtEncoder.forward_to_layer."""

    def test_returns_correct_shape(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            for li in range(N_LAYERS):
                c = enc.forward_to_layer(sample_input, li)
            # Final output shape is [B, T/4, d] (4x downsample)
            assert c.shape == (BATCH, CONTEXT // 4, D_MODEL)

    def test_final_layer_matches_forward(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            via_forward = enc(sample_input)
            via_to_layer = enc.forward_to_layer(sample_input, N_LAYERS - 1)
            via_neg1 = enc.forward_to_layer(sample_input, -1)
        assert torch.allclose(via_forward, via_to_layer, atol=1e-6)
        assert torch.allclose(via_forward, via_neg1, atol=1e-6)

    def test_middle_layer_differs_from_final(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            mid = enc.forward_to_layer(sample_input, 0)
            final = enc.forward_to_layer(sample_input, N_LAYERS - 1)
        assert not torch.allclose(mid, final, atol=1e-3)

    def test_smallrf_inherits(self, sample_input):
        enc = SmrtEncoderSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            c = enc.forward_to_layer(sample_input, 0)
        assert c.shape == (BATCH, CONTEXT // 4, D_MODEL)


class TestDirectClassifierMidLayer:
    """F1."""

    def test_forward_shape(self, sample_input):
        cls = DirectClassifierMidLayer(
            D_MODEL, N_LAYERS, N_HEAD, CONTEXT, layer_idx=1,
        )
        out = cls(sample_input)
        assert out.shape == (BATCH, 1)

    def test_layer_idx_changes_output(self, sample_input):
        torch.manual_seed(0)
        cls0 = DirectClassifierMidLayer(D_MODEL, N_LAYERS, N_HEAD, CONTEXT, layer_idx=0).eval()
        torch.manual_seed(0)
        cls3 = DirectClassifierMidLayer(D_MODEL, N_LAYERS, N_HEAD, CONTEXT, layer_idx=3).eval()
        # Re-seed the encoder weights identically; layer_idx is the only
        # difference. The two outputs should differ on a non-trivial input.
        with torch.no_grad():
            assert not torch.allclose(cls0(sample_input), cls3(sample_input), atol=1e-3)

    def test_loads_smrtencoder_smallrf_state_dict(self):
        """Encoder portion should accept a SmrtEncoderSmallRF state_dict (the
        ssl_58 / ssl_59 case). PE shape mismatch tolerated by strict=False."""
        ssl_enc = SmrtEncoderSmallRF(D_MODEL, N_LAYERS, N_HEAD, max_len=512)  # ssl context
        cls = DirectClassifierMidLayer(
            D_MODEL, N_LAYERS, N_HEAD, max_len=CONTEXT,  # supervised context
            layer_idx=1, cnn_variant='small_rf',
        )
        sd = {k: v for k, v in ssl_enc.state_dict().items()
              if not (k == 'pe.pe' and v.shape != cls.encoder.pe.pe.shape)}
        missing, unexpected = cls.encoder.load_state_dict(sd, strict=False)
        # Only PE should be missing (different context length).
        assert all('pe.pe' in m for m in missing), f"unexpected missing: {missing}"
        assert not unexpected


class TestDirectClassifierWithDecoder:
    """F3."""

    def test_forward_shape(self, sample_input):
        cls = DirectClassifierWithDecoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        assert cls(sample_input).shape == (BATCH, 1)

    def test_loads_smrtdecoder_upsample(self):
        """SSL decoder is `SmrtDecoder` whose `.upsample.*` keys should map onto
        DirectClassifierWithDecoder's `decoder_upsample.*` after a prefix
        rename."""
        sd = SmrtDecoder(D_MODEL).state_dict()
        # Filter to upsample.* and remap.
        remapped = {
            k.replace('upsample.', 'decoder_upsample.', 1): v
            for k, v in sd.items() if k.startswith('upsample.')
        }
        cls = DirectClassifierWithDecoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        missing, unexpected = cls.load_state_dict(remapped, strict=False)
        # Encoder + head are missing (we only loaded decoder_upsample).
        assert all(m.startswith(('encoder.', 'head.')) for m in missing)
        assert not unexpected, f"unexpected: {unexpected}"


class TestDirectClassifierBigHead:
    """F4."""

    def test_forward_shape(self, sample_input):
        cls = DirectClassifierBigHead(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        assert cls(sample_input).shape == (BATCH, 1)

    def test_head_has_three_linear_layers(self):
        cls = DirectClassifierBigHead(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        linears = [m for m in cls.head if isinstance(m, nn.Linear)]
        assert len(linears) == 3

    def test_head_keeps_full_width(self):
        cls = DirectClassifierBigHead(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        linears = [m for m in cls.head if isinstance(m, nn.Linear)]
        # Linear(d, d) -> Linear(d, d/2) -> Linear(d/2, 1)
        assert linears[0].in_features == D_MODEL and linears[0].out_features == D_MODEL
        assert linears[1].in_features == D_MODEL and linears[1].out_features == D_MODEL // 2
        assert linears[2].in_features == D_MODEL // 2 and linears[2].out_features == 1


class TestLPFTOptimizer:
    """F2: layer-wise LR decay produces strictly-decreasing LRs from head to base."""

    def test_lr_decay_monotone(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.ds_grid_v3 import _build_optimizer

        from smrt_foundation.model import DirectClassifierSmallRF
        cls = DirectClassifierSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        cfg = {
            'treatment': 'lpft_lldr',
            'd_model': D_MODEL, 'n_layers': N_LAYERS, 'n_head': N_HEAD,
            'context': CONTEXT,
            'max_lr': 3e-3, 'weight_decay': 0.02, 'pct_start': 0.1,
            'warmup_epochs': 5, 'lldr_decay': 0.7,
        }
        opt, sched, warmup_epochs = _build_optimizer(cls, cfg, total_steps=1000)
        assert warmup_epochs == 5
        # Read `initial_lr` (the base before scheduler scaling). Group order:
        # head, block_0, block_1, ..., block_{L-1}, base. block_i gets
        # max_lr * decay^(L - i): block_0=max_lr*decay^L (smallest of blocks),
        # block_{L-1}=max_lr*decay^1 (largest of blocks), base=max_lr*decay^(L+1).
        names = [g.get('name', '') for g in opt.param_groups]
        lrs = [g.get('initial_lr', g['lr']) for g in opt.param_groups]
        head_idx = names.index('head')
        base_idx = names.index('base')
        block_lrs = sorted(
            [(int(n.split('_')[1]), lr) for n, lr in zip(names, lrs) if n.startswith('block_')],
            key=lambda kv: kv[0],
        )
        # block_0 (deepest) < block_{L-1} (top, just under head)
        assert block_lrs[0][1] < block_lrs[-1][1], block_lrs
        # head > top block > deepest block > base
        assert lrs[head_idx] > block_lrs[-1][1] > block_lrs[0][1] > lrs[base_idx]

    def test_baseline_treatment_single_group(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.ds_grid_v3 import _build_optimizer
        from smrt_foundation.model import DirectClassifierSmallRF
        cls = DirectClassifierSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        cfg = {
            'treatment': 'baseline',
            'max_lr': 3e-3, 'weight_decay': 0.02, 'pct_start': 0.1,
        }
        opt, _, boundary = _build_optimizer(cls, cfg, total_steps=1000)
        assert boundary == 0
        assert len(opt.param_groups) == 1


class TestSelectBestCheckpoint:
    """Phase 3.0: best-checkpoint resolver with a synthetic probe_history.csv."""

    def test_picks_max_top1(self, tmp_path: Path):
        from scripts.utils.select_best_ssl_checkpoint import select_best_ssl_checkpoint

        exp_dir = tmp_path / 'exp'
        ckpt_dir = exp_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True)
        for step in (0, 100, 200, 300, 400):
            (ckpt_dir / f'step_{step}.pt').write_bytes(b'x')
        (exp_dir / 'config.yaml').write_text(
            "experiment_type: ssl\nexperiment_name: testexp\n"
        )

        tb_logs = tmp_path / 'tb' / 'ssl' / 'testexp' / 'run_0'
        tb_logs.mkdir(parents=True)
        with open(tb_logs / 'probe_history.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['step', 'probe_top1', 'probe_auroc'])
            w.writerow([0, 0.50, 0.55])
            w.writerow([100, 0.55, 0.60])
            w.writerow([200, 0.62, 0.68])  # peak
            w.writerow([300, 0.60, 0.66])
            w.writerow([400, 0.59, 0.64])

        path = select_best_ssl_checkpoint(
            exp_dir, training_logs_root=str(tmp_path / 'tb'),
        )
        assert path.endswith('step_200.pt')

    def test_picks_max_top1_flat_layout(self, tmp_path: Path):
        """Production layout: TB writer drops probe_history.csv directly
        under training_logs/<exp_type>/<exp_name>/ (no run_N/ subdir)."""
        from scripts.utils.select_best_ssl_checkpoint import select_best_ssl_checkpoint

        exp_dir = tmp_path / 'exp'
        ckpt_dir = exp_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True)
        for step in (0, 100, 200, 300, 400):
            (ckpt_dir / f'step_{step}.pt').write_bytes(b'x')
        (exp_dir / 'config.yaml').write_text(
            "experiment_type: ssl\nexperiment_name: testexp\n"
        )

        flat = tmp_path / 'tb' / 'ssl' / 'testexp'
        flat.mkdir(parents=True)
        with open(flat / 'probe_history.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['step', 'probe_top1', 'probe_auroc'])
            w.writerow([100, 0.55, 0.60])
            w.writerow([200, 0.62, 0.68])  # peak
            w.writerow([300, 0.60, 0.66])

        path = select_best_ssl_checkpoint(
            exp_dir, training_logs_root=str(tmp_path / 'tb'),
        )
        assert path.endswith('step_200.pt')

    def test_falls_back_to_latest_step_when_no_csv(self, tmp_path: Path):
        """When probe_history.csv is unreadable, prefer the highest-numbered
        step_<N>.pt over final_model.pt. Most SSL runs never emit a
        final_model.pt — they only save step_<N>.pt milestones."""
        from scripts.utils.select_best_ssl_checkpoint import select_best_ssl_checkpoint
        exp_dir = tmp_path / 'exp'
        ckpt_dir = exp_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True)
        for step in (100, 200, 300):
            (ckpt_dir / f'step_{step}.pt').write_bytes(b'x')
        # final_model.pt deliberately absent.
        (exp_dir / 'config.yaml').write_text(
            "experiment_type: ssl\nexperiment_name: testexp\n"
        )
        path = select_best_ssl_checkpoint(
            exp_dir, training_logs_root=str(tmp_path / 'tb_missing'),
        )
        assert path.endswith('step_300.pt')

    def test_falls_back_to_final_when_no_csv_and_no_steps(self, tmp_path: Path):
        from scripts.utils.select_best_ssl_checkpoint import select_best_ssl_checkpoint
        exp_dir = tmp_path / 'exp'
        ckpt_dir = exp_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / 'final_model.pt').write_bytes(b'x')
        (exp_dir / 'config.yaml').write_text(
            "experiment_type: ssl\nexperiment_name: testexp\n"
        )
        path = select_best_ssl_checkpoint(
            exp_dir, training_logs_root=str(tmp_path / 'tb_missing'),
        )
        assert path.endswith('final_model.pt')


class _TinyClassifier(nn.Module):
    """Minimal stand-in with the encoder/head split finetune() saves."""

    def __init__(self, n_features=4):
        super().__init__()
        self.encoder = nn.Linear(n_features, n_features)
        self.head = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.head(self.encoder(x))


def _run_finetune(tmp_path, monkeypatch, val_losses, scaling,
                  plan_extra=None, c_extra=None):
    """Drive scripts.finetune.finetune() on CPU with `evaluate` monkeypatched to
    return a scripted val-loss sequence (metrics held constant so best-ckpt
    selection on accuracy never interferes with the loss-keyed stopping).
    Evals every step so eval point k sees val_losses[k-1]. `plan_extra` /
    `c_extra` merge into the plan and classifier dicts (recipe provenance)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import scripts.finetune as ft

    seq = iter(val_losses)

    def fake_evaluate(model, val_x, val_y, batch_size, metrics, criterion):
        results = {'f1': 0.5, 'auroc': 0.5, 'auprc': 0.5, 'accuracy': 0.5}
        return results, next(seq)

    monkeypatch.setattr(ft, 'evaluate', fake_evaluate)

    model = _TinyClassifier()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    criterion = nn.BCEWithLogitsLoss()
    train_x = torch.randn(64, 4)
    train_y = torch.randint(0, 2, (64,)).float()

    n_steps = len(val_losses)
    plan = {
        'train_size': 64, 'train_bs': 8, 'total_steps': n_steps,
        'steps_per_epoch': 8, 'eval_steps': list(range(1, n_steps + 1)),
        'rep': 0, 'seed': 42, 'subset_offset': 0,
    }
    c = {'batch_size': 16, 'max_lr': 1e-3, 'label_smoothing': 0.0,
         'select_metric': 'accuracy'}
    plan.update(plan_extra or {})
    c.update(c_extra or {})

    class _Norm:
        def save_stats(self):
            return {}

    n_evals = ft.finetune(
        model, opt, sched, criterion, {}, train_x, train_y,
        train_x[:16], train_y[:16], plan, c, {'name': 'tiny'}, 'random',
        str(tmp_path), _Norm(), {'scaling': scaling}, 1e-3, 1e-3, '[test]',
    )
    with open(tmp_path / 'results.csv', newline='') as f:
        rows = list(csv.reader(f))
    return n_evals, rows


class TestEarlyStopping:
    """Phase C: finetune.py stops when the val loss goes stale."""

    # Best val loss at eval 2 (0.9), stale ever after.
    STALE_AFTER_2 = [1.0, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99, 1.01, 1.02, 1.03]

    def test_stops_on_stale_val_loss(self, tmp_path, monkeypatch):
        scaling = {'early_stop_patience': 2, 'early_stop_min_evals': 3}
        n_evals, rows = _run_finetune(tmp_path, monkeypatch, self.STALE_AFTER_2, scaling)
        # stale hits 2 at eval 4 (>= min_evals 3): stop there.
        assert n_evals == 4
        assert len(rows) == 1 + 4  # header + one row per eval point

    def test_min_evals_guard(self, tmp_path, monkeypatch):
        scaling = {'early_stop_patience': 2, 'early_stop_min_evals': 8}
        n_evals, _ = _run_finetune(tmp_path, monkeypatch, self.STALE_AFTER_2, scaling)
        # Patience is long exceeded, but the guard holds until eval 8.
        assert n_evals == 8

    def test_disabled_when_knobs_absent(self, tmp_path, monkeypatch):
        n_evals, _ = _run_finetune(tmp_path, monkeypatch, self.STALE_AFTER_2, {})
        assert n_evals == len(self.STALE_AFTER_2)

    def test_patience_zero_disables(self, tmp_path, monkeypatch):
        scaling = {'early_stop_patience': 0, 'early_stop_min_evals': 3}
        n_evals, _ = _run_finetune(tmp_path, monkeypatch, self.STALE_AFTER_2, scaling)
        assert n_evals == len(self.STALE_AFTER_2)

    def test_no_stop_while_improving(self, tmp_path, monkeypatch):
        losses = [1.0 - 0.05 * i for i in range(10)]
        scaling = {'early_stop_patience': 1, 'early_stop_min_evals': 1}
        n_evals, _ = _run_finetune(tmp_path, monkeypatch, losses, scaling)
        assert n_evals == len(losses)

    def test_csv_header_unchanged(self, tmp_path, monkeypatch):
        """Early-stopped runs keep the header analyze.py and
        ft_eval._collect_results expect; they just have fewer rows. The
        original 17 columns must stay in place; the provenance columns
        (replicates: rep, seed, subset_offset; recipe grids: recipe,
        pct_start, train_top_blocks) are appended at the tail so any
        positional reader of the first 17 stays valid."""
        import scripts.finetune as ft
        scaling = {'early_stop_patience': 2, 'early_stop_min_evals': 3}
        _, rows = _run_finetune(tmp_path, monkeypatch, self.STALE_AFTER_2, scaling)
        assert len(ft.CSV_HEADER) == 23
        assert ft.CSV_HEADER[:17] == [
            'arch_name', 'init_name', 'train_size', 'train_bs',
            'max_lr', 'head_lr', 'encoder_lr', 'label_smoothing',
            'eval_point', 'step', 'train_loss', 'val_loss',
            'val_f1', 'val_auroc', 'val_auprc', 'val_accuracy',
            'epochs_completed',
        ]
        assert ft.CSV_HEADER[17:] == ['rep', 'seed', 'subset_offset',
                                      'recipe', 'pct_start', 'train_top_blocks']
        assert rows[0] == ft.CSV_HEADER


class TestLoadConfigValidation:
    """Phase C: load_config rejects an unknown select_metric outright instead of
    letting the old results.get() fallback silently score on accuracy."""

    def _write_config(self, tmp_path, select_metric):
        cfg = tmp_path / 'config.yaml'
        cfg.write_text(
            "pos_data_train: x\nneg_data_train: x\n"
            "pos_data_val: x\nneg_data_val: x\n"
            "architectures: {}\nscaling: {}\n"
            f"classifier: {{select_metric: {select_metric}}}\n"
        )
        return str(cfg)

    def test_rejects_unknown_metric(self, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.finetune import load_config
        with pytest.raises(AssertionError, match='select_metric'):
            load_config(self._write_config(tmp_path, 'acc'))

    def test_accepts_known_metrics(self, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.finetune import load_config
        for metric in ('accuracy', 'auroc', 'auprc', 'f1', 'loss'):
            config = load_config(self._write_config(tmp_path, metric))
            assert config['classifier']['select_metric'] == metric


def _write_labeled_shards(root, n_shards=2, shard_rows=8):
    """Synthetic pos/neg shard dirs. Every element of a row equals its global
    per-class row index (neg rows +100), so item values identify rows."""
    import numpy as np
    dirs = {}
    for cls, base in (('pos', 0), ('neg', 100)):
        d = root / cls
        d.mkdir()
        for s in range(n_shards):
            rows = np.stack([
                np.full((4, 2), base + s * shard_rows + r, dtype=np.float32)
                for r in range(shard_rows)
            ])
            np.save(d / f'shard_{s:05d}.npy', rows)
        dirs[cls] = str(d)
    return dirs['pos'], dirs['neg']


def _row_ids(ds):
    return sorted(ds[i][0][0, 0].item() for i in range(len(ds)))


class TestReplicateKnobs:
    """Replicate support: disjoint train chunks via the dataset offset, the
    provenance columns in results.csv, and the auroc-selected checkpoint."""

    def test_offset_zero_is_identity(self, tmp_path):
        from smrt_foundation.dataset import LabeledMemmapDataset
        pos, neg = _write_labeled_shards(tmp_path)
        base = LabeledMemmapDataset(pos, neg, limit=8)
        ds0 = LabeledMemmapDataset(pos, neg, limit=8, offset=0)
        assert len(base) == len(ds0) == 8
        assert _row_ids(base) == _row_ids(ds0)

    def test_offset_chunks_are_disjoint(self, tmp_path):
        from smrt_foundation.dataset import LabeledMemmapDataset
        pos, neg = _write_labeled_shards(tmp_path)  # 16 rows per class
        ds0 = LabeledMemmapDataset(pos, neg, limit=8, offset=0)
        ds1 = LabeledMemmapDataset(pos, neg, limit=8, offset=8)
        ids0, ids1 = set(_row_ids(ds0)), set(_row_ids(ds1))
        assert len(ds1) == 8
        assert not ids0 & ids1
        # rep 1's chunk starts right where the per-class offset says: rows
        # 8..11 of each class (offset crosses the 8-row shard boundary).
        assert ids1 == {8, 9, 10, 11, 108, 109, 110, 111}

    def test_offset_pool_exhaustion_raises(self, tmp_path):
        from smrt_foundation.dataset import LabeledMemmapDataset
        pos, neg = _write_labeled_shards(tmp_path)  # 16 rows per class
        with pytest.raises(ValueError, match='exceeds the pool'):
            LabeledMemmapDataset(pos, neg, limit=8, offset=14)

    def test_offset_requires_limit(self, tmp_path):
        from smrt_foundation.dataset import LabeledMemmapDataset
        pos, neg = _write_labeled_shards(tmp_path)
        with pytest.raises(ValueError, match='positive limit'):
            LabeledMemmapDataset(pos, neg, limit=0, offset=8)

    def test_csv_rows_carry_provenance(self, tmp_path, monkeypatch):
        _, rows = _run_finetune(tmp_path, monkeypatch, [1.0, 0.9, 0.8], {})
        header, data = rows[0], rows[1:]
        idx = {k: header.index(k) for k in ('rep', 'seed', 'subset_offset')}
        for row in data:
            assert row[idx['rep']] == '0'
            assert row[idx['seed']] == '42'
            assert row[idx['subset_offset']] == '0'

    def test_auroc_sibling_checkpoint_saved(self, tmp_path, monkeypatch):
        _run_finetune(tmp_path, monkeypatch, [1.0, 0.9, 0.8], {})
        ckpt = torch.load(tmp_path / 'best_ckpt_auroc.pt', weights_only=False)
        assert ckpt['select_metric'] == 'auroc'
        for k in ('rep', 'seed', 'subset_offset'):
            assert k in ckpt
        # The accuracy-selected checkpoint keeps its select_metric.
        main = torch.load(tmp_path / 'best_ckpt.pt', weights_only=False)
        assert main['select_metric'] == 'accuracy'
