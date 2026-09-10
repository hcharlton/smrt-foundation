"""scripts/ssl_collect.py: per-run, per-milestone and per-attempt facts from a
synthetic ssl_58 run tree; the auto_best and selection rules; the assertions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import polars as pl
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.ssl_collect import collect, encoder_facts, read_run  # noqa: E402

T0 = 1_778_000_000  # 2026-05-05T18:53:20 Europe/Copenhagen
T0_ISO = '2026-05-05T18:53:20'
HOUR = 3600


def _run_dir(root, name, exp_name, steps, top1, auroc, attempts=((100, 'dgx001', T0, 'TIME LIMIT'),),
             git_hash='abc123', d_model=8):
    """A run dir with config.yaml, one <job>.out per attempt, a reprobe decoy, milestone
    checkpoints one hour apart from the first attempt's start, and the probe csv."""
    d = root / name
    (d / 'checkpoints').mkdir(parents=True)
    (d / 'config.yaml').write_text(f"""experiment_type: ssl
experiment_name: {exp_name}
resources:
  cores: 8
  memory: 64G
  walltime: '96:00:00'
  gres: gpu:8
  num_processes: 8
smrt2vec:
  d_model: {d_model}
  n_layers: 2
  n_head: 2
  context: 512
  p_mask: 0.15
  mask_size: 10
  total_steps: 1000000
  schedule_steps: 100000
  batch_size: 4
  optimizer: AdamW
  max_lr: 3.0e-4
  weight_decay: 0.02
  pct_start: 0.03
  grad_clip: 5.0
""")
    ev = root / 'logs' / exp_name
    ev.mkdir(parents=True, exist_ok=True)
    (ev / 'hparams.yaml').write_text('x: 1\n')
    for job, host, epoch, cancelled in attempts:
        lines = ['SSL dataset: 1000 reads from x', 'Model parameters: 1,234', 'Steps per epoch: 31',
                 '[00:00:01] ep 1 step 100/1000000 (100/31) | loss=1.0 lr=1e-6 7.00 it/s grad=0.1',
                 '[00:00:02] ep 1 step 200/1000000 (200/31) | loss=1.0 lr=1e-6 9.00 it/s grad=0.1',
                 '[00:00:03] ep 1 step 300/1000000 (300/31) | loss=1.0 lr=1e-6 8.00 it/s grad=0.1']
        if cancelled:
            lines.append(f'[x] error: *** JOB {job} ON {host} CANCELLED AT 2026-05-11T15:48:04 DUE TO {cancelled} ***')
        (d / f'{job}.out').write_text('\n'.join(lines) + '\n')
        (ev / f'events.out.tfevents.{epoch}.{host}.1.0').write_bytes(b'')
    (d / 'reprobe_1.out').write_text('99.00 it/s\n*** JOB 1 ON nowhere CANCELLED AT 2026-01-01T00:00:00 DUE TO PREEMPTION ***\n')
    t_start = attempts[0][2]
    for i, s in enumerate(steps):
        p = d / 'checkpoints' / f'step_{s}.pt'
        torch.save({'encoder_state_dict': {'pe.pe': torch.zeros(4, d_model), 'w': torch.zeros(d_model, d_model),
                                           'b': torch.zeros(d_model)},
                    'config': {'git_hash': git_hash}}, p)
        os.utime(p, (t_start + HOUR * (i + 1), t_start + HOUR * (i + 1)))
    (d / 'checkpoints' / 'latest').mkdir()
    pl.DataFrame({'step': steps, 'probe_top1': top1, 'probe_auroc': auroc}).write_csv(d / 'probe_history_val1.csv')
    return d


class TestSslCollect:
    def test_single_run_facts(self, tmp_path):
        d = _run_dir(tmp_path, 'size_dX', 'grid_dX', [0, 10000, 20000], [0.60, 0.70, 0.70], [0.65, 0.72, 0.73])
        runs, curves, attempts = collect([('dX', d)], tmp_path / 'logs')
        r = runs.row(0, named=True)
        assert r['arch'] == 'dX' and r['arch_idx'] == 0 and r['segment'] == 0 and r['run'] == 'size_dX'
        assert r['experiment_name'] == 'grid_dX' and r['event_dir'].endswith('logs/grid_dX')
        assert r['d_model'] == 8 and r['max_lr'] == 3e-4 and r['walltime'] == '96:00:00' and r['gpus'] == 8
        assert r['global_batch'] == 32 and r['rows_logged'] == 1000 and r['params_total'] == 1234 and r['steps_per_epoch'] == 31
        assert r['loop_it_s'] == 8.0  # median of the job log's rates; the reprobe decoy's 99 it/s is ignored
        assert r['n_milestones'] == 3 and r['first_step'] == 0 and r['last_step'] == 20000
        assert r['last_milestone_mtime'] == T0 + 3 * HOUR and r['job_start_epoch'] == T0 and r['job_start'] == T0_ISO
        assert r['auto_best_step'] == 10000 and r['auto_best_top1'] == 0.70  # first max on the tie
        assert r['best_auroc_step'] == 20000 and r['best_auroc'] == 0.73
        assert r['step0_top1'] == 0.60 and r['step0_auroc'] == 0.65 and r['selected'] is True
        assert r['params_encoder'] == 8 * 8 + 8 and r['git_hash'] == 'abc123'  # pe.pe (4 x 8) excluded
        assert r['sel_ckpt'].endswith('checkpoints/step_10000.pt')
        assert curves['step'].to_list() == [0, 10000, 20000]
        assert curves['ckpt_mtime'].to_list() == [T0 + HOUR, T0 + 2 * HOUR, T0 + 3 * HOUR]
        assert curves['probe_auroc'].to_list() == [0.65, 0.72, 0.73]
        a = attempts.row(0, named=True)
        assert attempts.height == 1 and a['job'] == 100 and a['node'] == 'dgx001' and a['attempt'] == 0
        assert a['job_start'] == T0_ISO and a['end'] == '2026-05-11T15:48:04' and a['end_reason'] == 'TIME LIMIT'
        assert a['slurm_log'].endswith('100.out') and a['event_file'].endswith(f'events.out.tfevents.{T0}.dgx001.1.0')
        assert encoder_facts(d / 'checkpoints' / 'step_0.pt') == {'params_encoder': 72, 'git_hash': 'abc123'}

    def test_completed_run_and_multiple_attempts(self, tmp_path):
        d = _run_dir(tmp_path, 'size_dY', 'grid_dY', [0, 10000], [0.5, 0.6], [0.5, 0.6],
                     attempts=((100, 'dgx001', T0, 'SIGNAL Terminated'), (101, 'dgx002', T0 + 2 * HOUR, None)))
        runs, curves, attempts = collect([('dY', d)], tmp_path / 'logs')
        assert attempts['job'].to_list() == [100, 101] and attempts['node'].to_list() == ['dgx001', 'dgx002']
        assert attempts['end_reason'].to_list() == ['SIGNAL Terminated', 'completed (total_steps reached)']
        assert attempts['end'][1] == '2026-05-05T20:53:20'  # the last milestone's mtime, two hours after T0
        r = runs.row(0, named=True)
        assert r['n_attempts'] == 2 and r['job_start_epoch'] == T0 + 2 * HOUR  # the surviving attempt

    def test_segments_selection_and_arch_order(self, tmp_path):
        other = _run_dir(tmp_path, 'size_dB', 'grid_dB', [0, 10000], [0.5, 0.55], [0.5, 0.55])
        base = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], [0.5, 0.6], [0.5, 0.6])
        long = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [20000, 30000], [0.65, 0.62], [0.7, 0.6],
                        attempts=((200, 'dgx009', T0 + 10 * HOUR, 'TIME LIMIT'),))
        runs, curves, attempts = collect([('dB', other), ('dA', base), ('dA', long)], tmp_path / 'logs')
        assert runs.select('arch', 'arch_idx', 'segment').rows() == [('dB', 0, 0), ('dA', 1, 0), ('dA', 1, 1)]
        assert runs['selected'].to_list() == [True, False, True]
        long_row = runs.row(2, named=True)
        assert long_row['step0_top1'] is None and long_row['step0_auroc'] is None
        assert long_row['auto_best_step'] == 20000 and long_row['job_start_epoch'] == T0 + 10 * HOUR
        assert curves.filter(pl.col('arch') == 'dA')['step'].to_list() == [0, 10000, 20000, 30000]
        assert attempts.select('arch', 'segment', 'job').rows() == [('dB', 0, 100), ('dA', 0, 100), ('dA', 1, 200)]

    def test_selection_can_fall_in_the_base_segment(self, tmp_path):
        base = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], [0.5, 0.9], [0.5, 0.9])
        long = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [20000, 30000], [0.65, 0.62], [0.7, 0.6])
        runs, _, _ = collect([('dA', base), ('dA', long)], tmp_path / 'logs')
        assert runs['selected'].to_list() == [True, False]
        assert runs.filter(pl.col('selected')).row(0, named=True)['auto_best_step'] == 10000

    def test_assertions(self, tmp_path):
        base = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], [0.5, 0.6], [0.5, 0.6])
        shared = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [10000, 20000], [0.5, 0.6], [0.5, 0.6])
        with pytest.raises(AssertionError, match='share a probe step'):
            collect([('dA', base), ('dA', shared)], tmp_path / 'logs')
        short = _run_dir(tmp_path, 'size_dS', 'grid_dS', [0, 10000, 20000], [0.5, 0.6, 0.7], [0.5, 0.6, 0.7])
        pl.DataFrame({'step': [0, 10000], 'probe_top1': [0.5, 0.6], 'probe_auroc': [0.5, 0.6]}).write_csv(short / 'probe_history_val1.csv')
        with pytest.raises(AssertionError, match='probe steps differ'):
            read_run('dS', 0, 0, short, tmp_path / 'logs')
        wrong_host = _run_dir(tmp_path, 'size_dH', 'grid_dH', [0, 10000], [0.5, 0.6], [0.5, 0.6],
                              attempts=((300, 'dgx001', T0, 'TIME LIMIT'),))
        (tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0}.dgx001.1.0').rename(
            tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0}.dgx002.1.0')
        with pytest.raises(AssertionError, match='log/event mismatch'):
            read_run('dH', 0, 0, wrong_host, tmp_path / 'logs')
        (tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0 + 5}.dgx003.1.0').write_bytes(b'')
        with pytest.raises(AssertionError, match='event files vs'):
            read_run('dH', 0, 0, wrong_host, tmp_path / 'logs')

    def test_no_runs_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            collect([], tmp_path / 'logs')
