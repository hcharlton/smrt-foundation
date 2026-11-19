"""scripts/ssl_collect.py: per-run, per-milestone and per-attempt facts from a
synthetic pretraining run tree; the auto_best and selection rules; how an
attempt's end is read; the assertions."""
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
PROBE_SCHEMA = {'family': pl.Utf8, 'arch': pl.Utf8, 'run': pl.Utf8, 'step': pl.Int64,
                'probe_top1': pl.Float64, 'probe_auroc': pl.Float64}


def _probe(arch, run, steps, top1, auroc):
    """The in-training probe rows of one run, as scripts/ssl_curves_collect.py writes them."""
    return pl.DataFrame({'family': 'ssl_x', 'arch': arch, 'run': run, 'step': steps,
                         'probe_top1': top1, 'probe_auroc': auroc}, schema=PROBE_SCHEMA)


def _run_dir(root, name, exp_name, steps, attempts=((100, 'gn-1001', T0, 'TIME LIMIT'),),
             git_hash='abc123', d_model=8, external=True):
    """A run dir with config.yaml and milestone checkpoints one hour apart from the first
    attempt's start, and one log and one event file per attempt (job, host, start epoch, ending).
    ending: a slurm reason writes the CANCELLED line, None the final-checkpoint line, 'died'
    neither. Logs are <run dir>/attempt<N>.stdout; with `external` the last one is written
    outside the run dir instead, as a job's stdout under .gwf/logs is. Returns (run dir, the
    external logs)."""
    d = root / name
    (d / 'checkpoints').mkdir(parents=True)
    (d / 'config.yaml').write_text(f"""experiment_type: ssl
experiment_name: {exp_name}
resources:
  cores: 8
  memory: 64G
  walltime: '96:00:00'
  num_processes: 4
smrt2vec:
  d_model: {d_model}
  n_layers: 2
  n_head: 2
  context: 512
  p_mask: 0.15
  mask_size: 10
  total_steps: 1000000
  schedule_steps: 100000
  batch_size: 8
  optimizer: AdamW
  max_lr: 3.0e-4
  weight_decay: 0.02
  pct_start: 0.03
  grad_clip: 5.0
""")
    ev = root / 'logs' / exp_name
    ev.mkdir(parents=True, exist_ok=True)
    (ev / 'hparams.yaml').write_text('x: 1\n')
    outside = []
    for i, (job, host, epoch, ending) in enumerate(attempts):
        lines = [f'SSL dataset: 1000 reads from /tmp/{job}/x.memmap', 'Model parameters: 1,234', 'Steps per epoch: 31',
                 '[00:00:01] ep 1 step 100/1000000 (100/31) | loss=1.0 lr=1e-6 7.00 it/s grad=0.1',
                 '[00:00:02] ep 1 step 200/1000000 (200/31) | loss=1.0 lr=1e-6 9.00 it/s grad=0.1',
                 '[00:00:03] ep 1 step 300/1000000 (300/31) | loss=1.0 lr=1e-6 8.00 it/s grad=0.1']
        if ending is None:
            lines.append('Saved final encoder+decoder checkpoint to x')
        elif ending != 'died':
            lines.append(f'[x] error: *** JOB {job} ON {host} CANCELLED AT 2026-05-11T15:48:04 DUE TO {ending} ***')
        log = d / f'attempt{i + 1}.stdout'
        if external and i == len(attempts) - 1:
            log = root / 'gwf_logs' / f'{name}.stdout'
            log.parent.mkdir(exist_ok=True)
            outside.append(log)
        log.write_text('\n'.join(lines) + '\n')
        event = ev / f'events.out.tfevents.{epoch}.{host}.1.0'
        event.write_bytes(b'')
        os.utime(event, (epoch + HOUR // 2, epoch + HOUR // 2))
    t_start = attempts[0][2]
    for i, s in enumerate(steps):
        p = d / 'checkpoints' / f'step_{s}.pt'
        torch.save({'encoder_state_dict': {'pe.pe': torch.zeros(4, d_model), 'w': torch.zeros(d_model, d_model),
                                           'b': torch.zeros(d_model)},
                    'config': {'git_hash': git_hash}}, p)
        os.utime(p, (t_start + HOUR * (i + 1), t_start + HOUR * (i + 1)))
    (d / 'checkpoints' / 'latest').mkdir()
    return d, outside


class TestSslCollect:
    def test_single_run_facts(self, tmp_path):
        d, logs = _run_dir(tmp_path, 'size_dX', 'grid_dX', [0, 10000, 20000])
        probe = _probe('dX', 'size_dX', [0, 10000, 20000], [0.60, 0.70, 0.70], [0.65, 0.72, 0.73])
        runs, curves, attempts = collect([('dX', d)], tmp_path / 'logs', probe, {'dX': logs})
        r = runs.row(0, named=True)
        assert r['arch'] == 'dX' and r['arch_idx'] == 0 and r['segment'] == 0 and r['run'] == 'size_dX'
        assert r['experiment_name'] == 'grid_dX' and r['event_dir'].endswith('logs/grid_dX')
        assert r['d_model'] == 8 and r['max_lr'] == 3e-4 and r['walltime'] == '96:00:00' and r['gpus'] == 4
        assert r['global_batch'] == 32 and r['rows_logged'] == 1000 and r['params_total'] == 1234 and r['steps_per_epoch'] == 31
        assert r['loop_it_s'] == 8.0  # median of the attempt log's rates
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
        assert attempts.height == 1 and a['job'] == 100 and a['node'] == 'gn-1001' and a['attempt'] == 0
        assert a['job_start'] == T0_ISO and a['end'] == '2026-05-11T15:48:04' and a['end_reason'] == 'TIME LIMIT'
        assert a['slurm_log'].endswith('gwf_logs/size_dX.stdout') and a['event_file'].endswith(f'events.out.tfevents.{T0}.gn-1001.1.0')
        assert encoder_facts(d / 'checkpoints' / 'step_0.pt') == {'params_encoder': 72, 'git_hash': 'abc123'}

    def test_how_an_attempt_ended(self, tmp_path):
        # a job that died without a slurm line (its log saved in the run dir), then the job that finished
        d, logs = _run_dir(tmp_path, 'size_dY', 'grid_dY', [0, 10000],
                           attempts=((100, 'gn-1001', T0, 'died'), (101, 'gn-1002', T0 + 2 * HOUR, None)))
        probe = _probe('dY', 'size_dY', [0, 10000], [0.5, 0.6], [0.5, 0.6])
        runs, curves, attempts = collect([('dY', d)], tmp_path / 'logs', probe, {'dY': logs})
        assert attempts['job'].to_list() == [100, 101] and attempts['node'].to_list() == ['gn-1001', 'gn-1002']
        assert attempts['slurm_log'][0].endswith('size_dY/attempt1.stdout')
        assert attempts['end_reason'].to_list() == ['ended without a CANCELLED line at logged step 300',
                                                    'completed (total_steps reached)']
        assert attempts['end'][0] == '2026-05-05T19:23:20'  # the last write of its event file, half an hour after T0
        assert attempts['end'][1] == '2026-05-05T20:53:20'  # the last milestone's mtime, two hours after T0
        r = runs.row(0, named=True)
        assert r['n_attempts'] == 2 and r['job_start_epoch'] == T0 + 2 * HOUR  # the surviving attempt

    def test_segments_selection_and_arch_order(self, tmp_path):
        other, other_logs = _run_dir(tmp_path, 'size_dB', 'grid_dB', [0, 10000])
        base, _ = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], external=False)
        long, long_logs = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [20000, 30000],
                                   attempts=((200, 'gn-1009', T0 + 10 * HOUR, 'TIME LIMIT'),))
        probe = pl.concat([_probe('dB', 'size_dB', [0, 10000], [0.5, 0.55], [0.5, 0.55]),
                           _probe('dA', 'size_dA', [0, 10000], [0.5, 0.6], [0.5, 0.6]),
                           _probe('dA', 'size_dA_long', [20000, 30000], [0.65, 0.62], [0.7, 0.6])])
        runs, curves, attempts = collect([('dB', other), ('dA', base), ('dA', long)], tmp_path / 'logs', probe,
                                         {'dB': other_logs, 'dA': long_logs})  # the outside logs go to the last segment
        assert runs.select('arch', 'arch_idx', 'segment').rows() == [('dB', 0, 0), ('dA', 1, 0), ('dA', 1, 1)]
        assert runs['selected'].to_list() == [True, False, True]
        long_row = runs.row(2, named=True)
        assert long_row['step0_top1'] is None and long_row['step0_auroc'] is None
        assert long_row['auto_best_step'] == 20000 and long_row['job_start_epoch'] == T0 + 10 * HOUR
        assert curves.filter(pl.col('arch') == 'dA')['step'].to_list() == [0, 10000, 20000, 30000]
        assert attempts.select('arch', 'segment', 'job').rows() == [('dB', 0, 100), ('dA', 0, 100), ('dA', 1, 200)]

    def test_selection_can_fall_in_the_base_segment(self, tmp_path):
        base, _ = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], external=False)
        long, _ = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [20000, 30000], external=False)
        probe = pl.concat([_probe('dA', 'size_dA', [0, 10000], [0.5, 0.9], [0.5, 0.9]),
                           _probe('dA', 'size_dA_long', [20000, 30000], [0.65, 0.62], [0.7, 0.6])])
        runs, _, _ = collect([('dA', base), ('dA', long)], tmp_path / 'logs', probe)
        assert runs['selected'].to_list() == [True, False]
        assert runs.filter(pl.col('selected')).row(0, named=True)['auto_best_step'] == 10000

    def test_assertions(self, tmp_path):
        base, _ = _run_dir(tmp_path, 'size_dA', 'grid_dA', [0, 10000], external=False)
        shared, _ = _run_dir(tmp_path, 'size_dA_long', 'grid_dA_long', [10000, 20000], external=False)
        probe = pl.concat([_probe('dA', 'size_dA', [0, 10000], [0.5, 0.6], [0.5, 0.6]),
                           _probe('dA', 'size_dA_long', [10000, 20000], [0.5, 0.6], [0.5, 0.6])])
        with pytest.raises(AssertionError, match='share a probe step'):
            collect([('dA', base), ('dA', shared)], tmp_path / 'logs', probe)
        short, _ = _run_dir(tmp_path, 'size_dS', 'grid_dS', [0, 10000, 20000], external=False)
        with pytest.raises(AssertionError, match='probe steps differ'):
            read_run('dS', 0, 0, short, tmp_path / 'logs', _probe('dS', 'size_dS', [0, 10000], [0.5, 0.6], [0.5, 0.6]))
        wrong_host, _ = _run_dir(tmp_path, 'size_dH', 'grid_dH', [0, 10000], external=False,
                                 attempts=((300, 'gn-1001', T0, 'TIME LIMIT'),))
        probe_h = _probe('dH', 'size_dH', [0, 10000], [0.5, 0.6], [0.5, 0.6])
        (tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0}.gn-1001.1.0').rename(
            tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0}.gn-1002.1.0')
        with pytest.raises(AssertionError, match='log/event mismatch'):
            read_run('dH', 0, 0, wrong_host, tmp_path / 'logs', probe_h)
        (tmp_path / 'logs/grid_dH' / f'events.out.tfevents.{T0 + 5}.gn-1003.1.0').write_bytes(b'')
        with pytest.raises(AssertionError, match='event files vs'):
            read_run('dH', 0, 0, wrong_host, tmp_path / 'logs', probe_h)
        no_log, logs = _run_dir(tmp_path, 'size_dN', 'grid_dN', [0, 10000])
        with pytest.raises(AssertionError, match='no attempt log'):
            read_run('dN', 0, 0, no_log, tmp_path / 'logs', _probe('dN', 'size_dN', [0, 10000], [0.5, 0.6], [0.5, 0.6]))

    def test_no_runs_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            collect([], tmp_path / 'logs', _probe('dX', 'x', [0], [0.5], [0.5]))
