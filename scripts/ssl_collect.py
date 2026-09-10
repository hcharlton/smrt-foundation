"""Collect the ssl_58 pretraining runs behind the manuscript into three flat
parquets: one row per run directory (config, slurm-log facts, milestone and
probe summary, the auto_best checkpoint's encoder facts), one row per
milestone (probe values and checkpoint mtime) and one row per slurm job
attempt (node, start, end, reason).

    python -m scripts.ssl_collect \
        --run d768_L8=scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long \
        --run d1024_L8=scripts/experiments/ssl_58_autoencoder_grid/size_d1024_L8 \
        --run d1024_L8=scripts/experiments/ssl_58_autoencoder_grid/size_d1024_L8_long \
        --logs archive/training_logs/ssl \
        --out-runs data/02_analysis/ssl_runs.parquet \
        --out-curves data/02_analysis/ssl_probe_curves.parquet \
        --out-attempts data/02_analysis/ssl_attempts.parquet

The pretraining twin of scripts/ft_collect.py: the raw reads that
report/pretraining_runs used to do itself (and that ST3-ST5 and Fig 3b then
copied from its csv) happen once here, and the renderers read the parquets at
fixed paths. Every value comes from the run's own artifacts:

  config.yaml                 architecture, masking, optimizer, schedule, batch,
                              walltime, experiment_name
  <jobid>.out                 dataset rows, parameter count, steps per epoch,
                              logged it/s, the CANCELLED line (node, reason, time)
  <logs>/<experiment_name>/events.out.tfevents.<epoch>.<host>.*
                              job start time and node per attempt
  checkpoints/step_<N>.pt     wall clock per milestone (file mtime); the
                              auto_best checkpoint's encoder parameter count
                              (positional-encoding buffer excluded) and git hash
  probe_history_val1.csv      the val1 probe per milestone; auto_best = first
                              argmax of probe_top1 (scripts/utils/
                              select_best_ssl_checkpoint.py, no smoothing)

Repeating `--run ARCH=DIR` for one arch lists its segments in training order
(d1024 = the 1M-step base run, then the min-LR continuation). `selected`
marks the segment holding the arch's auto_best checkpoint over the union of
its probe histories; a segment's own auto_best_* columns are its within-run
argmax. reprobe_*.out logs are ignored (they carry their own it/s and
CANCELLED lines). Mismatches are assertions, never silent skips: one probe
row per milestone, one event file per slurm log, no step shared between
segments. Timestamps are formatted in Europe/Copenhagen without an offset.
"""

import argparse
import datetime as dt
import os
import re
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo('Europe/Copenhagen')
PE_BUFFER = 'pe.pe'  # the sinusoidal positional-encoding buffer stored in encoder_state_dict
CANCEL = re.compile(r'JOB (\d+) ON (\S+) CANCELLED AT (\S+) DUE (?:TO|to) (.+?) \*\*\*')
STEP_RE = re.compile(r'step_(\d+)\.pt$')
CONFIG_FIELDS = ('d_model', 'n_layers', 'n_head', 'context', 'p_mask', 'mask_size', 'optimizer',
                 'max_lr', 'weight_decay', 'grad_clip', 'pct_start', 'schedule_steps', 'total_steps',
                 'batch_size')
INT_COLS = ('d_model', 'n_layers', 'n_head', 'context', 'mask_size', 'schedule_steps', 'total_steps', 'batch_size')
FLOAT_COLS = ('p_mask', 'max_lr', 'weight_decay', 'grad_clip', 'pct_start', 'loop_it_s',
              'last_milestone_mtime', 'auto_best_top1', 'auto_best_auroc', 'best_auroc',
              'step0_top1', 'step0_auroc')


def rel(p):
    """Repo-relative path string, symlinks kept as given (the raw BAMs are links
    into DerivedData); absolute when the path is outside the repo."""
    for q in (Path(os.path.abspath(p)), Path(p).resolve()):
        try:
            return str(q.relative_to(ROOT))
        except ValueError:
            continue
    return os.path.abspath(p)


def iso(epoch):
    return dt.datetime.fromtimestamp(epoch, TZ).replace(tzinfo=None).isoformat(timespec='seconds')


def encoder_facts(ckpt_path):
    """Parameter count of the encoder state dict (PE buffer excluded) and the git hash it was saved with."""
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ck['encoder_state_dict']
    return {'params_encoder': int(sum(v.numel() for k, v in sd.items() if k != PE_BUFFER)),
            'git_hash': ck['config'].get('git_hash')}


def read_run(arch, arch_idx, segment, run_dir, logs_root):
    """One run directory -> (run row, milestone rows, attempt rows)."""
    d = Path(run_dir)
    cfg = yaml.safe_load((d / 'config.yaml').read_text())
    s2v, res = cfg['smrt2vec'], cfg['resources']
    exp_name = cfg['experiment_name']
    logs = sorted(d.glob('[0-9]*.out'), key=lambda p: int(p.stem))
    assert logs, f'{d}: no <jobid>.out slurm log'
    text = '\n'.join(p.read_text(errors='replace') for p in logs)
    rows_logged = int(re.search(r'SSL dataset: (\d+) reads', text).group(1))
    params_total = int(re.search(r'Model parameters: ([\d,]+)', text).group(1).replace(',', ''))
    steps_per_epoch = int(re.search(r'Steps per epoch: (\d+)', text).group(1))
    loop_rates = [float(x) for x in re.findall(r' ([\d.]+) it/s', text)]
    assert loop_rates, f'{d}: no "it/s" lines in the slurm logs'
    milestones = sorted((int(m.group(1)), p) for p in (d / 'checkpoints').glob('step_*.pt')
                        if (m := STEP_RE.search(p.name)))
    assert milestones, f'{d}: no checkpoints/step_*.pt'
    ckpt = dict(milestones)
    mtimes = {s: p.stat().st_mtime for s, p in milestones}
    last_step = milestones[-1][0]
    event_dir = Path(logs_root) / exp_name
    events = sorted(event_dir.glob('events.out.tfevents.*'), key=lambda p: int(p.name.split('.')[3]))
    assert len(events) == len(logs), f'{d.name}: {len(events)} event files vs {len(logs)} slurm logs'
    attempts = []
    for i, (ev, log) in enumerate(zip(events, logs)):  # one event file and one slurm log per job, both in time order
        epoch, host = ev.name.split('.')[3:5]
        m = CANCEL.search(log.read_text(errors='replace'))
        if m:
            assert m.group(2) == host and int(m.group(1)) == int(log.stem), f'{d.name}: log/event mismatch on {log.name}'
        attempts.append({'arch': arch, 'arch_idx': arch_idx, 'run': d.name, 'segment': segment, 'attempt': i,
                         'job': int(log.stem), 'node': host, 'job_start': iso(int(epoch)),
                         'job_start_epoch': int(epoch),
                         'end': m.group(3) if m else iso(mtimes[last_step]),
                         'end_reason': m.group(4).strip() if m else 'completed (total_steps reached)',
                         'slurm_log': rel(log), 'event_file': rel(ev)})
    probe = pl.read_csv(d / 'probe_history_val1.csv').sort('step')
    assert set(probe['step'].to_list()) == set(mtimes), f'{d.name}: probe steps differ from milestone steps'
    curves = [{'arch': arch, 'arch_idx': arch_idx, 'run': d.name, 'segment': segment, 'step': int(r['step']),
               'probe_top1': float(r['probe_top1']), 'probe_auroc': float(r['probe_auroc']),
               'ckpt_mtime': mtimes[int(r['step'])], 'ckpt_path': rel(ckpt[int(r['step'])])}
              for r in probe.iter_rows(named=True)]
    best = probe.row(probe['probe_top1'].arg_max(), named=True)  # first max = the auto_best rule
    best_auroc = probe.row(probe['probe_auroc'].arg_max(), named=True)
    step0 = probe.filter(pl.col('step') == 0)
    gpus = int(str(res['gres']).split(':')[-1]) if res.get('gres') else int(res['num_processes'])
    run = {'arch': arch, 'arch_idx': arch_idx, 'run': d.name, 'segment': segment, 'run_dir': rel(d),
           'event_dir': rel(event_dir), 'experiment_name': exp_name,
           **{k: s2v.get(k) for k in CONFIG_FIELDS},  # older configs lack schedule_steps
           'num_processes': int(res['num_processes']), 'gpus': gpus, 'walltime': str(res['walltime']),
           'global_batch': int(s2v['batch_size']) * int(res['num_processes']),
           'rows_logged': rows_logged, 'params_total': params_total, 'steps_per_epoch': steps_per_epoch,
           'loop_it_s': statistics.median(loop_rates),
           'n_attempts': len(attempts), 'job_start_epoch': attempts[-1]['job_start_epoch'],
           'job_start': attempts[-1]['job_start'],
           'n_milestones': len(milestones), 'first_step': milestones[0][0], 'last_step': last_step,
           'last_milestone_mtime': mtimes[last_step],
           'n_probe_rows': probe.height, 'auto_best_step': int(best['step']),
           'auto_best_top1': float(best['probe_top1']), 'auto_best_auroc': float(best['probe_auroc']),
           'best_auroc': float(best_auroc['probe_auroc']), 'best_auroc_step': int(best_auroc['step']),
           'step0_top1': float(step0['probe_top1'][0]) if step0.height else None,
           'step0_auroc': float(step0['probe_auroc'][0]) if step0.height else None,
           'sel_ckpt': rel(ckpt[int(best['step'])]), **encoder_facts(ckpt[int(best['step'])])}
    return run, curves, attempts


def select(runs, curves):
    """Mark per arch the run holding the auto_best checkpoint of the union of its
    segments' probe histories (first argmax of probe_top1 in step order)."""
    picks = []
    for arch in runs['arch'].unique(maintain_order=True):
        c = curves.filter(pl.col('arch') == arch).sort('step')
        assert c['step'].n_unique() == c.height, f'{arch}: segments share a probe step'
        best = c.row(c['probe_top1'].arg_max(), named=True)
        picks.append({'arch': arch, 'run': best['run'], 'selected_step': best['step']})
    picks = pl.DataFrame(picks, schema={'arch': pl.Utf8, 'run': pl.Utf8, 'selected_step': pl.Int64})
    runs = runs.join(picks, on=['arch', 'run'], how='left').with_columns(
        pl.col('selected_step').is_not_null().alias('selected'))
    for r in runs.filter(pl.col('selected')).iter_rows(named=True):
        assert r['auto_best_step'] == r['selected_step'], f"{r['run']}: within-run argmax differs from the union's"
    return runs.drop('selected_step')


def collect(run_specs, logs_root):
    """run_specs: [(arch, run_dir)] in command-line order -> (runs, curves, attempts)."""
    if not run_specs:
        sys.exit('no --run ARCH=DIR given')
    arch_order, next_segment = {}, {}
    run_rows, curve_rows, attempt_rows = [], [], []
    for arch, run_dir in run_specs:
        arch_idx = arch_order.setdefault(arch, len(arch_order))
        segment = next_segment.get(arch, 0)
        next_segment[arch] = segment + 1
        run, curves, attempts = read_run(arch, arch_idx, segment, run_dir, logs_root)
        run_rows.append(run)
        curve_rows += curves
        attempt_rows += attempts
    runs = pl.DataFrame(run_rows, infer_schema_length=None).with_columns(
        [pl.col(c).cast(pl.Float64) for c in FLOAT_COLS] + [pl.col(c).cast(pl.Int64) for c in INT_COLS]
        + [pl.col('git_hash').cast(pl.Utf8)])
    curves = pl.DataFrame(curve_rows, infer_schema_length=None).sort('arch_idx', 'segment', 'step')
    attempts = pl.DataFrame(attempt_rows, infer_schema_length=None).sort('arch_idx', 'segment', 'attempt')
    runs = select(runs, curves).sort('arch_idx', 'segment')
    return runs, curves, attempts


def main():
    ap = argparse.ArgumentParser(description='Collect ssl_58 pretraining runs into three flat parquets.')
    ap.add_argument('--run', action='append', required=True, metavar='ARCH=DIR',
                    help='arch label and run dir; repeat an arch for its segments in training order')
    ap.add_argument('--logs', default='archive/training_logs/ssl',
                    help='TensorBoard root holding <experiment_name>/events.out.tfevents.*')
    ap.add_argument('--out-runs', required=True, help='one row per run dir')
    ap.add_argument('--out-curves', required=True, help='one row per milestone')
    ap.add_argument('--out-attempts', required=True, help='one row per slurm job')
    args = ap.parse_args()
    specs = []
    for spec in args.run:
        if '=' not in spec:
            sys.exit(f'--run expects ARCH=DIR, got {spec!r}')
        arch, d = spec.split('=', 1)
        specs.append((arch, Path(d)))
    runs, curves, attempts = collect(specs, Path(args.logs))
    for df, out in ((runs, args.out_runs), (curves, args.out_curves), (attempts, args.out_attempts)):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        df.write_parquet(out)
    print(f'{runs.height} runs, {curves.height} milestones, {attempts.height} attempts -> '
          f'{args.out_runs}, {args.out_curves}, {args.out_attempts}')
    print(runs.select('arch', 'run', 'segment', 'selected', 'auto_best_step', 'auto_best_top1',
                      'n_milestones', 'n_attempts', 'params_encoder', 'git_hash'))


if __name__ == '__main__':
    main()
