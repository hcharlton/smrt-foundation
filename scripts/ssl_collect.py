"""Collect the pretraining runs into three flat parquets: one row per run
directory (config, job-log facts, milestone and probe summary, the best-probe
milestone's encoder facts), one row per milestone (probe values and checkpoint
mtime) and one row per slurm job attempt (node, start, end, reason).

    python -m scripts.ssl_collect \
        --run d768_L8=scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8 \
        --log d768_L8=.gwf/logs/ssl_64_size_d768_L8.stdout \
        --probe-curves data/02_analysis/ssl64_probe_curves.parquet \
        --logs training_logs/ssl \
        --out-runs data/02_analysis/ssl_runs.parquet \
        --out-curves data/02_analysis/ssl_probe_curves.parquet \
        --out-attempts data/02_analysis/ssl_attempts.parquet

The raw reads behind the pretraining tables happen once here, and the
renderers read the parquets at fixed paths. Every value comes from the run's
own artifacts:

  config.yaml                 architecture, masking, optimizer, schedule, batch,
                              walltime, experiment_name
  the attempt logs            dataset rows, parameter count, steps per epoch,
                              logged it/s, the job id (the staging directory
                              /tmp/<jobid>/), how the attempt ended. One log per
                              slurm job, in time order: <run dir>/attempt<N>.stdout
                              (a log saved by hand before a resubmission
                              overwrote it), then the --log files of the arch
                              (the job's stdout under .gwf/logs)
  <logs>/<experiment_name>/events.out.tfevents.<epoch>.<host>.*
                              job start time and node per attempt
  checkpoints/step_<N>.pt     wall clock per milestone (file mtime); the
                              best-probe milestone's encoder parameter count
                              (positional-encoding buffer excluded) and git hash
  --probe-curves              the in-training probe per milestone (500k CpG
                              windows, train / val1), collected from the event
                              files by scripts/ssl_curves_collect.py; auto_best
                              = first argmax of probe_top1, no smoothing, the
                              step data/02_analysis/encoder_oracle.json names

Repeating `--run ARCH=DIR` for one arch lists its segments in training order.
`selected` marks the segment holding the arch's auto_best milestone over the
union of its segments; a segment's own auto_best_* columns are its within-run
argmax. An attempt ends with the slurm CANCELLED line when its log has one,
as completed when the log reports the final checkpoint, and otherwise at the
last write of its event file, with the last logged step in the reason.
Mismatches are assertions, never silent skips: one probe row per milestone,
one event file per attempt log, no step shared between segments. Timestamps
are formatted in Europe/Copenhagen without an offset.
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
JOB_RE = re.compile(r'reads from /tmp/(\d+)/')
LOGGED_STEP = re.compile(r' step (\d+)/')
FINAL = 'Saved final encoder+decoder checkpoint'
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


def read_run(arch, arch_idx, segment, run_dir, logs_root, probe_curves, extra_logs=()):
    """One run directory -> (run row, milestone rows, attempt rows). `probe_curves` is the frame
    of the in-training probe (arch, run, step, probe_top1, probe_auroc); `extra_logs` are the
    attempt logs kept outside the run directory, in time order after its attempt<N>.stdout."""
    d = Path(run_dir)
    cfg = yaml.safe_load((d / 'config.yaml').read_text())
    s2v, res = cfg['smrt2vec'], cfg['resources']
    exp_name = cfg['experiment_name']
    logs = sorted(d.glob('attempt*.stdout'), key=lambda p: int(re.sub(r'\D', '', p.stem))) + [Path(p) for p in extra_logs]
    assert logs, f'{d}: no attempt log (attempt<N>.stdout in the run dir or --log)'
    texts = [p.read_text(errors='replace') for p in logs]
    text = '\n'.join(texts)
    rows_logged = int(re.search(r'SSL dataset: (\d+) reads', text).group(1))
    params_total = int(re.search(r'Model parameters: ([\d,]+)', text).group(1).replace(',', ''))
    steps_per_epoch = int(re.search(r'Steps per epoch: (\d+)', text).group(1))
    loop_rates = [float(x) for x in re.findall(r' ([\d.]+) it/s', text)]
    assert loop_rates, f'{d}: no "it/s" lines in the attempt logs'
    milestones = sorted((int(m.group(1)), p) for p in (d / 'checkpoints').glob('step_*.pt')
                        if (m := STEP_RE.search(p.name)))
    assert milestones, f'{d}: no checkpoints/step_*.pt'
    ckpt = dict(milestones)
    mtimes = {s: p.stat().st_mtime for s, p in milestones}
    last_step = milestones[-1][0]
    event_dir = Path(logs_root) / exp_name
    events = sorted(event_dir.glob('events.out.tfevents.*'), key=lambda p: int(p.name.split('.')[3]))
    assert len(events) == len(logs), f'{d.name}: {len(events)} event files vs {len(logs)} attempt logs'
    attempts = []
    for i, (ev, log, log_text) in enumerate(zip(events, logs, texts)):  # one event file and one log per job, both in time order
        epoch, host = ev.name.split('.')[3:5]
        job = JOB_RE.search(log_text)
        assert job, f'{d.name}: no staging directory /tmp/<jobid>/ in {log.name}'
        m = CANCEL.search(log_text)
        if m:
            assert m.group(2) == host and m.group(1) == job.group(1), f'{d.name}: log/event mismatch on {log.name}'
            end, reason = m.group(3), m.group(4).strip()
        elif FINAL in log_text:
            end, reason = iso(mtimes[last_step]), 'completed (total_steps reached)'
        else:
            logged = LOGGED_STEP.findall(log_text)
            end = iso(ev.stat().st_mtime)
            reason = f'ended without a CANCELLED line at logged step {logged[-1] if logged else 0}'
        attempts.append({'arch': arch, 'arch_idx': arch_idx, 'run': d.name, 'segment': segment, 'attempt': i,
                         'job': int(job.group(1)), 'node': host, 'job_start': iso(int(epoch)),
                         'job_start_epoch': int(epoch), 'end': end, 'end_reason': reason,
                         'slurm_log': rel(log), 'event_file': rel(ev)})
    probe = probe_curves.filter((pl.col('arch') == arch) & (pl.col('run') == d.name)).sort('step')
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


def collect(run_specs, logs_root, probe_curves, attempt_logs=None):
    """run_specs: [(arch, run_dir)] in command-line order; probe_curves: the in-training probe
    frame; attempt_logs: {arch: [log path]} for the logs kept outside the run directories, which
    belong to the arch's last segment -> (runs, curves, attempts)."""
    if not run_specs:
        sys.exit('no --run ARCH=DIR given')
    attempt_logs = attempt_logs or {}
    last_segment = {arch: i for i, (arch, _) in enumerate(run_specs)}
    arch_order, next_segment = {}, {}
    run_rows, curve_rows, attempt_rows = [], [], []
    for i, (arch, run_dir) in enumerate(run_specs):
        arch_idx = arch_order.setdefault(arch, len(arch_order))
        segment = next_segment.get(arch, 0)
        next_segment[arch] = segment + 1
        extra = attempt_logs.get(arch, ()) if last_segment[arch] == i else ()
        run, curves, attempts = read_run(arch, arch_idx, segment, run_dir, logs_root, probe_curves, extra)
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
    ap = argparse.ArgumentParser(description='Collect the pretraining runs into three flat parquets.')
    ap.add_argument('--run', action='append', required=True, metavar='ARCH=DIR',
                    help='arch label and run dir; repeat an arch for its segments in training order')
    ap.add_argument('--log', action='append', default=[], metavar='ARCH=PATH',
                    help='an attempt log kept outside the run dir (the job stdout under .gwf/logs); repeat in time order')
    ap.add_argument('--probe-curves', required=True,
                    help='the in-training probe parquet of scripts/ssl_curves_collect.py (arch, run, step, probe_top1, probe_auroc)')
    ap.add_argument('--logs', default='training_logs/ssl',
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
    attempt_logs = {}
    for spec in args.log:
        if '=' not in spec:
            sys.exit(f'--log expects ARCH=PATH, got {spec!r}')
        arch, p = spec.split('=', 1)
        attempt_logs.setdefault(arch, []).append(Path(p))
    unknown = sorted(set(attempt_logs) - {arch for arch, _ in specs})
    if unknown:
        sys.exit(f'--log names an arch without a --run: {unknown}')
    runs, curves, attempts = collect(specs, Path(args.logs), pl.read_parquet(args.probe_curves), attempt_logs)
    for df, out in ((runs, args.out_runs), (curves, args.out_curves), (attempts, args.out_attempts)):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        df.write_parquet(out)
    print(f'{runs.height} runs, {curves.height} milestones, {attempts.height} attempts -> '
          f'{args.out_runs}, {args.out_curves}, {args.out_attempts}')
    print(runs.select('arch', 'run', 'segment', 'selected', 'auto_best_step', 'auto_best_top1',
                      'n_milestones', 'n_attempts', 'params_encoder', 'git_hash'))


if __name__ == '__main__':
    main()
