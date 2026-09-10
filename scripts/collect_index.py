"""Write data/02_analysis/INDEX.md, the index of the analysis interface: one row
per collected parquet with the gwf target that produces it, what it holds, its
row count, its columns and when it was last written.

    python -m scripts.collect_index \
        --parquet ft_collect=data/02_analysis/ft_metrics.parquet \
        --parquet collect_finetune_example=data/02_analysis/finetune_example_runs.parquet \
        --parquet collect_finetune_example=data/02_analysis/finetune_example_curves.parquet \
        --out data/02_analysis/INDEX.md

The `collect_all` gwf target runs this after every collector, so
`gwf run collect_all` brings every parquet under data/02_analysis/ up to date
(chaining whatever runs an in-flight arm still owes) and the index beside them
says what each one is without opening workflow.py or a job spec. The
manuscript's own terminal target, `report`, stays bound to the parquets the
figures actually read. Purpose text lives in PURPOSES, keyed by the parquet's
name pattern; a name no pattern matches is listed as unregistered so the gap
is visible rather than silent.
"""

import argparse
import datetime as dt
import os
import re
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
PURPOSES = [  # (regex on the file name, purpose; {exp} = the first group)
    (r'^ft_metrics\.parquet$',
     'held-out val3 metrics of every fine-tune run (fteval rows): one row per experiment x init x arch x size x rep; the 5mC endpoint (AUROC) and its aurocsel siblings'),
    (r'^pred_metrics\.parquet$',
     'endpoint metrics of every prediction dump (AUPR / AUROC at the dump prevalence, `natural` flag): one row per dump; the m6A endpoint'),
    (r'^ssl_runs\.parquet$',
     'one row per ssl_58 pretraining run dir: config, slurm-log facts, milestone and probe summary, `selected` segment, encoder parameters and git hash of the auto_best checkpoint'),
    (r'^ssl_probe_curves\.parquet$',
     'one row per pretraining milestone: val1 probe top-1 / AUROC and the checkpoint mtime'),
    (r'^ssl_attempts\.parquet$',
     'one row per pretraining slurm job: node, start (event file), end and reason (CANCELLED line)'),
    (r'^datasets\.parquet$',
     'dataset facts in long format (dataset, item, JSON value, dtype, source): BAM headers, memmap schema files, shard row counts, zarr shapes, m6A fiber partition'),
    (r'^(.+)_runs\.parquet$',
     'one row per run of {exp}: val2 trajectory metrics (amp, flips, max_drop, drawdown), best and accuracy-selected val2 numbers, budget flags, provenance'),
    (r'^(.+)_curves\.parquet$',
     'every val2 eval point of every run of {exp} (step, losses, AUROC, AUPRC, accuracy) with init / arch / size / rep'),
]


def purpose(name):
    for pattern, text in PURPOSES:
        m = re.match(pattern, name)
        if m:
            return text.format(exp=m.group(1)) if m.groups() else text
    return 'unregistered: add a PURPOSES entry in scripts/collect_index.py'


def describe(target, path):
    """One index row for a parquet: name, target, rows, columns, written, purpose."""
    lf = pl.scan_parquet(path)
    return {'parquet': Path(path).name, 'target': target,
            'rows': int(lf.select(pl.len()).collect().item()),
            'columns': lf.collect_schema().names(),
            'written': dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec='minutes'),
            'purpose': purpose(Path(path).name)}


def build_index(parquets):
    """parquets: [(target, path)] -> markdown text."""
    rows = [describe(t, p) for t, p in parquets]
    lines = ['# Analysis interface (data/02_analysis)', '',
             f'Written by `gwf run collect_all` (scripts/collect_index.py) {dt.datetime.now().isoformat(timespec="minutes")}. '
             'One parquet per collector, read at these fixed paths; figures and tables never read a run directory '
             '(docs/adding_experiments.md, Analysis targets and Report).', '',
             '| parquet | target | rows | written | purpose |', '|---|---|---|---|---|']
    lines += [f"| {r['parquet']} | {r['target']} | {r['rows']:,} | {r['written']} | {r['purpose']} |" for r in rows]
    lines += ['', '## Columns', ''] + [f"- {r['parquet']}: {', '.join(r['columns'])}" for r in rows]
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Index the collected parquets under data/02_analysis.')
    ap.add_argument('--parquet', action='append', required=True, metavar='TARGET=PATH',
                    help='producing gwf target and the parquet it writes (repeatable)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    pairs = []
    for spec in args.parquet:
        if '=' not in spec:
            sys.exit(f'--parquet expects TARGET=PATH, got {spec!r}')
        target, p = spec.split('=', 1)
        if not os.path.exists(p):
            sys.exit(f'{target}: {p} does not exist')
        pairs.append((target, p))
    text = build_index(pairs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Path(args.out).write_text(text)
    print(f'{len(pairs)} parquets -> {args.out}')
    print('\n'.join(l for l in text.splitlines() if l.startswith('| ') and not l.startswith('| parquet')))


if __name__ == '__main__':
    main()
