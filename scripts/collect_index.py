"""Write data/02_analysis/INDEX.md, the index of the analysis interface: one row
per collected parquet with the gwf target that produces it, what it holds, its
row count, its columns and when it was last written.

    python -m scripts.collect_index \
        --parquet ft_collect=data/02_analysis/ft_results.parquet \
        --parquet ft_collect=data/02_analysis/ft_runs.parquet \
        --parquet partitions=data/02_analysis/partitions.parquet \
        --out data/02_analysis/INDEX.md

The `collect_all` gwf target runs this after every collector, so
`gwf run collect_all` brings every parquet under data/02_analysis/ up to date
(chaining whatever runs are still owed) and the index beside them
says what each one is without opening workflow.py or a job spec. The
manuscript's own terminal target, `report`, stays bound to the parquets the
figures actually read. Purpose text lives in PURPOSES, keyed by the parquet's
name; a name no pattern matches is listed as unregistered so the gap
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
PURPOSES = [  # (regex on the file name, purpose)
    (r'^ft_results\.parquet$',
     'the endpoint of every fine-tuning run: one row per run and scored state (selected, last) on the fixed val3 subset, with the run identity and its partition'),
    (r'^ft_runs\.parquet$',
     'one row per fine-tuning run: identity, partition, the milestone it loaded, recipe, steps, selected step, selection-half AUROC, wall time, git hash'),
    (r'^ft_records\.parquet$',
     'every evaluation of every fine-tuning run on its selection half: one row per evaluation and nested budget (loss, AUROC, AUPRC, accuracy)'),
    (r'^ft_probe\.parquet$',
     'the budgeted milestone probe of every run with the ssl init: one row per candidate milestone (selection-half AUROC, chosen flag)'),
    (r'^partitions\.parquet$',
     'the label blocks of every run: one row per partition, half (train, select) and class, with root, offset, stride and length in the train pool'),
    (r'^endpoints\.parquet$',
     'the val3 subset every run is scored on: one row per benchmark and class, with root, offset, stride and length'),
    (r'^scratch_winners\.parquet$',
     'the from-scratch recipe search: one row per width, rung and recipe with the selected AUROC of each search replicate, their mean and the winner flag'),
    (r'^ssl_runs\.parquet$',
     'one row per pretraining run dir: config, job-log facts, milestone and in-training probe summary, encoder parameters and git hash of the best-probe milestone'),
    (r'^ssl_probe_curves\.parquet$',
     'one row per pretraining milestone: in-training probe top-1 / AUROC and the checkpoint mtime'),
    (r'^ssl_attempts\.parquet$',
     'one row per pretraining slurm job: node, start (event file), end and reason'),
    (r'^ssl_loss_curves\.parquet$',
     'the pretraining loss of every run, one row per 1,000-step bucket'),
    (r'^ssl_loss_milestones\.parquet$',
     'the pretraining loss of every run, one row per complete 10,000-step milestone window'),
    (r'^ssl64_probe_curves\.parquet$',
     'the in-training probe of the pretraining runs from their event files: one row per probe evaluation (top-1, AUROC); the oracle milestone is its first maximum'),
    (r'^datasets\.parquet$',
     'dataset facts in long format (dataset, item, JSON value, dtype, source): BAM headers, memmap schema files, shard row counts, zarr shapes, the staged pretraining subset, m6A fiber partition'),
]


def purpose(name):
    for pattern, text in PURPOSES:
        if re.match(pattern, name):
            return text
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
