"""The tables a run writes: one schema per table and one writer.

Every row carries IDENTITY, so one table read over every run folder is a frame that needs no join,
and `partition` is the key of partitions.parquet:

    pl.scan_parquet(tables.GLOB.format(table='result'))
"""
import os

import polars as pl

from smrt_foundation import config

IDENTITY = ('experiment', 'benchmark', 'arch', 'init', 'recipe', 'rung', 'rung_labels', 'labels_spent',
            'rep', 'partition', 'seed')

_IDENTITY = {'experiment': pl.String, 'benchmark': pl.String, 'arch': pl.String, 'init': pl.String,
             'recipe': pl.String, 'rung': pl.String, 'rung_labels': pl.Int64, 'labels_spent': pl.Int64,
             'rep': pl.Int64, 'partition': pl.String, 'seed': pl.Int64}
_RUN = {**_IDENTITY,
        'milestone_rule': pl.String, 'milestone_step': pl.Int64,           # null without an encoder
        'head_lr': pl.Float64, 'encoder_lr': pl.Float64, 'weight_decay': pl.Float64, 'batch_size': pl.Int64,
        'total_steps': pl.Int64, 'n_evals': pl.Int64, 'selected_step': pl.Int64,
        'sel_auroc_selected': pl.Float64, 'sel_auroc_last': pl.Float64,
        'n_params': pl.Int64, 'wall_seconds': pl.Float64, 'device': pl.String,
        'git_hash': pl.String, 'git_dirty': pl.Boolean}

SCHEMAS = {
    # one row per evaluation and nested budget of the selection half
    'records': {**_IDENTITY,
                'eval_point': pl.Int64, 'step': pl.Int64, 'epochs': pl.Float64, 'train_loss': pl.Float64,
                'budget_rows': pl.Int64, 'n_pos': pl.Int64, 'n_neg': pl.Int64, 'is_full_budget': pl.Boolean,
                'sel_loss': pl.Float64, 'sel_auroc': pl.Float64, 'sel_auprc': pl.Float64, 'sel_accuracy': pl.Float64},
    # one row per run
    'run': _RUN,
    # one row per state scored on the val3 endpoint
    'result': {**_RUN,
               'rule': pl.String, 'step': pl.Int64, 'split': pl.String, 'subset': pl.String,
               'n_rows': pl.Int64, 'n_pos': pl.Int64, 'prevalence': pl.Float64,
               'auroc': pl.Float64, 'auprc': pl.Float64, 'accuracy': pl.Float64, 'loss': pl.Float64},
    # one row per candidate milestone of the budgeted probe
    'probe': {**_IDENTITY,
              'step': pl.Int64, 'auroc': pl.Float64, 'n_train_rows': pl.Int64, 'n_select_rows': pl.Int64,
              'chosen': pl.Boolean},
}

GLOB = config.RUN_ROOT + '/**/{table}.parquet'


def write(path, rows, table):
    """Write `rows` (dicts) as one table of a run: cast to SCHEMAS[table] in its column order, refuse a
    missing or an extra column, and let the file appear only complete."""
    schema = SCHEMAS[table]
    for row in rows:
        if set(row) != set(schema):
            raise ValueError(f'{table}: missing columns {sorted(set(schema) - set(row))}, '
                             f'extra columns {sorted(set(row) - set(schema))}')
    frame = pl.DataFrame([{column: row[column] for column in schema} for row in rows], schema=schema)
    frame.write_parquet(f'{path}.tmp')
    os.replace(f'{path}.tmp', path)
