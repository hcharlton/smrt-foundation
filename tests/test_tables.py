"""The writer and the schemas of smrt_foundation/tables.py: every table of a run starts with the run's
identity, is cast to one schema, and reads back over every run folder as one frame."""
import os

import numpy as np
import polars as pl
import pytest

from smrt_foundation import config, tables

IDENTITY = {'experiment': 'cpg_finetune', 'benchmark': 'cpg', 'arch': 'd128_L4', 'init': 'random', 'recipe': 'stable',
            'rung': '1k', 'rung_labels': 1_000, 'labels_spent': 1_000, 'rep': 7, 'partition': 'cpg/n1k/r07', 'seed': 49}
RUN = {**IDENTITY, 'milestone_rule': 'none', 'milestone_step': None, 'head_lr': 3e-3, 'encoder_lr': 3e-5,
       'weight_decay': 0.02, 'batch_size': 500, 'total_steps': 100, 'n_evals': 31, 'selected_step': 40,
       'sel_auroc_selected': 0.7, 'sel_auroc_last': 0.69, 'n_params': 10, 'wall_seconds': 1.5, 'device': 'cpu',
       'git_hash': 'abc', 'git_dirty': False}


def test_schemas_start_with_the_identity():
    assert set(tables.SCHEMAS) == {'records', 'run', 'result', 'probe'}
    for table, schema in tables.SCHEMAS.items():
        assert tuple(schema)[:len(tables.IDENTITY)] == tables.IDENTITY, table
    run = tuple(tables.SCHEMAS['run'])
    assert tuple(tables.SCHEMAS['result'])[:len(run)] == run               # a result row is its run row, then the score


def test_write_casts_to_the_schema(tmp_path):
    path = tmp_path / 'run.parquet'
    shuffled = dict(reversed(list({**RUN, 'rep': np.int32(7), 'total_steps': np.int64(100), 'wall_seconds': 2}.items())))
    tables.write(path, [shuffled], 'run')
    frame = pl.read_parquet(path)
    assert dict(frame.schema) == tables.SCHEMAS['run'] and frame.columns == list(tables.SCHEMAS['run'])
    assert frame['milestone_step'].dtype == pl.Int64 and frame['milestone_step'].null_count() == 1     # all null, still an integer
    assert frame['wall_seconds'][0] == 2.0 and frame['partition'][0] == 'cpg/n1k/r07'
    assert os.listdir(tmp_path) == ['run.parquet']                         # the .tmp file was renamed


def test_write_refuses_a_missing_or_an_extra_column(tmp_path):
    missing = {k: v for k, v in RUN.items() if k != 'git_dirty'}
    with pytest.raises(ValueError, match='git_dirty'):
        tables.write(tmp_path / 'run.parquet', [missing], 'run')
    with pytest.raises(ValueError, match='surplus'):
        tables.write(tmp_path / 'run.parquet', [{**RUN, 'surplus': 1}], 'run')
    assert os.listdir(tmp_path) == []


def test_one_glob_reads_runs_at_two_depths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arm = f'{config.RUN_ROOT}/cpg_finetune/d128_L4/random/n1k/r07'
    cell = f'{config.RUN_ROOT}/cpg_scratch_search/d128_L4/random/n1k/r25/lr3em5_wd0_bs64'
    for folder, step in ((arm, None), (cell, 10_000)):
        os.makedirs(folder)
        tables.write(f'{folder}/run.parquet', [{**RUN, 'experiment': folder.split('/')[2], 'milestone_step': step}], 'run')
    frame = pl.scan_parquet(tables.GLOB.format(table='run')).collect()
    assert frame.height == 2 and dict(frame.schema) == tables.SCHEMAS['run']
    assert sorted(frame['experiment']) == ['cpg_finetune', 'cpg_scratch_search']
    assert frame['milestone_step'].dtype == pl.Int64 and frame['milestone_step'].null_count() == 1
