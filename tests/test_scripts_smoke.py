"""The scripts of the fine-tuning layer run as subprocesses in DAG order, in a temporary directory, on a
registry of the real shape cut down to one 32-wide architecture, two rungs and a two-recipe search:
partitions, encoder_oracle, every run, scratch_winners, the confirmation run, collect, score.

A subprocess sees the small registry through `install()` below, called before the script's module is
run; the scripts themselves take no hook for it."""
import ast
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch

from smrt_foundation import config, tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CEILINGS = {'collect': 15, 'scratch_winners': 30, 'partitions': 30, 'encoder_oracle': 25, 'finetune': 40, 'score': 40}
FLAT = ('collect', 'scratch_winners', 'partitions', 'encoder_oracle')


def registry():
    """(arch, grid, experiments): the names of the real registry, relative paths, a few steps per run."""
    arch = config.Arch('d32_L2', 32, 2, 2, encoder_dir='encoder', last_step=30_000)
    benchmark = config.Benchmark('cpg', 'store/pos', 'store/neg', 'balanced_1m', 'auroc', 3, 3, endpoint_rows=40)
    ladder = config.Ladder(rungs={'40': 40, '80': 80}, replicates={'40': 1, '80': 1}, probe_max_rows=16)
    short = {'batch_size': 8, 'min_steps': 6, 'max_steps': 6, 'n_evals': 3, 'first_eval_step': 2}
    grid = config.SearchGrid(max_lr=(1e-3, 3e-3), weight_decay=(0,), batch_size=(8,), steps=6, first_eval_step=2,
                             rungs=('40',), replicates=(1, 2))
    common = {'widths': ('d32_L2',), 'n_milestones': 3}
    experiments = (
        config.Experiment('cpg_finetune', benchmark, replace(config.STABLE, **short), (config.RANDOM, config.SSL), ladder,
                          scored_rules=config.BOTH, **common),
        config.Experiment('cpg_frozen', benchmark, replace(config.FROZEN, **short), (config.SSL_ORACLE,), ladder,
                          scored_rules=config.BOTH, **common),
        config.Experiment('cpg_scratch_search', benchmark, config.STABLE, (config.RANDOM,), ladder, rungs=grid.rungs,
                          search=grid, checkpoint_rules=(), scored_rules=(), **common),
        config.Experiment('cpg_scratch_tuned', benchmark, config.STABLE, (config.RANDOM,), ladder, rungs=grid.rungs,
                          recipe_from=config.WINNERS, **common),
    )
    return arch, grid, experiments


def install():
    """Replace the registry of smrt_foundation.config by the small one (called in the subprocesses)."""
    arch, grid, experiments = registry()
    config.ARCHS.clear()
    config.ARCHS[arch.name] = arch
    config.SEARCH = grid
    config.EXPERIMENTS.clear()
    config.EXPERIMENTS.update({e.name: e for e in experiments})


BOOT = ('import runpy, sys; from tests.test_scripts_smoke import install; install(); '
        'sys.argv = sys.argv[1:]; runpy.run_module(sys.argv[0], run_name="__main__")')


def script(cwd, module, *args):
    """Run `python -m scripts.<module> <args>` in `cwd` under the small registry."""
    env = {**os.environ, 'PYTHONPATH': ROOT, 'OMP_NUM_THREADS': '1'}
    return subprocess.run([sys.executable, '-c', BOOT, f'scripts.{module}', *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True)


def run_args(run):
    return ['--experiment', run.experiment.name, '--arch', run.arch.name, '--init', run.init.name, '--rung', run.rung,
            '--rep', run.rep] + (['--recipe', run.recipe] if run.experiment.search else [])


def write_split(folder, n, positive, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 32, 4), dtype=np.float16)
    x[..., 0], x[..., 1:3] = rng.integers(0, 4, (n, 32)), rng.integers(0, 60, (n, 32, 2))
    x[:, 12:20, 1] += 60 * positive
    os.makedirs(folder)
    for i, start in enumerate(range(0, n, 48)):
        np.save(f'{folder}/shard_{i:05d}.npy', x[start:start + 48])


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    """The temporary project: stores, milestones, the probe curve; then every script in DAG order."""
    from smrt_foundation import training
    cwd = tmp_path_factory.mktemp('project')
    arch, grid, experiments = registry()
    for label, positive, sizes in (('pos', 1, (400, 64)), ('neg', 0, (480, 96))):
        for split, n in zip(('train', 'val3'), sizes):
            write_split(f'{cwd}/store/{label}/{split}', n, positive, seed=n)
    os.makedirs(f'{cwd}/encoder/checkpoints')
    for step in config.milestones(arch, 3):
        torch.manual_seed(step)
        torch.save({'encoder_state_dict': training.build_classifier(arch).encoder.state_dict()}, f'{cwd}/{config.milestone_path(arch, step)}')
    os.makedirs(f'{cwd}/data/02_analysis')
    pl.DataFrame({'arch': ['d32_L2'] * 4, 'step': [0, 10_000, 20_000, 30_000], 'probe_top1': [0.5, 0.6, 0.7, 0.65]}
                 ).write_parquet(f'{cwd}/{config.PROBE_CURVES}')

    patch = pytest.MonkeyPatch()
    patch.setitem(config.ARCHS, arch.name, arch)                               # config.runs looks the width up
    runs = {e.name: list(config.runs(e)) for e in experiments}
    patch.undo()
    first = [run for name in ('cpg_finetune', 'cpg_frozen', 'cpg_scratch_search') for run in runs[name]]
    done = {name: script(cwd, name) for name in ('partitions', 'encoder_oracle')}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        finished = list(pool.map(lambda run: script(cwd, 'finetune', *run_args(run)), first))
    done['scratch_winners'] = script(cwd, 'scratch_winners')
    finished += [script(cwd, 'finetune', *run_args(run)) for run in runs['cpg_scratch_tuned']]
    done['collect'] = script(cwd, 'collect')
    return {'cwd': str(cwd), 'runs': runs, 'done': done, 'finished': finished, 'grid': grid}


def test_every_script_ran(world):
    for name, process in world['done'].items():
        assert process.returncode == 0, f'{name}\n{process.stderr[-2000:]}'
    for process in world['finished']:
        assert process.returncode == 0, process.stderr[-2000:]
    printed = world['done']['partitions'].stdout                           # four partitions: two of the arms, two of the search
    assert 'partitions.parquet: 16 rows, 4 partitions' in printed and 'endpoints.parquet: 2 rows' in printed
    with open(f"{world['cwd']}/{config.ORACLE}") as handle:
        assert json.load(handle)['d32_L2'] == {'step': 20_000, 'probe_top1': 0.7, 'n_milestones': 4,
                                               'rule': 'first maximum of probe_top1 on the in-training probe'}


def test_collected_tables(world):
    read = lambda name: pl.read_parquet(f"{world['cwd']}/data/02_analysis/{name}.parquet")
    runs = [run for group in world['runs'].values() for run in group]
    ft_runs, ft_results, ft_records, ft_probe = read('ft_runs'), read('ft_results'), read('ft_records'), read('ft_probe')
    assert ft_runs.height == len(runs) == 11 and dict(ft_runs.schema) == tables.SCHEMAS['run']
    scored = sum(len(run.experiment.scored_rules) for run in runs)             # 6 arm runs x 2 rules + 1 confirmation
    assert ft_results.height == scored == 13 and dict(ft_results.schema) == tables.SCHEMAS['result']
    assert ft_results.group_by('experiment').len().sort('experiment').rows() == [('cpg_finetune', 8), ('cpg_frozen', 4), ('cpg_scratch_tuned', 1)]
    assert dict(ft_records.schema) == tables.SCHEMAS['records'] and ft_records['experiment'].n_unique() == 4
    assert dict(ft_probe.schema) == tables.SCHEMAS['probe'] and ft_probe.height == 2 * 3   # two budgeted runs, three candidates
    partitions = read('partitions')
    assert set(ft_runs['partition']) <= set(partitions['partition'])           # every run joins the partition table
    assert ft_runs.filter(pl.col('init') == 'ssl_oracle')['milestone_step'].unique().to_list() == [20_000]


def test_winners_and_the_confirmation_run(world):
    winners = pl.read_parquet(f"{world['cwd']}/{config.WINNERS}")
    assert winners.columns == ['arch', 'rung', 'recipe', 'sel_auroc_r1', 'sel_auroc_r2', 'mean', 'winner']
    assert winners.height == 2 and winners['winner'].sum() == 1               # one cell, two recipes, one winner
    best = winners.sort('mean', descending=True, maintain_order=True).row(0, named=True)
    assert best['winner'] and best['mean'] == pytest.approx((best['sel_auroc_r1'] + best['sel_auroc_r2']) / 2)
    tuned = pl.read_parquet(f"{world['cwd']}/data/02_analysis/ft_runs.parquet").filter(pl.col('experiment') == 'cpg_scratch_tuned')
    recipe = config.recipe_of(world['grid'], best['recipe'])
    assert tuned.select('recipe', 'head_lr', 'encoder_lr', 'total_steps').rows() == [(best['recipe'], recipe.head_lr, recipe.head_lr, 6)]


def test_score_prints_the_row_its_run_wrote(world):
    run = world['runs']['cpg_frozen'][0]
    process = script(world['cwd'], 'score', *run_args(run))
    assert process.returncode == 0, process.stderr[-2000:]
    printed = json.loads(process.stdout.strip().splitlines()[-1])
    written = pl.read_parquet(f"{world['cwd']}/{config.run_dir(run)}/result.parquet").filter(pl.col('rule') == 'selected').row(0, named=True)
    assert printed['rule'] == 'selected' and printed['subset'] == written['subset'] == 'balanced_1m'
    assert all(printed[column] == pytest.approx(written[column], abs=1e-9)
               for column in ('step', 'n_rows', 'n_pos', 'prevalence', 'auroc', 'auprc', 'accuracy', 'loss'))


def test_finetune_refuses_a_run_outside_the_registry(world):
    process = script(world['cwd'], 'finetune', '--experiment', 'cpg_finetune', '--arch', 'd32_L2', '--init', 'ssl_last', '--rung', '40', '--rep', 0)
    assert process.returncode == 2 and 'is not a run of cpg_finetune' in process.stderr


def test_collect_refuses_a_run_folder_outside_the_registry(world):
    stray = f"{world['cwd']}/{config.RUN_ROOT}/retired_experiment/d32_L2/random/n40/r00"
    shutil.copytree(f"{world['cwd']}/{config.run_dir(world['runs']['cpg_finetune'][0])}", stray)
    try:
        process = script(world['cwd'], 'collect')
        assert process.returncode != 0 and 'run folders on disk and the registry differ' in process.stderr
    finally:
        shutil.rmtree(f"{world['cwd']}/{config.RUN_ROOT}/retired_experiment")
    assert script(world['cwd'], 'collect').returncode == 0


@pytest.mark.parametrize('name', CEILINGS)
def test_script_shape(name):
    """The structure contract: four flat scripts without def, class, lambda or argparse; every script
    under its ceiling of lines of code (docstring, comments and blank lines not counted)."""
    with open(f'{ROOT}/scripts/{name}.py') as handle:
        tree = ast.parse(handle.read())
    code = [node for node in tree.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    lines = {line for node in code for line in range(node.lineno, node.end_lineno + 1)}
    assert len(lines) <= CEILINGS[name], f'{name}.py has {len(lines)} lines of code'
    if name in FLAT:
        kinds = {type(node).__name__ for node in ast.walk(tree)}
        assert not kinds & {'FunctionDef', 'AsyncFunctionDef', 'ClassDef', 'Lambda'}
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        assert 'argparse' not in imported
