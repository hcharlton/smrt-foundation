"""workflow.py loaded under a stand-in for gwf: the target census, the frozen data and pretraining
targets against their recorded fixture, and the shape of the fine-tuning section (structure contract:
run targets, gates and four single targets, with no code among their inputs)."""
import collections
import importlib
import json
import os
import re
import sys
import types

import pytest

from scripts.utils.report_items import REPORT_ITEMS
from smrt_foundation import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SINGLES = {'partitions': 'partitions', 'encoder_oracle': 'encoder_oracle', 'scratch_winners': 'scratch_winners', 'ft_collect': 'collect'}
REPORT = {'s15_raw_logistic_collect', 'report', *REPORT_ITEMS}      # the S15 collector, the manifest and one target per report item
# every target that is not a run or a gate
OTHERS = {'cpg_pos_to_zarr', 'cpg_neg_to_zarr', 'cpg_pos_to_memmap_v3', 'cpg_neg_to_memmap_v3', 'yoran_v3_to_zarr',
          'yoran_v3_to_memmap_raw_v3', 'yoran_v3_to_ssl_pair_val_v3', 'm6a_2_2', 'm6a_2_2_audit', 'm6a_2_2_refscores',
          'ssl_64_size_d128_L4', 'ssl_64_size_d256_L8', 'ssl_64_size_d512_L8', 'ssl_64_size_d768_L8',
          'ssl_collect', 'ssl_curves_collect', 'dataset_inventory', 'collect_all',
          'anchor_5mc_ipd_floor_v3', 'anchor_m6a_ipd_floor', 'anchor_m6a_label_noise',
          'anchor_m6a_reference_cnn', 'anchor_5mc_strand_views', 'anchor_m6a_strand_views', *SINGLES, *REPORT}


def flat(paths):
    """The declared paths of a target as absolute paths, whatever their nesting."""
    if isinstance(paths, dict):
        paths = list(paths.values())
    if isinstance(paths, (list, tuple)):
        return [p for item in paths for p in flat(item)]
    return [os.path.normpath(os.path.join(ROOT, paths))]


@pytest.fixture(scope='module')
def dag():
    """{name: target} of workflow.py, loaded with a gwf that only records what is registered."""
    if not os.path.isdir(os.path.join(ROOT, config.CPG.pos_root)):
        pytest.skip('the stores are not on this machine')

    class AnonymousTarget:
        def __init__(self, inputs, outputs, options, working_dir=None, protect=None, spec='', group=None):
            self.inputs, self.outputs, self.options, self.spec, self.group = inputs, outputs, options, spec, group

    class Workflow:
        def __init__(self, defaults=None):
            self.defaults, self.targets = defaults or {}, {}

        def target_from_template(self, name, template):
            assert name not in self.targets, f'target {name} is registered twice'
            template.options = {**self.defaults, **template.options}
            self.targets[name] = template
            return template

    slurm = types.SimpleNamespace(TARGET_DEFAULTS={}, OPTION_FLAGS={})
    stand_ins = {'gwf': types.SimpleNamespace(AnonymousTarget=AnonymousTarget, Workflow=Workflow),
                 'gwf.backends': types.SimpleNamespace(slurm=slurm), 'gwf.backends.slurm': slurm}
    saved = {name: sys.modules.get(name) for name in (*stand_ins, 'templates', 'workflow')}
    sys.modules.update(stand_ins)
    sys.modules.pop('templates', None), sys.modules.pop('workflow', None)
    sys.path.insert(0, ROOT)
    try:
        yield importlib.import_module('workflow').gwf.targets
    finally:
        sys.path.remove(ROOT)
        for name, module in saved.items():
            sys.modules.pop(name, None) if module is None else sys.modules.__setitem__(name, module)


@pytest.fixture(scope='module')
def runs(dag):
    return {config.target_name(run): run for experiment in config.EXPERIMENTS.values() for run in config.runs(experiment)}


def test_census(dag, runs):
    gates = {name for name in dag if name.startswith('done_')}
    assert set(dag) == set(runs) | gates | OTHERS
    assert (len(runs), len(gates), len(OTHERS), len(dag)) == (18_408, 40, 54, 18_502)
    assert len(REPORT) == 26 and {dag[name].group for name in REPORT} == {'report'}
    assert gates == {f'done_{e}_{w}' for e in config.EXPERIMENTS for w in config.ARCHS}
    by_experiment = collections.Counter(dag[name].group for name in runs)
    assert by_experiment == {'cpg_finetune': 3_280, 'cpg_frozen': 3_280, 'm6a_finetune': 3_264, 'm6a_frozen': 3_264,
                             'cpg_scratch_search': 1_920, 'cpg_scratch_tuned': 400,
                             'cpg_finetune_consecutive': 1_000, 'cpg_frozen_consecutive': 500,
                             'm6a_finetune_consecutive': 1_000, 'm6a_frozen_consecutive': 500}


def test_target_names(dag):
    assert all(re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9._]*', name) and len(name) < 100 for name in dag)


def test_frozen_targets_equal_their_fixture(dag):
    with open(os.path.join(ROOT, 'tests/fixtures/frozen_targets.json')) as handle:
        fixture = json.load(handle)
    assert len(fixture) == 15
    for name, recorded in fixture.items():
        target = dag[name]
        assert (target.inputs, target.outputs, target.options) == (recorded['inputs'], recorded['outputs'], recorded['options']), name


def test_no_code_and_no_partition_table_among_the_inputs_of_the_fine_tuning_section(dag, runs):
    for name in (*runs, *SINGLES, *(n for n in dag if n.startswith('done_'))):
        for path in flat(dag[name].inputs):
            assert not path.endswith(('.py', 'partitions.parquet', 'endpoints.parquet')), (name, path)


def test_no_target_waits_on_more_than_1000_others(dag):
    producer = {path: name for name, target in dag.items() for path in flat(target.outputs)}
    waits = {name: len({producer[p] for p in flat(target.inputs) if p in producer}) for name, target in dag.items()}
    assert max(waits.values()) == waits['done_cpg_finetune_d768_L8'] == 820                    # Slurm caps a job at 1,000
    assert waits['ft_collect'] == 40 and waits['scratch_winners'] == 4          # one gate per (experiment, width)


def test_run_targets(dag, runs):
    stores = {'cpg': flat([config.CPG.pos_root, config.CPG.neg_root]), 'm6a': flat([config.M6A.pos_root, config.M6A.neg_root])}
    for name, run in runs.items():
        target, experiment = dag[name], run.experiment
        folder = flat(config.run_dir(run))[0]
        files = {'run.json', 'records.parquet', 'run.parquet'} | ({'probe.parquet'} if run.init.rule == 'probe' else set()) \
            | ({'result.parquet'} if experiment.scored_rules else set()) | {f'ckpt_{rule}.pt' for rule in experiment.checkpoint_rules}
        assert set(flat(target.outputs)) == {f'{folder}/{f}' for f in files}, name
        latest = flat(f'{run.arch.encoder_dir}/checkpoints/latest')
        encoder = {'none': [], 'probe': latest, 'last': latest, 'oracle': flat(config.ORACLE)}[run.init.rule]
        winners = flat(config.WINNERS) if experiment.recipe_from else []
        assert flat(target.inputs) == stores[experiment.benchmark.name] + encoder + winners, name
        short = experiment.ladder.rungs[run.rung] <= 1_000_000
        assert (target.options['queue'], target.options['walltime'], target.options['gpus']) == \
            (('gpu-short', '02:00:00', 1) if short else ('gpu-h200', '04:00:00', 1)), name
        command = f'python -m scripts.finetune --experiment {experiment.name} --arch {run.arch.name} --init {run.init.name}'
        assert command in target.spec and f'--rung {run.rung} --rep {run.rep}' in target.spec
        assert (f'--recipe {run.recipe}' in target.spec) == bool(experiment.search), name


def test_a_gate_is_a_touch(dag, runs):
    for experiment in config.EXPERIMENTS:
        for width in config.ARCHS:
            gate = dag[f'done_{experiment}_{width}']
            marker = flat(f'{config.RUN_ROOT}/{experiment}/{width}/DONE')[0]
            assert gate.spec == f'touch {marker}' and flat(gate.outputs) == [marker]
            sentinels = {f'{flat(config.run_dir(run))[0]}/run.json' for run in runs.values()
                         if (run.experiment.name, run.arch.name) == (experiment, width)}
            assert set(flat(gate.inputs)) == sentinels


def test_the_four_single_targets(dag):
    markers = {(e, w): flat(f'{config.RUN_ROOT}/{e}/{w}/DONE')[0] for e in config.EXPERIMENTS for w in config.ARCHS}
    for name, module in SINGLES.items():
        assert dag[name].spec.rstrip().endswith(f'python -m scripts.{module}'), name
    assert flat(dag['partitions'].outputs) == flat([config.PARTITIONS, config.ENDPOINTS])
    assert flat(dag['encoder_oracle'].inputs) == flat(config.PROBE_CURVES) and flat(dag['encoder_oracle'].outputs) == flat(config.ORACLE)
    assert set(flat(dag['scratch_winners'].inputs)) == {m for (e, _), m in markers.items() if e == 'cpg_scratch_search'}
    assert flat(dag['scratch_winners'].outputs) == flat(config.WINNERS)
    assert set(flat(dag['ft_collect'].inputs)) == set(markers.values())
    assert flat(dag['ft_collect'].outputs) == flat([f'data/02_analysis/{n}.parquet' for n in ('ft_results', 'ft_runs', 'ft_records', 'ft_probe')])
