"""The registry of smrt_foundation/config.py: the dataclasses, the candidate milestones, the run
census, the names and paths of a run."""
import dataclasses
import json
import os
import subprocess
import sys

import pytest

from smrt_foundation import config

# per width an arm has 4 inits x (7 rungs x 25 + 6 rungs x 5) = 820 runs; m6A has 4 replicates at 5M: 816
# the consecutive arm: 4 widths x 5 rungs x 25 replicates x 2 inits (fine-tune) or 1 init (frozen)
CENSUS = {'cpg_finetune': 3_280, 'cpg_frozen': 3_280, 'm6a_finetune': 3_264, 'm6a_frozen': 3_264,
          'cpg_scratch_search': 1_920, 'cpg_scratch_tuned': 400,
          'cpg_finetune_consecutive': 1_000, 'cpg_frozen_consecutive': 500,
          'm6a_finetune_consecutive': 1_000, 'm6a_frozen_consecutive': 500}
D768_SIXTEEN = (350_000, 710_000, 1_060_000, 1_420_000, 1_780_000, 2_130_000, 2_490_000, 2_850_000,
                3_200_000, 3_560_000, 3_910_000, 4_270_000, 4_630_000, 4_980_000, 5_340_000, 5_700_000)


def all_runs():
    return [run for experiment in config.EXPERIMENTS.values() for run in config.runs(experiment)]


def test_dataclasses_are_frozen():
    for cls in (config.Arch, config.Recipe, config.Benchmark, config.Ladder, config.Init, config.SearchGrid,
                config.Experiment, config.Run):
        assert cls.__dataclass_params__.frozen, cls
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.STABLE.head_lr = 1.0


def test_registry_names():
    assert list(config.EXPERIMENTS) == [e.name for e in config.EXPERIMENTS.values()] == list(CENSUS)


@pytest.mark.parametrize('arch', config.ARCHS.values(), ids=list(config.ARCHS))
def test_milestones_are_evenly_spaced_on_the_saved_grid(arch):
    for k in (1, 4, 8, 16):
        steps = config.milestones(arch, k)
        assert len(steps) == k and steps[-1] == arch.last_step
        assert all(a < b for a, b in zip(steps, steps[1:]))
        assert all(step % arch.milestone_every == 0 and step > 0 for step in steps)


def test_milestones_values():
    assert config.milestones(config.ARCHS['d768_L8'], 16) == D768_SIXTEEN
    assert config.milestones(config.ARCHS['d128_L4'], 16) == tuple(range(150_000, 2_400_001, 150_000))
    every = [config.milestones(arch, 0) for arch in config.ARCHS.values()]
    assert [len(steps) for steps in every] == [240, 439, 523, 570]
    assert all(steps[0] == 10_000 for steps in every)          # step 0, the untrained encoder, is not a candidate
    with pytest.raises(ValueError):
        config.milestones(config.ARCHS['d128_L4'], -1)


@pytest.mark.parametrize('arch', config.ARCHS.values(), ids=list(config.ARCHS))
def test_candidate_files_exist(arch):
    if not os.path.isdir(arch.encoder_dir):
        pytest.skip('pretraining checkpoints are not on this machine')
    for k in (16, 0):
        absent = [step for step in config.milestones(arch, k) if not os.path.exists(config.milestone_path(arch, step))]
        assert not absent, absent


def test_run_census():
    assert {name: sum(1 for _ in config.runs(e)) for name, e in config.EXPERIMENTS.items()} == CENSUS
    assert config.n_runs() == 18_408


def test_every_series_has_the_ladder_replicates():
    count = lambda name, init, rung: len({r.rep for r in config.runs(config.EXPERIMENTS[name])
                                          if r.init.name == init and r.rung == rung and r.arch.name == 'd768_L8'})
    for name, experiment in config.EXPERIMENTS.items():
        if experiment.search or experiment.recipe_from:
            continue
        for init in experiment.inits:                                          # 25 up to 50k, 5 from 100k, 4 at 5M on m6A
            rungs = experiment.rungs or tuple(experiment.ladder.rungs)
            assert [count(name, init.name, rung) for rung in rungs] == [experiment.ladder.replicates[rung] for rung in rungs]
    assert count('cpg_finetune', 'ssl_last', '50k') == 25 and count('cpg_finetune', 'ssl_last', '100k') == 5
    assert count('cpg_frozen', 'random', '1k') == 25 and count('m6a_frozen', 'ssl_oracle', '5M') == 4
    assert count('cpg_scratch_tuned', 'random', '2k') == 25
    assert {r.rep for r in config.runs(config.EXPERIMENTS['cpg_scratch_search'])} == {25, 26, 27}
    assert {r.rung for r in config.runs(config.EXPERIMENTS['cpg_scratch_tuned'])} == {'1k', '2k', '5k', '10k'}


def test_search_cells():
    names = list(dict.fromkeys(r.recipe for r in config.runs(config.EXPERIMENTS['cpg_scratch_search'])))
    assert len(names) == 40 and names[0] == 'lr3em5_wd0_bs64' and names[-1] == 'lr3em3_wd0.3_bs512'
    recipe = config.recipe_of(config.SEARCH, 'lr1em3_wd0.02_bs512')
    assert (recipe.name, recipe.head_lr, recipe.encoder_lr, recipe.weight_decay, recipe.batch_size) == \
        ('lr1em3_wd0.02_bs512', 1e-3, 1e-3, 0.02, 512)
    assert recipe.min_steps == recipe.max_steps == 10_000 and recipe.first_eval_step == 20
    assert recipe.warmup == config.STABLE.warmup and not recipe.freeze_encoder
    assert all(r.recipe is None for r in config.runs(config.EXPERIMENTS['cpg_scratch_tuned']))


def test_run_names_and_paths():
    runs = all_runs()
    find = lambda name, init, rung, rep: next(r for r in runs if (r.experiment.name, r.arch.name, r.init.name, r.rung, r.rep)
                                              == (name, 'd128_L4', init, rung, rep))
    run = find('cpg_finetune', 'ssl', '1k', 7)
    assert config.run_dir(run) == 'data/03_runs/cpg_finetune/d128_L4/ssl/n1k/r07'
    assert config.target_name(run) == 'ft_cpg_finetune_d128_L4_ssl_n1k_r7'
    assert run.partition == 'cpg/spread/n1k/r07' and run.seed == 49
    arm = find('cpg_finetune_consecutive', 'ssl', '1k', 7)                    # the same budget as the windows of a few molecules
    assert arm.partition == 'cpg/consecutive/n1k/r07' and config.target_name(arm) == 'ft_cpg_finetune_consecutive_d128_L4_ssl_n1k_r7'
    assert config.run_dir(arm) == 'data/03_runs/cpg_finetune_consecutive/d128_L4/ssl/n1k/r07'
    cell = find('cpg_scratch_search', 'random', '1k', 25)
    assert config.run_dir(cell) == 'data/03_runs/cpg_scratch_search/d128_L4/random/n1k/r25/lr3em5_wd0_bs64'
    assert config.target_name(cell) == 'ft_cpg_scratch_search_d128_L4_random_n1k_r25_lr3em5_wd0_bs64'
    names, dirs = [config.target_name(r) for r in runs], [config.run_dir(r) for r in runs]
    assert len(set(names)) == len(set(dirs)) == len(runs)
    assert max(map(len, names)) < 100


def test_layouts():
    spread = {name for name, e in config.EXPERIMENTS.items() if e.ladder.layout == 'spread'}
    assert spread == {'cpg_finetune', 'cpg_frozen', 'm6a_finetune', 'm6a_frozen', 'cpg_scratch_search', 'cpg_scratch_tuned'}
    for name, experiment in config.EXPERIMENTS.items():
        if name not in spread:                                                 # scored in the run, no checkpoint kept
            assert experiment.ladder.layout == 'consecutive' and experiment.rungs == ('1k', '2k', '3k', '5k', '10k')
            assert experiment.checkpoint_rules == () and experiment.scored_rules == ('selected', 'last')
            assert {init.name for init in experiment.inits} <= {'random', 'ssl'}
    assert (config.CPG.pos_molecule_rows, config.CPG.neg_molecule_rows) == (173, 173)
    assert (config.M6A.pos_molecule_rows, config.M6A.neg_molecule_rows) == (51, 337)
    assert config.CONSECUTIVE.replicates == config.LADDER.replicates and config.CONSECUTIVE_M6A.replicates == config.LADDER_M6A.replicates


def test_resources_by_rung():
    for experiment in config.EXPERIMENTS.values():
        for rung, labels in experiment.ladder.rungs.items():
            assert experiment.resources[rung]['partition'] == ('gpu-short' if labels <= 1_000_000 else 'gpu-h200')


def test_resolved_round_trips_through_json():
    for run in (all_runs()[0], next(config.runs(config.EXPERIMENTS['cpg_scratch_search'])),
                next(config.runs(config.EXPERIMENTS['cpg_scratch_tuned']))):
        resolved = config.resolved(run)
        assert json.loads(json.dumps(resolved)) == resolved
        assert resolved['partition'] == run.partition and resolved['arch']['d_model'] == run.arch.d_model


def test_config_imports_without_torch_or_numpy():
    code = "import sys, smrt_foundation.config; assert not {'torch', 'numpy', 'polars', 'yaml'} & set(sys.modules)"
    subprocess.run([sys.executable, '-c', code], check=True)
