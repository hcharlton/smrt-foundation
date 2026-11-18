"""The pieces of smrt_foundation/training.py below run_one: step budget, norm, cached features, the
milestone probe and the step loop. CPU, generated windows, a 32-wide two-layer classifier."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from smrt_foundation import chunks, config, selection, training

ARCH = config.Arch('d32_L2', 32, 2, 2, last_step=30_000)
STABLE = replace(config.STABLE, batch_size=8, min_steps=12, max_steps=12, n_evals=4, first_eval_step=2)
FROZEN = replace(config.FROZEN, batch_size=8, min_steps=12, max_steps=12, n_evals=4, first_eval_step=2)


def windows(n, seed):
    """(x, y): n raw windows [n, 32, 4] (token, two kinetics codes, padding flag), positives first, with
    a higher first kinetics code around the centre of a positive and padding at the end of some rows."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, 32, 4)
    x[..., 0] = torch.randint(0, 4, (n, 32), generator=generator)
    x[..., 1:3] = torch.randint(0, 60, (n, 32, 2), generator=generator).float()
    x[:n // 2, 12:20, 1] += 60
    x[::3, 28:, 3] = 1.0
    x[..., 1:3] *= 1 - x[..., 3:4]
    return x, torch.cat([torch.ones(n // 2), torch.zeros(n - n // 2)])


def normalised(n, seed):
    x, y = windows(n, seed)
    return training.fit_norm(x)(x), y


def test_step_budget_of_the_thirteen_rungs():
    halves = [labels // 2 for labels in config.LADDER.rungs.values()]
    assert [training.step_budget(n, config.STABLE)[0] for n in halves] == [
        100, 120, 180, 300, 600, 1_800, 2_940, 5_880, 17_580, 29_340, 58_620, 175_800, 292_980]
    assert [training.step_budget(n, config.FROZEN)[0] for n in halves] == [
        100, 100, 100, 100, 200, 600, 980, 1_960, 5_860, 9_780, 19_540, 58_600, 97_660]


def test_evaluation_schedule_is_clamped():
    schedules = {total: training.step_budget(n, config.STABLE)[1] for n, total in ((500, 100), (1_000, 120), (1_500, 180), (2_500, 300), (5_000, 600))}
    assert [len(steps) for steps in schedules.values()] == [31, 34, 36, 39, 40]
    assert schedules[100][0] == 2 and all(steps[-1] == total for total, steps in schedules.items())
    total, steps = training.step_budget(500, config.recipe_of(config.SEARCH, 'lr1em3_wd0.02_bs512'))
    assert total == 10_000 and len(steps) == 40 and steps[0] == 20 and steps[-1] == 10_000
    total, steps = training.step_budget(250, config.recipe_of(config.SEARCH, 'lr3em3_wd0_bs64'))
    assert total == 10_000 and len(steps) == 40                            # the step count does not depend on the rung


def test_fit_norm_reads_the_unpadded_positions_of_the_whole_half():
    x, _ = windows(40, 0)
    norm = training.fit_norm(x)
    real = x[..., 3] == 0
    for channel in (1, 2):
        values = torch.log1p(x[..., channel][real]).double()
        assert math.isclose(norm.means[channel], values.mean(), rel_tol=1e-6)
        assert math.isclose(norm.stds[channel], values.std(), rel_tol=1e-6)
    assert norm.means[0] == norm.means[3] == 0 and norm.stds[0] == norm.stds[3] == 1
    again = training.fit_norm(x)
    assert torch.equal(norm.means, again.means) and torch.equal(norm.stds, again.stds)


def test_head_init_depends_on_seed_and_width_only(tmp_path):
    torch.manual_seed(49)
    random_init = training.build_classifier(ARCH)
    torch.manual_seed(49)
    pretrained = training.build_classifier(ARCH)
    torch.manual_seed(3)
    torch.save({'encoder_state_dict': training.build_classifier(ARCH).encoder.state_dict()}, tmp_path / 'step_10000.pt')
    training.load_encoder(pretrained, tmp_path / 'step_10000.pt')
    assert all(torch.equal(a, b) for a, b in zip(random_init.head.parameters(), pretrained.head.parameters()))
    assert not torch.equal(random_init.encoder.embed.kin_embed.weight, pretrained.encoder.embed.kin_embed.weight)


def test_load_encoder_drops_only_a_positional_buffer_of_another_length(tmp_path):
    model = training.build_classifier(ARCH)
    state = training.build_classifier(replace(ARCH, context=64)).encoder.state_dict()
    torch.save({'encoder_state_dict': state}, tmp_path / 'long.pt')
    training.load_encoder(model, tmp_path / 'long.pt')
    assert torch.equal(model.encoder.embed.kin_embed.weight, state['embed.kin_embed.weight'])
    torch.save({'encoder_state_dict': {**state, 'surplus.weight': torch.zeros(1)}}, tmp_path / 'other.pt')
    with pytest.raises(ValueError, match='surplus'):
        training.load_encoder(model, tmp_path / 'other.pt')


def test_cached_features_give_the_logits_of_the_whole_model():
    torch.manual_seed(0)
    model = training.build_classifier(ARCH)
    x, _ = normalised(24, 1)
    was_training = []
    model.encoder.register_forward_hook(lambda module, args, output: was_training.append(module.training))
    features = training.encode(model.encoder, x, batch_size=10)
    assert features.shape == (24, 32) and features.dtype == torch.float32 and was_training == [False] * 3
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model.head(features), model(x), atol=1e-6)


def run_fit(rules, recipe=STABLE, seed=7):
    torch.manual_seed(seed)
    model = training.build_classifier(ARCH)
    budgets = (8, 16, 24)
    result = training.fit(model, normalised(40, 1), normalised(24, 2), recipe, budgets, rules, torch.Generator().manual_seed(seed))
    return model, budgets, result


def test_fit_writes_one_record_per_evaluation_and_budget():
    _, budgets, result = run_fit(('selected', 'last'))
    total, eval_steps = training.step_budget(40, STABLE)
    assert [(r['step'], r['budget_rows']) for r in result.records] == [(step, b) for step in eval_steps for b in budgets]
    last = result.records[-1]
    assert last['step'] == total and last['is_full_budget'] and (last['n_pos'], last['n_neg']) == (12, 12)
    assert last['eval_point'] == len(eval_steps) and math.isclose(last['epochs'], total * 8 / 40)
    assert [(r['n_pos'], r['n_neg'], r['is_full_budget']) for r in result.records[:3]] == [(4, 4, False), (8, 8, False), (12, 12, True)]
    assert all(0 <= r['sel_auroc'] <= 1 and r['train_loss'] > 0 for r in result.records)


def test_fit_keeps_only_the_declared_states():
    model, budgets, result = run_fit(('selected', 'last'))
    assert set(result.checkpoints) == {'selected', 'last'}
    selected, last = result.checkpoints['selected'], result.checkpoints['last']
    assert selected.step == selection.select_step(result.records, budgets[-1], 'auroc')
    assert selected.score == next(r['sel_auroc'] for r in result.records if r['step'] == selected.step and r['is_full_budget'])
    assert last.step == selection.last_step(result.records)
    assert all(torch.equal(last.state[k], v) for k, v in model.state_dict().items())
    assert set(run_fit(('selected',))[2].checkpoints) == {'selected'}
    assert run_fit(())[2].checkpoints == {}


def test_fit_is_reproducible_from_its_seed():
    first, second, other = run_fit(('last',))[2], run_fit(('last',))[2], run_fit(('last',), seed=8)[2]
    assert first.records == second.records
    assert all(torch.equal(first.checkpoints['last'].state[k], v) for k, v in second.checkpoints['last'].state.items())
    assert first.records != other.records


def test_batches_are_drawn_with_replacement():
    torch.manual_seed(0)
    model = training.build_classifier(ARCH)
    batches = []
    model.register_forward_pre_hook(lambda module, args: batches.append(args[0]) if module.training else None)
    training.fit(model, normalised(8, 1), normalised(8, 2), STABLE, (8,), (), torch.Generator().manual_seed(0))
    assert len(batches) == 12 and all(len(batch) == 8 for batch in batches)
    assert min(len(torch.unique(batch, dim=0)) for batch in batches) < 8    # a row repeats inside a batch


def test_frozen_fit_trains_the_head_and_leaves_the_encoder():
    torch.manual_seed(0)
    model = training.build_classifier(ARCH)
    before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    head_before = [p.clone() for p in model.head.parameters()]
    calls = []
    model.encoder.register_forward_hook(lambda module, args, output: calls.append(module.training))
    (x, y), (x_select, y_select) = normalised(40, 1), normalised(24, 2)
    features = training.encode(model.encoder, x), training.encode(model.encoder, x_select)
    result = training.fit(model.head, (features[0], y), (features[1], y_select), FROZEN, (24,), ('selected',), torch.Generator().manual_seed(0))
    assert calls == [False, False]                                          # the encoder ran twice, in eval mode, never in the loop
    assert all(torch.equal(before[k], v) for k, v in model.encoder.state_dict().items())
    assert any(not torch.equal(a, b) for a, b in zip(head_before, model.head.parameters()))
    assert set(result.checkpoints['selected'].state) == {'0.weight', '0.bias', '2.weight', '2.bias'}


def test_build_optimizer_groups():
    model = training.build_classifier(ARCH)
    optimizer, scheduler = training.build_optimizer(model, config.STABLE, 100)
    assert [group['initial_lr'] for group in optimizer.param_groups] == [3e-3, 3e-5]
    assert sum(p.numel() for p in optimizer.param_groups[0]['params']) == sum(p.numel() for p in model.head.parameters())
    assert all(group['weight_decay'] == 0.02 for group in optimizer.param_groups)
    head_only, _ = training.build_optimizer(model.head, config.FROZEN, 100)
    assert [group['initial_lr'] for group in head_only.param_groups] == [3e-3]
    for _ in range(30):                                                     # warmup 0.3: the peak rate after 30 of 100 steps
        optimizer.step()
        scheduler.step()
    assert math.isclose(optimizer.param_groups[0]['lr'], 3e-3) and math.isclose(optimizer.param_groups[1]['lr'], 3e-5)


def test_probe_milestones_scores_every_candidate(tmp_path, monkeypatch):
    arch = replace(ARCH, encoder_dir=str(tmp_path))
    (tmp_path / 'checkpoints').mkdir()
    for step in config.milestones(arch, 3):
        torch.manual_seed(step)
        torch.save({'encoder_state_dict': training.build_classifier(arch).encoder.state_dict()}, config.milestone_path(arch, step))
    train, select = windows(40, 1), windows(24, 2)
    raw = train[0].clone()
    norm = training.fit_norm(train[0])
    scores = training.probe_milestones(arch, config.milestones(arch, 3), norm, train, select, max_rows=16)
    assert list(scores) == [10_000, 20_000, 30_000] and all(0 <= auroc <= 1 for auroc in scores.values())
    assert torch.equal(train[0], raw)                                       # the probe normalises a copy
    assert scores == training.probe_milestones(arch, config.milestones(arch, 3), norm, train, select, max_rows=16)
    assert training._prefix(train[1], 16).tolist() == [1.0] * 8 + [0.0] * 8  # the first rows of each class
    assert torch.equal(training._prefix(train[0], 16), torch.cat([train[0][:8], train[0][20:28]]))
    assert len(chunks.nested_budgets(config.LADDER, '1k')) == 1
