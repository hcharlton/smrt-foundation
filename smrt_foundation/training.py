"""Fine-tuning one run: the classifier, the norm, the milestone probe, the step loop, and run_one.

run_one is the whole of a run and the only function that knows its order: seed, head init, the
partition assert, the two halves, the norm, the encoder, the loop, the endpoint score, the files.
A frozen run trains the readout on cached features: with the encoder frozen and in eval mode its
output is a deterministic function of the window, so it is computed once.
"""
import json
import math
import os
import subprocess
import time
from dataclasses import asdict
from typing import NamedTuple

import numpy as np
import polars as pl
import torch

from smrt_foundation import chunks, config, scoring, selection, tables
from smrt_foundation.model import DirectClassifierSmallRF, centre_latent
from smrt_foundation.normalization import KineticsNorm
from smrt_foundation.optim import get_cosine_schedule_with_warmup

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Checkpoint = NamedTuple('Checkpoint', step=int, score=float, state=dict)
FitResult = NamedTuple('FitResult', records=list, checkpoints=dict)


def build_classifier(arch):
    return DirectClassifierSmallRF(arch.d_model, arch.n_layers, arch.n_head, arch.context)


def load_encoder(model, milestone_path):
    """Load the encoder of a pretraining milestone. The positional buffer is dropped where its shape
    differs (pretraining ran at a longer context than the 32-base window)."""
    state = torch.load(milestone_path, map_location='cpu', weights_only=False)['encoder_state_dict']
    state = {k: v for k, v in state.items() if not (k == 'pe.pe' and v.shape != model.encoder.pe.pe.shape)}
    missing, unexpected = model.encoder.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {'pe.pe'}:
        raise ValueError(f'{milestone_path}: missing {missing}, unexpected {unexpected}')


def fit_norm(x_train):
    """The kinetics norm of a run: log1p, then mean and SD of the two kinetics channels over the
    unpadded positions of the whole training half."""
    kinetics = torch.log1p(x_train[..., 1:3])[x_train[..., -1] == 0].double()
    means, stds = torch.zeros(x_train.shape[-1]), torch.ones(x_train.shape[-1])
    means[1:3], stds[1:3] = kinetics.mean(0).float(), kinetics.std(0).float()
    return KineticsNorm.from_stats(means, stds)


@torch.no_grad()
def encode(encoder, x, batch_size=8192):
    """The centre latent of every row, float32 [N, d]: encoder in eval mode, bf16 autocast on a GPU."""
    encoder.eval()
    features = []
    for start in range(0, len(x), batch_size):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            features.append(centre_latent(encoder(x[start:start + batch_size])).float())
    return torch.cat(features)


def step_budget(n_train, recipe):
    """(total_steps, eval_steps): max_epochs passes clamped to [min_steps, max_steps], evaluated at the
    unique integers of a geometric schedule that ends on the last step."""
    batch = min(recipe.batch_size, n_train)
    total = min(max(recipe.max_epochs * math.ceil(n_train / batch), recipe.min_steps), recipe.max_steps)
    first = min(recipe.first_eval_step, max(1, total // recipe.n_evals))
    return total, sorted(set(np.geomspace(first, total, recipe.n_evals).astype(int).tolist()))


def _prefix(rows, budget):
    """The first budget / 2 rows of each class, for rows laid out as two class blocks of equal length."""
    n = len(rows) // 2
    m = min(budget // 2, n)
    return rows[np.r_[0:m, n:n + m]]


def probe_milestones(arch, steps, norm, train, select, max_rows):
    """{step: AUROC} of the budgeted probe: each candidate is loaded once, encodes the first max_rows
    rows of both halves (raw windows, normalised here) and is scored by selection.probe_auroc."""
    halves = [(norm(_prefix(x, max_rows)).to(DEVICE), _prefix(y, max_rows).to(DEVICE)) for x, y in (train, select)]   # _prefix copies
    model = build_classifier(arch).to(DEVICE)
    scores = {}
    for step in steps:
        load_encoder(model, config.milestone_path(arch, step))
        (f_train, y_train), (f_select, y_select) = [(encode(model.encoder, x), y) for x, y in halves]
        scores[step] = selection.probe_auroc(f_train, y_train, f_select, y_select)
    return scores


def build_optimizer(model, recipe, total_steps):
    """AdamW with a head group and, where the model has an encoder, an encoder group, under one cosine
    schedule with warmup. No gradient clipping."""
    encoder = [p for name, p in model.named_parameters() if name.startswith('encoder.')]
    head = [p for name, p in model.named_parameters() if not name.startswith('encoder.')]
    groups = [{'params': head, 'lr': recipe.head_lr}] + ([{'params': encoder, 'lr': recipe.encoder_lr}] if encoder else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe.weight_decay)
    return optimizer, get_cosine_schedule_with_warmup(optimizer, total_steps=total_steps, pct_start=recipe.warmup)


def fit(model, train, select, recipe, budgets, rules, generator, metric='auroc'):
    """The step loop. `train` and `select` are (x, y) on the device, each laid out as a positive and a
    negative block; for a frozen run x is the cached feature tensor and `model` the head. Batches are
    drawn with replacement by `generator`. Each evaluation scores the whole selection half once and
    reads every nested budget off the logits. `rules` names the states kept in memory: 'selected', the
    first maximum of `metric` on the full selection half, and 'last', the state after the final step."""
    (x, y), (x_select, y_select) = train, select
    n, batch = len(x), min(recipe.batch_size, len(x))
    total_steps, eval_steps = step_budget(n, recipe)
    optimizer, scheduler = build_optimizer(model, recipe, total_steps)
    target = y * (1 - recipe.label_smoothing) + 0.5 * recipe.label_smoothing
    labels = y_select.cpu().numpy().astype(np.float64)
    records, checkpoints, best, losses, due = [], {}, -math.inf, [], set(eval_steps)
    for step in range(1, total_steps + 1):
        model.train()
        rows = torch.randint(0, n, (batch,), generator=generator).to(x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[rows]).squeeze(1), target[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if step not in due:
            continue
        logits = scoring.predict(model, None, x_select)
        for budget in budgets:
            l, z = _prefix(labels, budget), _prefix(logits, budget)
            scores = {**scoring.rank_metrics(l, z), **scoring.threshold_metrics(l, z)}
            records.append({'eval_point': eval_steps.index(step) + 1, 'step': step, 'epochs': step * batch / n,
                            'train_loss': sum(losses) / len(losses), 'budget_rows': budget,
                            'n_pos': int(l.sum()), 'n_neg': int(len(l) - l.sum()), 'is_full_budget': budget == budgets[-1],
                            **{f'sel_{name}': value for name, value in scores.items()}})
        losses = []
        score = records[-1][f'sel_{metric}']                # the full selection half is the last budget
        value = -math.inf if math.isnan(score) else score   # a diverged evaluation cannot be selected over a finite one
        if 'selected' in rules and (value > best or 'selected' not in checkpoints):
            best = value
            checkpoints['selected'] = Checkpoint(step, score, {k: v.detach().clone() for k, v in model.state_dict().items()})
    if 'last' in rules:
        checkpoints['last'] = Checkpoint(total_steps, score, {k: v.detach().clone() for k, v in model.state_dict().items()})
    return FitResult(records, checkpoints)


def _recipe(run):
    """The Recipe a run trains with: the experiment's, the search cell the run names, or the winner of
    the run's (width, rung) in the winners parquet, rebuilt as the search built it."""
    experiment = run.experiment
    if experiment.search:
        return config.recipe_of(experiment.search, run.recipe)
    if experiment.recipe_from:
        winner = pl.read_parquet(experiment.recipe_from).filter(
            (pl.col('arch') == run.arch.name) & (pl.col('rung') == run.rung) & pl.col('winner'))
        if len(winner) != 1:
            raise ValueError(f'{experiment.recipe_from}: {len(winner)} winners for {run.arch.name} {run.rung}')
        return config.recipe_of(config.SEARCH, winner['recipe'][0])
    return experiment.recipe


def _read(benchmark, split, pos, neg):
    """(x, y) of one positive and one negative block of a split: raw float32 windows on the CPU, positives first."""
    x = np.concatenate([chunks.read_rows(f'{benchmark.pos_root}/{split}', pos),
                        chunks.read_rows(f'{benchmark.neg_root}/{split}', neg)])
    return torch.from_numpy(x).float(), torch.cat([torch.ones(pos.length), torch.zeros(neg.length)])


def _assert_rows(path, mine, **key):
    """Raise unless the rows of the persisted table at `path` under `key` equal this run's own arithmetic."""
    theirs = pl.read_parquet(path).filter(pl.all_horizontal(pl.col(column) == value for column, value in key.items()))
    ordered = lambda rows: sorted(rows, key=lambda row: sorted(row.items(), key=str))
    if ordered(theirs.to_dicts()) != ordered(mine):
        raise AssertionError(f'{path} differs from the blocks of this run under {key}:\n{theirs}\n{mine}')


def _git():
    """(commit hash, whether a tracked file differs from it) of the tree the run executes."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git = lambda *args: subprocess.run(['git', '-C', root, '--no-optional-locks', *args],
                                       capture_output=True, text=True).stdout.strip()
    return git('rev-parse', 'HEAD') or 'unknown', bool(git('status', '--porcelain', '--untracked-files=no'))


def _lap(clock, run, phase):
    """Print the wall time of one phase of a run to the job's log."""
    clock.append(time.time())
    print(f'[{config.target_name(run)}] {phase} {clock[-1] - clock[-2]:.1f} s', flush=True)


def run_one(run, out_dir, partitions_path, endpoints_path):
    """One run from its seed to its files; returns the content of run.json."""
    experiment, arch, benchmark, ladder = run.experiment, run.arch, run.experiment.benchmark, run.experiment.ladder
    clock = [time.time()]
    torch.manual_seed(run.seed)                     # the seed, then the head init: the same for every series
    model = build_classifier(arch)
    recipe = _recipe(run)

    # the blocks of this run, checked against the persisted tables before any shard is read
    pools = {split: {benchmark.name: {'pos': chunks.pool_rows(f'{benchmark.pos_root}/{split}'),
                                      'neg': chunks.pool_rows(f'{benchmark.neg_root}/{split}')}}
             for split in ('train',) + (('val3',) if experiment.scored_rules else ())}
    blocks = [row for row in chunks.partition_table([experiment], pools['train']) if row['partition'] == run.partition]
    _assert_rows(partitions_path, blocks, partition=run.partition)
    if experiment.scored_rules:
        endpoint = chunks.endpoint_table([benchmark], pools['val3'])
        _assert_rows(endpoints_path, endpoint, benchmark=benchmark.name)
    if run.init.rule == 'probe':
        candidates = config.milestones(arch, experiment.n_milestones)
    elif run.init.rule == 'last':
        candidates = (arch.last_step,)
    elif run.init.rule == 'oracle':
        with open(config.ORACLE) as handle:
            candidates = (json.load(handle)[arch.name]['step'],)
    else:
        candidates = ()
    absent = [config.milestone_path(arch, step) for step in candidates if not os.path.exists(config.milestone_path(arch, step))]
    if absent:
        raise FileNotFoundError(f'milestones not on disk: {absent}')

    block = {(row['half'], row['label']): chunks.Block(row['offset'], row['length'], row['stride']) for row in blocks}
    train = _read(benchmark, 'train', block['train', 'pos'], block['train', 'neg'])
    select = _read(benchmark, 'train', block['select', 'pos'], block['select', 'neg'])
    norm = fit_norm(train[0])
    _lap(clock, run, 'read')

    probe, milestone = {}, candidates[0] if candidates else None
    if run.init.rule == 'probe':
        probe = probe_milestones(arch, candidates, norm, train, select, ladder.probe_max_rows)
        milestone = selection.choose_milestone(probe)
    if milestone is not None:
        load_encoder(model, config.milestone_path(arch, milestone))
    model.to(DEVICE)
    _lap(clock, run, 'encoder')

    (x_train, y_train), (x_select, y_select) = [(norm(x).to(DEVICE), y.to(DEVICE)) for x, y in (train, select)]
    trained = model
    if recipe.freeze_encoder:                       # the readout on cached features
        trained, x_train, x_select = model.head, encode(model.encoder, x_train), encode(model.encoder, x_select)
    budgets = chunks.nested_budgets(ladder, run.rung)
    rules = tuple(dict.fromkeys(experiment.checkpoint_rules + experiment.scored_rules))
    result = fit(trained, (x_train, y_train), (x_select, y_select), recipe, budgets, rules,
                 torch.Generator().manual_seed(run.seed), benchmark.selection_metric)
    _lap(clock, run, 'fit')

    # the endpoint: the states of scored_rules on the val3 subset, after training, with nothing selected on it
    scored = []
    if experiment.scored_rules:
        x_end, y_end = _read(benchmark, 'val3', *(chunks.Block(row['offset'], row['length'], row['stride']) for row in endpoint))
        x_end = norm(x_end).to(DEVICE)
        if recipe.freeze_encoder:
            x_end = encode(model.encoder, x_end)
        for rule in experiment.scored_rules:
            trained.load_state_dict(result.checkpoints[rule].state)
            scored.append({'rule': rule, 'step': result.checkpoints[rule].step, 'subset': benchmark.endpoint,
                           **scoring.score_model(trained, None, x_end, y_end.numpy(), 'val3')})
        _lap(clock, run, 'score')

    # the files, written at the end and run.json last
    os.makedirs(out_dir, exist_ok=True)
    identity = {'experiment': experiment.name, 'benchmark': benchmark.name, 'arch': arch.name, 'init': run.init.name,
                'recipe': recipe.name, 'rung': run.rung, 'rung_labels': ladder.rungs[run.rung],
                'labels_spent': sum(row['length'] for row in blocks), 'rep': run.rep,
                'partition': run.partition, 'seed': run.seed}
    tables.write(f'{out_dir}/records.parquet', [{**identity, **record} for record in result.records], 'records')
    if probe:
        n_probe = [min(len(y), ladder.probe_max_rows) for _, y in (train, select)]
        tables.write(f'{out_dir}/probe.parquet',
                     [{**identity, 'step': step, 'auroc': auroc, 'n_train_rows': n_probe[0], 'n_select_rows': n_probe[1],
                       'chosen': step == milestone} for step, auroc in probe.items()], 'probe')
    for rule in experiment.checkpoint_rules:
        trained.load_state_dict(result.checkpoints[rule].state)
        frozen_ssl = recipe.freeze_encoder and milestone is not None        # then the file holds the head only
        state = trained.state_dict() if frozen_ssl or not recipe.freeze_encoder else model.state_dict()
        torch.save({'state': {k: v.cpu() for k, v in state.items()},
                    'milestone': config.milestone_path(arch, milestone) if frozen_ssl else None,
                    'arch': asdict(arch), 'norm': norm.save_stats(), 'step': result.checkpoints[rule].step,
                    'rule': rule, 'score': result.checkpoints[rule].score, 'identity': identity},
                   f'{out_dir}/ckpt_{rule}.pt')
    full = [record for record in result.records if record['is_full_budget']]
    selected_step = selection.select_step(result.records, budgets[-1], benchmark.selection_metric)
    git_hash, git_dirty = _git()
    row = {**identity, 'milestone_rule': run.init.rule, 'milestone_step': milestone,
           'head_lr': recipe.head_lr, 'encoder_lr': recipe.encoder_lr, 'weight_decay': recipe.weight_decay,
           'batch_size': min(recipe.batch_size, len(y_train)), 'total_steps': selection.last_step(full), 'n_evals': len(full),
           'selected_step': selected_step,
           'sel_auroc_selected': next(r['sel_auroc'] for r in full if r['step'] == selected_step),
           'sel_auroc_last': full[-1]['sel_auroc'], 'n_params': sum(p.numel() for p in model.parameters()),
           'wall_seconds': time.time() - clock[0],
           'device': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu',
           'git_hash': git_hash, 'git_dirty': git_dirty}
    tables.write(f'{out_dir}/run.parquet', [row], 'run')
    if scored:
        tables.write(f'{out_dir}/result.parquet', [{**row, **score} for score in scored], 'result')
    summary = {'config': {**config.resolved(run), 'recipe': asdict(recipe)},
               'chunk': blocks + (endpoint if experiment.scored_rules else []),
               'norm': {'means': norm.means.tolist(), 'stds': norm.stds.tolist()}}
    with open(f'{out_dir}/run.json.tmp', 'w') as handle:
        json.dump(summary, handle, indent=1)
    os.replace(f'{out_dir}/run.json.tmp', f'{out_dir}/run.json')
    _lap(clock, run, 'files')
    return summary
