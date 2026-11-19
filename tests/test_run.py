"""training.run_one from the seed to the files, on generated shards: a fine-tuned run, a frozen SSL
run, a frozen random run, the two reference inits, one search cell and one run on consecutive label blocks."""
import json
import os
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch

from smrt_foundation import chunks, config, scoring, tables, training

STABLE = replace(config.STABLE, batch_size=8, min_steps=12, max_steps=12, n_evals=4, first_eval_step=2)
FROZEN = replace(config.FROZEN, batch_size=8, min_steps=12, max_steps=12, n_evals=4, first_eval_step=2)
LADDER = config.Ladder(rungs={'40': 40, '80': 80}, replicates={'40': 3, '80': 2}, probe_max_rows=16)
GRID = config.SearchGrid(max_lr=(1e-3,), weight_decay=(0, 0.02), batch_size=(8,), steps=12, first_eval_step=2,
                         rungs=('40',), replicates=(1, 2))


def write_split(folder, n, positive, seed, shard=48):
    """A split of one class: n raw windows in shards of 48 rows, a higher first kinetics code at the
    centre of a positive, padding at the end of every third row."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 32, 4), dtype=np.float16)
    x[..., 0], x[..., 1:3] = rng.integers(0, 4, (n, 32)), rng.integers(0, 60, (n, 32, 2))
    x[:, 12:20, 1] += 60 * positive
    x[::3, 28:, 3] = 1
    x[::3, 28:, 1:3] = 0
    os.makedirs(folder)
    for i, start in enumerate(range(0, n, shard)):
        np.save(f'{folder}/shard_{i:05d}.npy', x[start:start + shard])


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    """The store, three milestones, the oracle json, the two persisted tables and six finished runs."""
    root = tmp_path_factory.mktemp('world')
    for label, positive, sizes in (('pos', 1, (400, 64)), ('neg', 0, (500, 96))):
        for split, n in zip(('train', 'val3'), sizes):
            write_split(f'{root}/{label}/{split}', n, positive, seed=len(label) + n)
    arch = config.Arch('d32_L2', 32, 2, 2, encoder_dir=f'{root}/encoder', last_step=30_000)
    os.makedirs(f'{root}/encoder/checkpoints')
    for step in config.milestones(arch, 3):
        torch.manual_seed(step)
        torch.save({'encoder_state_dict': training.build_classifier(arch).encoder.state_dict()}, config.milestone_path(arch, step))
    with open(f'{root}/oracle.json', 'w') as handle:
        json.dump({'d32_L2': {'step': 20_000}}, handle)

    benchmark = config.Benchmark('toy', f'{root}/pos', f'{root}/neg', 'balanced_1m', 'auroc', 3, 3, endpoint_rows=40)
    common = {'widths': ('d32_L2',), 'n_milestones': 3}
    finetune = config.Experiment('toy_finetune', benchmark, STABLE, (config.RANDOM, config.SSL, config.SSL_LAST, config.SSL_ORACLE),
                                 LADDER, scored_rules=config.BOTH, **common)
    frozen = config.Experiment('toy_frozen', benchmark, FROZEN, (config.SSL, config.SSL_LAST, config.SSL_ORACLE, config.RANDOM),
                               LADDER, scored_rules=config.BOTH, **common)
    search = config.Experiment('toy_search', benchmark, STABLE, (config.RANDOM,), LADDER, rungs=GRID.rungs, search=GRID,
                               checkpoint_rules=(), scored_rules=(), **common)
    consecutive = config.Experiment('toy_consecutive', benchmark, STABLE, (config.SSL,), replace(LADDER, layout='consecutive'),
                                    rungs=('40',), checkpoint_rules=(), scored_rules=config.BOTH, **common)

    patch = pytest.MonkeyPatch()
    patch.setitem(config.ARCHS, 'd32_L2', arch)
    patch.setattr(config, 'ORACLE', f'{root}/oracle.json')
    pools = {split: {'toy': {'pos': chunks.pool_rows(f'{root}/pos/{split}'), 'neg': chunks.pool_rows(f'{root}/neg/{split}')}}
             for split in ('train', 'val3')}
    partitions, endpoints = f'{root}/partitions.parquet', f'{root}/endpoints.parquet'
    pl.DataFrame(chunks.partition_table([finetune, frozen, search, consecutive], pools['train'])).write_parquet(partitions)
    pl.DataFrame(chunks.endpoint_table([benchmark], pools['val3'])).write_parquet(endpoints)

    runs = {'ft_ssl': config.Run(finetune, arch, config.SSL, '80', 1, 'stable'),
            'fz_ssl': config.Run(frozen, arch, config.SSL, '80', 1, 'frozen'),
            'fz_random': config.Run(frozen, arch, config.RANDOM, '40', 0, 'frozen'),
            'ft_last': config.Run(finetune, arch, config.SSL_LAST, '40', 0, 'stable'),
            'ft_oracle': config.Run(finetune, arch, config.SSL_ORACLE, '40', 0, 'stable'),
            'cell': config.Run(search, arch, config.RANDOM, '40', 2, 'lr1em3_wd0.02_bs8'),
            'ft_consecutive': config.Run(consecutive, arch, config.SSL, '40', 0, 'stable')}
    final_states, real_fit = {}, training.fit

    def spy(*args, **kwargs):                       # keeps the final-step state, which a run does not write
        result = real_fit(*args, **kwargs)
        final_states[len(final_states)] = result.checkpoints.get('last')
        return result

    patch.setattr(training, 'fit', spy)
    summaries = {name: training.run_one(run, f'{root}/runs/{name}', partitions, endpoints) for name, run in runs.items()}
    patch.setattr(training, 'fit', real_fit)
    last = dict(zip(runs, final_states.values()))
    yield {'root': str(root), 'runs': runs, 'summaries': summaries, 'last': last, 'partitions': partitions,
           'endpoints': endpoints, 'benchmark': benchmark, 'arch': arch}
    patch.undo()


def table(world, name, which):
    return pl.read_parquet(f"{world['root']}/runs/{name}/{which}.parquet")


def endpoint_rows(world):
    """The endpoint subset read apart from run_one: every third row of each class of val3 (64 and 96 rows)."""
    b = world['benchmark']
    pos, neg = chunks.Block(0, 20, 3), chunks.Block(0, 20, 3)                  # 64 // 20 = 3; 96 // 20 = 4, lowered to 3
    assert chunks.endpoint_blocks(b, b.endpoint, 64, 96) == (pos, neg)
    x = np.concatenate([chunks.read_rows(f'{b.pos_root}/val3', pos), chunks.read_rows(f'{b.neg_root}/val3', neg)])
    return x, np.r_[np.ones(20), np.zeros(20)]


def test_files_of_a_run_and_run_json_last(world):
    expected = {'ft_ssl': {'records.parquet', 'probe.parquet', 'ckpt_selected.pt', 'run.parquet', 'result.parquet', 'run.json'},
                'fz_ssl': {'records.parquet', 'probe.parquet', 'ckpt_selected.pt', 'run.parquet', 'result.parquet', 'run.json'},
                'fz_random': {'records.parquet', 'ckpt_selected.pt', 'run.parquet', 'result.parquet', 'run.json'},
                'ft_last': {'records.parquet', 'ckpt_selected.pt', 'run.parquet', 'result.parquet', 'run.json'},
                'ft_oracle': {'records.parquet', 'ckpt_selected.pt', 'run.parquet', 'result.parquet', 'run.json'},
                'cell': {'records.parquet', 'run.parquet', 'run.json'},       # a search cell: no checkpoint, no result
                'ft_consecutive': {'records.parquet', 'probe.parquet', 'run.parquet', 'result.parquet', 'run.json'}}   # scored, not saved
    for name, files in expected.items():
        folder = f"{world['root']}/runs/{name}"
        assert set(os.listdir(folder)) == files, name
        times = {f: os.stat(f'{folder}/{f}').st_mtime_ns for f in files}
        assert times['run.json'] == max(times.values()), name
        with open(f'{folder}/run.json') as handle:
            assert json.load(handle) == world['summaries'][name]


def test_every_table_carries_the_identity_and_the_partition_key(world):
    partitions = pl.read_parquet(world['partitions'])
    for name, run in world['runs'].items():
        for which in ('records', 'run') + (('result',) if name != 'cell' else ()) + (('probe',) if name.endswith('_ssl') else ()):
            frame = table(world, name, which)
            assert dict(frame.schema) == tables.SCHEMAS[which]
            identity = frame.select(tables.IDENTITY).unique()
            assert identity.height == 1 and identity['partition'][0] == run.partition and identity['seed'][0] == 42 + run.rep
            blocks = partitions.filter(pl.col('partition') == run.partition)
            assert blocks.height == 4 and blocks['length'].sum() == identity['labels_spent'][0] == identity['rung_labels'][0]
    assert world['runs']['ft_ssl'].partition == world['runs']['fz_ssl'].partition == 'toy/spread/n80/r01'


def test_label_blocks_of_the_two_layouts(world):
    """A spread run reads every third row of its region (one generated molecule is 3 rows; 400 and 500 rows per
    class leave room), a consecutive run adjacent rows; both are the rows of the partition table."""
    blocks = lambda name: {(row['half'], row['label']): (row['offset'], row['stride'], row['length'])
                           for row in world['summaries'][name]['chunk'] if 'half' in row}
    assert blocks('ft_last') == {('train', 'pos'): (0, 3, 10), ('train', 'neg'): (0, 3, 10),
                                 ('select', 'pos'): (30, 3, 10), ('select', 'neg'): (30, 3, 10)}
    assert blocks('ft_consecutive') == {('train', 'pos'): (0, 1, 10), ('train', 'neg'): (0, 1, 10),
                                        ('select', 'pos'): (10, 1, 10), ('select', 'neg'): (10, 1, 10)}
    assert blocks('ft_ssl')[('train', 'pos')] == (120, 3, 20)                 # rung 80, replicate 1: 1 x 40 rows x 3
    assert world['runs']['ft_last'].partition == 'toy/spread/n40/r00' and world['runs']['ft_consecutive'].partition == 'toy/consecutive/n40/r00'
    spread, adjacent = table(world, 'ft_last', 'run').row(0, named=True), table(world, 'ft_consecutive', 'run').row(0, named=True)
    assert spread['labels_spent'] == adjacent['labels_spent'] == 40 and table(world, 'ft_consecutive', 'result').height == 2


def test_run_row(world):
    for name, (rule, step) in {'fz_random': ('none', None), 'ft_last': ('last', 30_000), 'ft_oracle': ('oracle', 20_000), 'cell': ('none', None)}.items():
        row = table(world, name, 'run').row(0, named=True)
        assert (row['milestone_rule'], row['milestone_step']) == (rule, step), name
        assert row['total_steps'] == 12 and row['batch_size'] == 8 and row['device'] == 'cpu' and row['wall_seconds'] > 0
    cell = table(world, 'cell', 'run').row(0, named=True)
    assert (cell['recipe'], cell['head_lr'], cell['encoder_lr'], cell['weight_decay']) == ('lr1em3_wd0.02_bs8', 1e-3, 1e-3, 0.02)
    records = table(world, 'cell', 'records').filter('is_full_budget')
    assert cell['selected_step'] in records['step'].to_list() and cell['n_evals'] == records.height
    assert cell['sel_auroc_selected'] == records['sel_auroc'].max() and cell['sel_auroc_last'] == records.sort('step')['sel_auroc'][-1]


def test_nested_budgets_in_the_records(world):
    records = table(world, 'ft_ssl', 'records')                               # rung 80: the budgets of rungs 40 and 80
    assert sorted(records['budget_rows'].unique()) == [20, 40]
    assert records.filter('is_full_budget')['budget_rows'].unique().to_list() == [40]
    assert records.height == 2 * records['step'].n_unique()


def test_result_rows_equal_the_reloaded_checkpoint(world):
    x, labels = endpoint_rows(world)
    scored = ('step', 'split', 'n_rows', 'n_pos', 'prevalence', 'auroc', 'auprc', 'accuracy', 'loss')
    for name in ('ft_ssl', 'fz_ssl', 'fz_random'):
        folder = f"{world['root']}/runs/{name}"
        result = table(world, name, 'result')
        assert result['rule'].to_list() == ['selected', 'last'] and result['subset'].unique().to_list() == ['balanced_1m']
        assert (result['n_rows'][0], result['n_pos'][0], result['split'][0]) == (40, 20, 'val3')
        run_row = table(world, name, 'run').row(0, named=True)
        assert all(result[column].to_list() == [value, value] for column, value in run_row.items())   # the run row, then the score
        selected = scoring.score(f'{folder}/ckpt_selected.pt', x, labels, 'val3')
        row = result.row(0, named=True)
        assert selected['rule'] == 'selected' and all(row[c] == pytest.approx(selected[c], abs=1e-9) for c in scored)
        # the final step is scored and not written: the test saves it in the checkpoint format and scores the file
        final = world['last'][name]
        checkpoint = torch.load(f'{folder}/ckpt_selected.pt', weights_only=False)
        state = final.state if name != 'fz_random' else {**checkpoint['state'], **{f'head.{k}': v for k, v in final.state.items()}}
        torch.save({**checkpoint, 'state': state, 'rule': 'last', 'step': final.step}, f"{world['root']}/last_{name}.pt")
        last = scoring.score(f"{world['root']}/last_{name}.pt", x, labels, 'val3')
        row = result.row(1, named=True)
        assert last['step'] == 12 and all(row[c] == pytest.approx(last[c], abs=1e-9) for c in scored)


def test_checkpoint_contents(world):
    load = lambda name: torch.load(f"{world['root']}/runs/{name}/ckpt_selected.pt", weights_only=False)
    full, head, random_frozen = load('ft_ssl'), load('fz_ssl'), load('fz_random')
    keys = set(training.build_classifier(world['arch']).state_dict())
    assert set(full['state']) == keys and full['milestone'] is None
    assert set(head['state']) == {'0.weight', '0.bias', '2.weight', '2.bias'}                   # a frozen SSL run stores the head
    chosen = table(world, 'fz_ssl', 'run')['milestone_step'][0]
    assert head['milestone'] == config.milestone_path(world['arch'], chosen)
    assert set(random_frozen['state']) == keys and random_frozen['milestone'] is None           # a frozen random run the classifier
    for checkpoint, name in ((full, 'ft_ssl'), (head, 'fz_ssl')):
        assert checkpoint['rule'] == 'selected' and checkpoint['identity']['partition'] == 'toy/spread/n80/r01'
        assert checkpoint['step'] == table(world, name, 'run')['selected_step'][0]
        assert checkpoint['norm']['norm_means'].tolist() == world['summaries'][name]['norm']['means']


def test_probe_table_only_for_the_budgeted_init_and_equal_across_recipes(world):
    fine_tuned, frozen = table(world, 'ft_ssl', 'probe'), table(world, 'fz_ssl', 'probe')
    columns = ['step', 'auroc', 'n_train_rows', 'n_select_rows', 'chosen']
    assert fine_tuned.select(columns).equals(frozen.select(columns))          # one partition and width: one probe
    assert fine_tuned['step'].to_list() == [10_000, 20_000, 30_000] and fine_tuned['chosen'].sum() == 1
    assert fine_tuned['n_train_rows'][0] == fine_tuned['n_select_rows'][0] == 16
    chosen = fine_tuned.filter('chosen')
    assert chosen['step'][0] == table(world, 'ft_ssl', 'run')['milestone_step'][0]
    assert chosen['auroc'][0] == fine_tuned['auroc'].max()


def test_run_json(world):
    summary = world['summaries']['ft_ssl']
    assert set(summary) == {'config', 'chunk', 'norm'}
    assert summary['config']['recipe']['name'] == 'stable' and summary['config']['partition'] == 'toy/spread/n80/r01'
    blocks = pl.read_parquet(world['partitions']).filter(pl.col('partition') == 'toy/spread/n80/r01').to_dicts()
    ends = pl.read_parquet(world['endpoints']).to_dicts()
    assert summary['chunk'] == blocks + ends
    assert world['summaries']['cell']['config']['recipe']['name'] == 'lr1em3_wd0.02_bs8'
    assert len(world['summaries']['cell']['chunk']) == 4                      # a search cell reads no endpoint


def test_a_wrong_or_missing_table_stops_the_run_before_any_shard_is_read(world, tmp_path, monkeypatch):
    def no_read(*args):
        raise RuntimeError('a shard was read')

    monkeypatch.setattr(chunks, 'read_rows', no_read)
    run = world['runs']['ft_last']
    moved = pl.read_parquet(world['partitions']).with_columns(
        pl.when((pl.col('partition') == run.partition) & (pl.col('half') == 'select')).then(pl.col('offset') + 1).otherwise(pl.col('offset')).alias('offset'))
    moved.write_parquet(tmp_path / 'moved.parquet')
    with pytest.raises(AssertionError, match='differs from the blocks'):
        training.run_one(run, tmp_path / 'out', tmp_path / 'moved.parquet', world['endpoints'])
    with pytest.raises(FileNotFoundError):
        training.run_one(run, tmp_path / 'out', tmp_path / 'absent.parquet', world['endpoints'])
    shorter = pl.read_parquet(world['endpoints']).with_columns(pl.col('length') - 1)
    shorter.write_parquet(tmp_path / 'shorter.parquet')
    with pytest.raises(AssertionError, match='differs from the blocks'):
        training.run_one(run, tmp_path / 'out', world['partitions'], tmp_path / 'shorter.parquet')
    assert not os.path.exists(tmp_path / 'out')


def test_a_run_without_scored_rules_never_opens_val3(world, tmp_path, monkeypatch):
    real = chunks.read_rows
    opened = []
    monkeypatch.setattr(chunks, 'read_rows', lambda split_dir, block: (opened.append(split_dir), real(split_dir, block))[1])
    training.run_one(world['runs']['cell'], tmp_path / 'cell', world['partitions'], tmp_path / 'no_endpoints.parquet')
    assert opened and all(path.endswith('/train') for path in opened)
    assert sorted(os.listdir(tmp_path / 'cell')) == ['records.parquet', 'run.json', 'run.parquet']
    rerun, first = pl.read_parquet(tmp_path / 'cell' / 'records.parquet'), table(world, 'cell', 'records')
    assert rerun.equals(first)                                                # the same run twice: the same records


def test_a_missing_milestone_stops_the_run(world, tmp_path, monkeypatch):
    arch = replace(world['arch'], last_step=40_000)                          # step_40000.pt was never written
    run = replace(world['runs']['ft_last'], arch=arch)
    monkeypatch.setitem(config.ARCHS, 'd32_L2', arch)
    with pytest.raises(FileNotFoundError, match='step_40000'):
        training.run_one(run, tmp_path / 'out', world['partitions'], world['endpoints'])
