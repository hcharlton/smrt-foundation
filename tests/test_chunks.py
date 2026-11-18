"""The label blocks of smrt_foundation/chunks.py: the arithmetic of the halves, the pool checks, the
shard reader and the two persisted tables."""
import numpy as np
import pytest

from smrt_foundation import chunks, config
from smrt_foundation.chunks import Block

# rows per class of the stores, from the shard headers (2026-11-17)
TRAIN = {'cpg': {'pos': 74_823_594, 'neg': 225_620_658}, 'm6a': {'pos': 8_243_025, 'neg': 55_594_048}}
VAL3 = {'cpg': {'pos': 10_700_024, 'neg': 32_201_798}, 'm6a': {'pos': 1_176_515, 'neg': 7_934_333}}


def test_block_arithmetic():
    ladder = config.LADDER
    rows = {rung: (ladder.rungs[rung] // 4, chunks.selection_rows(ladder, rung) // 2, chunks.block_rows(ladder, rung))
            for rung in ('1k', '1M', '3M', '5M')}
    assert rows == {'1k': (250, 250, 500), '1M': (250_000, 250_000, 500_000),
                    '3M': (750_000, 500_000, 1_250_000), '5M': (1_250_000, 500_000, 1_750_000)}
    assert chunks.selection_rows(ladder, '1M') == 500_000                      # below the cap
    assert chunks.selection_rows(ladder, '3M') == chunks.selection_rows(ladder, '5M') == 1_000_000
    assert chunks.halves(ladder, '1k', 7) == (Block(3_500, 250), Block(3_750, 250))


@pytest.mark.parametrize('rung', list(config.LADDER.rungs))
def test_halves_are_adjacent_and_replicates_disjoint(rung):
    ladder = config.LADDER
    previous_end = 0
    for rep in range(ladder.replicates[rung]):
        train, select = chunks.halves(ladder, rung, rep)
        assert train.offset == previous_end and select.offset == train.offset + train.length
        previous_end = select.offset + select.length
    assert previous_end == ladder.replicates[rung] * chunks.block_rows(ladder, rung)


def test_nested_budgets_are_the_smaller_rungs():
    ladder = config.LADDER
    assert chunks.nested_budgets(ladder, '1k') == (500,)
    assert chunks.nested_budgets(ladder, '10k') == (500, 1_000, 1_500, 2_500, 5_000)
    top = chunks.nested_budgets(ladder, '5M')
    assert top == chunks.nested_budgets(ladder, '3M') + ()                     # 3M and 5M share 1,000,000
    assert list(top) == sorted(set(top)) and top[-1] == chunks.selection_rows(ladder, '5M') and len(top) == 12


def test_check_pool_on_the_real_pool_sizes():
    chunks.check_pool(config.LADDER, *TRAIN['cpg'].values())
    chunks.check_pool(config.LADDER_M6A, *TRAIN['m6a'].values())
    with pytest.raises(ValueError, match='5M'):                                 # five replicates need 8,750,000 positives
        chunks.check_pool(config.LADDER, *TRAIN['m6a'].values())


def test_pool_rows_and_read_rows_across_shards(tmp_path):
    rows = np.arange(100 * 32 * 4, dtype=np.float16).reshape(100, 32, 4)
    for i, start in enumerate(range(0, 100, 30)):                               # shards of 30, 30, 30, 10 rows
        np.save(tmp_path / f'shard_{i:05d}.npy', rows[start:start + 30])
    assert chunks.pool_rows(tmp_path) == 100
    for block in (Block(0, 100), Block(25, 10), Block(29, 62), Block(60, 40), Block(95, 5), Block(30, 30)):
        read = chunks.read_rows(tmp_path, block)
        assert read.dtype == np.float16 and np.array_equal(read, rows[block.offset:block.offset + block.length])
    # every stride-th row; with a stride of 31 no row of the block falls in the second shard
    for block in (Block(0, 34, 3), Block(5, 10, 7), Block(29, 3, 31), Block(1, 4, 30), Block(99, 1, 9)):
        wanted = [block.offset + i * block.stride for i in range(block.length)]
        assert np.array_equal(chunks.read_rows(tmp_path, block), rows[wanted]), block
    for block in (Block(95, 6), Block(0, 35, 3), Block(90, 2, 11)):
        with pytest.raises(ValueError, match='leaves the pool'):
            chunks.read_rows(tmp_path, block)
    with pytest.raises(FileNotFoundError):
        chunks.pool_rows(tmp_path / 'absent')


def test_endpoint_blocks_are_spread_over_the_pool():
    # stride = pool rows // block rows, lowered by one where even: 10,700,024 // 500,000 = 21; 32,201,798 // 500,000 = 64 -> 63
    cpg = chunks.endpoint_blocks(config.CPG, 'balanced_1m', *VAL3['cpg'].values())
    assert cpg == (Block(0, 500_000, 21), Block(0, 500_000, 63))
    # 1,000,000 x 1,176,515 / 9,110,848 = 129,133.42; 1,176,515 // 129,133 = 9; 7,934,333 // 870,867 = 9
    m6a = chunks.endpoint_blocks(config.M6A, 'natural_1m', *VAL3['m6a'].values())
    assert m6a == (Block(0, 129_133, 9), Block(0, 870_867, 9))
    for blocks, pools in ((cpg, VAL3['cpg']), (m6a, VAL3['m6a'])):
        for block, pool in zip(blocks, pools.values()):
            last = block.offset + (block.length - 1) * block.stride
            assert block.stride % 2 == 1                                       # odd: both strand views of the 5mC rows
            assert 0.97 * pool <= last < pool                                  # inside the pool and reaching its end
    assert [(b.length, b.stride) for b in chunks.endpoint_blocks(config.CPG, 'balanced_1m', 600_000, 2_000_000)] == [(500_000, 1), (500_000, 3)]


def test_partition_table_on_the_real_pool_sizes():
    rows = chunks.partition_table(config.EXPERIMENTS.values(), TRAIN)
    assert len(rows) == 1_684 and all(value is not None for row in rows for value in row.values())
    partitions = {row['partition'] for row in rows}
    assert sum(p.startswith('cpg/') for p in partitions) == 217 and sum(p.startswith('m6a/') for p in partitions) == 204
    assert len({(row['partition'], row['half'], row['label']) for row in rows}) == len(rows)       # the key
    ladders = {'cpg': config.LADDER, 'm6a': config.LADDER_M6A}
    for row in rows:
        block = getattr(chunks.halves(ladders[row['benchmark']], row['rung'], row['rep']), row['half'])
        assert (row['offset'], row['length'], 1) == block                      # label blocks are consecutive rows
        assert row['partition'] == f"{row['benchmark']}/n{row['rung']}/r{row['rep']:02d}"
        assert row['pool_rows'] == TRAIN[row['benchmark']][row['label']] and row['root'].endswith('/train')
    example = next(row for row in rows if (row['partition'], row['half'], row['label']) == ('cpg/n1k/r07', 'select', 'pos'))
    assert (example['offset'], example['length'], example['pool_rows'], example['rung_labels']) == (3_750, 250, 74_823_594, 1_000)
    spent = {row['partition']: 0 for row in rows}
    for row in rows:
        spent[row['partition']] += row['length']
    assert spent['cpg/n3M/r00'] == 2_500_000 and spent['cpg/n5M/r00'] == 3_500_000 and spent['cpg/n1k/r00'] == 1_000


def test_endpoint_table():
    rows = chunks.endpoint_table([config.CPG, config.M6A], VAL3)
    assert len(rows) == 4 and all(value is not None for row in rows for value in row.values())
    assert [(r['benchmark'], r['subset'], r['label'], r['offset'], r['stride'], r['length']) for r in rows] == [
        ('cpg', 'balanced_1m', 'pos', 0, 21, 500_000), ('cpg', 'balanced_1m', 'neg', 0, 63, 500_000),
        ('m6a', 'natural_1m', 'pos', 0, 9, 129_133), ('m6a', 'natural_1m', 'neg', 0, 9, 870_867)]
    assert list(rows[0]) == ['benchmark', 'subset', 'label', 'root', 'offset', 'stride', 'length', 'pool_rows']
    assert all(r['root'].endswith('/val3') and r['pool_rows'] == VAL3[r['benchmark']][r['label']] for r in rows)


def test_check_disjoint():
    rows = chunks.partition_table(config.EXPERIMENTS.values(), TRAIN)
    chunks.check_disjoint(rows)
    moved = [dict(row) for row in rows]
    target = next(row for row in moved if (row['partition'], row['half'], row['label']) == ('cpg/n1k/r07', 'select', 'pos'))
    target['offset'] -= 1                                                       # now one row inside the training half
    with pytest.raises(ValueError, match='cpg/n1k/r07'):
        chunks.check_disjoint(moved)
    short = [dict(row, pool_rows=6_900_000) if row['benchmark'] == 'm6a' else dict(row) for row in rows]
    with pytest.raises(ValueError, match='the pool'):                           # the fourth 5M replicate ends at row 7,000,000
        chunks.check_disjoint(short)
