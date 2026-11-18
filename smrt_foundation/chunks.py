"""Which rows a run reads: the label blocks of the train pool and the endpoint subsets of val3.

A rung of n labels gives each replicate n / 4 training rows and min(n / 2, selection_cap) / 2 selection
rows per class, consecutive in shard order. Replicates of one rung are disjoint; rungs start at the
beginning of the pool and overlap each other. The same blocks serve every width, init and recipe.

The label blocks are consecutive rows on purpose: a budget of n labels is the windows of a few molecules.
The endpoint is the opposite case. Windows of one molecule share its kinetics, so the precision of a
score is set by the number of molecules it covers, and an endpoint subset takes every k-th row of the
whole split instead of its first rows.
"""
import glob
import os
from typing import NamedTuple

import numpy as np

from smrt_foundation import config

class Block(NamedTuple):
    """Rows of one class in shard order: `length` rows from `offset`, every `stride`-th one."""
    offset: int
    length: int
    stride: int = 1


Halves = NamedTuple('Halves', train=Block, select=Block)


def selection_rows(ladder, rung):
    """Rows of the selection half, total over both classes."""
    return min(ladder.rungs[rung] // 2, ladder.selection_cap)


def block_rows(ladder, rung):
    """Rows one replicate takes per class: its training half and its selection half."""
    return ladder.rungs[rung] // 4 + selection_rows(ladder, rung) // 2


def halves(ladder, rung, rep):
    start, n_train = rep * block_rows(ladder, rung), ladder.rungs[rung] // 4
    return Halves(Block(start, n_train), Block(start + n_train, selection_rows(ladder, rung) // 2))


def nested_budgets(ladder, rung):
    """The selection-half sizes of every rung up to this one, ascending and unique, total rows. A budget
    is a prefix of the selection half in each class."""
    return tuple(sorted({selection_rows(ladder, r) for r in ladder.rungs if ladder.rungs[r] <= ladder.rungs[rung]}))


def check_pool(ladder, pos_rows, neg_rows):
    """Raise if the last replicate of any rung leaves the pool."""
    for rung, count in ladder.replicates.items():
        need = count * block_rows(ladder, rung)
        if need > min(pos_rows, neg_rows):
            raise ValueError(f'rung {rung}: {count} replicates need {need:,} rows per class, '
                             f'the pool holds {pos_rows:,} positive and {neg_rows:,} negative')


def _shards(split_dir):
    paths = sorted(glob.glob(os.path.join(split_dir, '*.npy')))
    if not paths:
        raise FileNotFoundError(f'no .npy shards in {split_dir}')
    return paths


def pool_rows(split_dir):
    """Rows of one class of one split, from two shard headers: every shard before the last has the
    rows of the first (reading all headers of the m6A negatives takes over a minute)."""
    paths = _shards(split_dir)
    return (len(paths) - 1) * np.load(paths[0], mmap_mode='r').shape[0] + np.load(paths[-1], mmap_mode='r').shape[0]


def read_rows(split_dir, block):
    """The rows of one block as float16 [length, context, features], sliced across shards: rows
    offset, offset + stride, ... of the pool."""
    paths = _shards(split_dir)
    size = np.load(paths[0], mmap_mode='r').shape[0]
    stop = block.offset + (block.length - 1) * block.stride + 1          # one past the last row read
    parts = []
    for i in range(block.offset // size, min((stop - 1) // size, len(paths) - 1) + 1):
        skipped = max(-(-(i * size - block.offset) // block.stride), 0)  # rows of the block before this shard
        first = block.offset + skipped * block.stride
        parts.append(np.load(paths[i], mmap_mode='r')[first - i * size:stop - i * size:block.stride])
    rows = np.concatenate(parts)
    if len(rows) != block.length:
        raise ValueError(f'{split_dir}: block {block} leaves the pool ({len(rows):,} rows read)')
    return rows


def endpoint_blocks(benchmark, kind, pos_rows, neg_rows):
    """(positive block, negative block) of a val3 subset, each spread over its whole pool: balanced_1m
    takes half of endpoint_rows per class, natural_1m the split's own prevalence. A block is every k-th
    row from row 0, k = pool rows // block rows, lowered by one where even: the 5mC store alternates
    the forward and the reverse view of a site row by row, and an odd stride takes both equally."""
    total = benchmark.endpoint_rows
    n_pos = {'balanced_1m': total // 2, 'natural_1m': round(total * pos_rows / (pos_rows + neg_rows))}[kind]
    strides = [max(pool // length, 1) for pool, length in ((pos_rows, n_pos), (neg_rows, total - n_pos))]
    pos_stride, neg_stride = [stride if stride % 2 else stride - 1 for stride in strides]
    return Block(0, n_pos, pos_stride), Block(0, total - n_pos, neg_stride)


def partition_table(experiments, pools):
    """One row per (partition, half, label) for every partition the experiments use. `pools` is
    {benchmark: {'pos': rows, 'neg': rows}} of the train split."""
    rows = {}
    for experiment in experiments:
        benchmark, ladder = experiment.benchmark, experiment.ladder
        for run in config.runs(experiment):
            if run.partition in rows:
                continue
            blocks = halves(ladder, run.rung, run.rep)
            rows[run.partition] = [
                {'partition': run.partition, 'benchmark': benchmark.name, 'rung': run.rung,
                 'rung_labels': ladder.rungs[run.rung], 'rep': run.rep, 'half': half, 'label': label,
                 'root': f'{root}/train', 'offset': block.offset, 'length': block.length,
                 'pool_rows': pools[benchmark.name][label]}
                for half, block in zip(Halves._fields, blocks)
                for label, root in (('pos', benchmark.pos_root), ('neg', benchmark.neg_root))]
    return [row for partition in rows.values() for row in partition]


def endpoint_table(benchmarks, pools):
    """One row per (benchmark, subset, label). `pools` is {benchmark: {'pos': rows, 'neg': rows}} of val3."""
    rows = []
    for benchmark in benchmarks:
        pool = pools[benchmark.name]
        blocks = endpoint_blocks(benchmark, benchmark.endpoint, pool['pos'], pool['neg'])
        for label, root, block in zip(('pos', 'neg'), (benchmark.pos_root, benchmark.neg_root), blocks):
            rows.append({'benchmark': benchmark.name, 'subset': benchmark.endpoint, 'label': label,
                         'root': f'{root}/val3', 'offset': block.offset, 'stride': block.stride,
                         'length': block.length, 'pool_rows': pool[label]})
    return rows


def check_disjoint(rows):
    """Raise if two blocks of one (benchmark, rung, label) overlap, or if a block leaves its pool."""
    groups = {}
    for row in rows:
        groups.setdefault((row['benchmark'], row['rung'], row['label']), []).append(row)
    for key, group in groups.items():
        group.sort(key=lambda row: row['offset'])
        for row, following in zip(group, group[1:] + [None]):
            end = row['offset'] + row['length']
            if end > (following['offset'] if following else row['pool_rows']):
                raise ValueError(f'{key}: block {row["partition"]} {row["half"]} ends at row {end:,}, past '
                                 + (f'the start of {following["partition"]} {following["half"]}' if following
                                    else f'the pool of {row["pool_rows"]:,} rows'))
