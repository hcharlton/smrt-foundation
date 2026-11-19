"""Which rows a run reads: the label blocks of the train pool and the endpoint subsets of val3.

A rung of n labels gives each replicate n / 4 training rows and min(n / 2, selection_cap) / 2 selection
rows per class. The stores hold their rows molecule by molecule, and windows of one molecule share its
kinetics, so what a set of rows is worth, for training as for scoring, is set by the molecules it covers.

Under the `spread` layout a block takes every k-th row: k is as large as the pool allows for the rung's
replicates and at most one molecule, so a budget of n labels is n windows of about n molecules until the
pool runs short. Under the `consecutive` layout k is 1 and a budget of n labels is the windows of a few
molecules. Replicates of one rung occupy disjoint regions of the pool; rungs start at its beginning and
overlap each other. The same blocks serve every width, init and recipe. An endpoint subset takes every
k-th row of the whole of val3.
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


def label_stride(ladder, rung, pool_rows, molecule_rows):
    """The stride of the label blocks of one class at one rung: 1 under the consecutive layout; under the
    spread layout as far as the pool allows for the rung's replicates, at most the rows of one molecule,
    lowered by one where even (endpoint_blocks says why). Raises where the pool cannot hold the replicates."""
    need = ladder.replicates[rung] * block_rows(ladder, rung)
    if need > pool_rows:
        raise ValueError(f'rung {rung}: {ladder.replicates[rung]} replicates need {need:,} rows of a class, the pool holds {pool_rows:,}')
    if ladder.layout == 'consecutive':
        return 1
    stride = min(pool_rows // need, molecule_rows)
    return stride if stride % 2 else stride - 1


def halves(ladder, rung, rep, stride=1):
    """The training block and the selection block of one replicate in one class: n / 4 rows, then the
    selection rows, every stride-th row of the replicate's own region of the pool."""
    n_train, n_select = ladder.rungs[rung] // 4, selection_rows(ladder, rung) // 2
    start = rep * block_rows(ladder, rung) * stride
    return Halves(Block(start, n_train, stride), Block(start + n_train * stride, n_select, stride))


def nested_budgets(ladder, rung):
    """The selection-half sizes of every rung up to this one, ascending and unique, total rows. A budget
    is a prefix of the selection half in each class."""
    return tuple(sorted({selection_rows(ladder, r) for r in ladder.rungs if ladder.rungs[r] <= ladder.rungs[rung]}))


def check_pool(ladder, pos_rows, neg_rows):
    """Raise if the replicates of any rung do not fit the pool of either class."""
    for rung in ladder.replicates:
        for pool in (pos_rows, neg_rows):
            label_stride(ladder, rung, pool, 1)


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
            pool = pools[benchmark.name]
            blocks = {'pos': halves(ladder, run.rung, run.rep, label_stride(ladder, run.rung, pool['pos'], benchmark.pos_molecule_rows)),
                      'neg': halves(ladder, run.rung, run.rep, label_stride(ladder, run.rung, pool['neg'], benchmark.neg_molecule_rows))}
            rows[run.partition] = [
                {'partition': run.partition, 'benchmark': benchmark.name, 'layout': ladder.layout, 'rung': run.rung,
                 'rung_labels': ladder.rungs[run.rung], 'rep': run.rep, 'half': half, 'label': label,
                 'root': f'{root}/train', 'offset': getattr(blocks[label], half).offset,
                 'stride': getattr(blocks[label], half).stride, 'length': getattr(blocks[label], half).length,
                 'pool_rows': pool[label]}
                for half in Halves._fields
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
    """Raise if two blocks of one (benchmark, layout, rung, label) overlap, or if a block leaves its pool."""
    groups = {}
    for row in rows:
        groups.setdefault((row['benchmark'], row['layout'], row['rung'], row['label']), []).append(row)
    for key, group in groups.items():
        group.sort(key=lambda row: row['offset'])
        for row, following in zip(group, group[1:] + [None]):
            end = row['offset'] + (row['length'] - 1) * row['stride'] + 1          # one past the last row of the block
            if end > (following['offset'] if following else row['pool_rows']):
                raise ValueError(f'{key}: block {row["partition"]} {row["half"]} ends at row {end:,}, past '
                                 + (f'the start of {following["partition"]} {following["half"]}' if following
                                    else f'the pool of {row["pool_rows"]:,} rows'))
