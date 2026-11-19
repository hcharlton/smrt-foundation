# archive/smrt_foundation/dataset_retired.py
"""Dataset classes retired from smrt_foundation/dataset.py on 2026-11-19 (the compute-layer redesign).

Nothing live constructs these (archive/README.md, section "2026-11 compute-layer redesign"):

  BalancedChunkedSampler    round-robin chunked sampler over a ConcatDataset of several sources; its only
                            importer was its own test, archive/tests/test_balanced_chunked_sampler.py
  LegacyMethylDataset       the parquet-based CpG dataset of the first supervised trainers; no importer

The classes are copied verbatim. The imports below are those of the live module on the day of the move;
this file is not maintained with it.
"""
import torch
import polars as pl
import glob
import os
import numpy as np
import pyarrow.parquet as pq
from collections import OrderedDict
from pathlib import Path
from torch.utils.data import Dataset, IterableDataset, Sampler


class BalancedChunkedSampler(Sampler):
    """Round-robin chunked sampler over a `ConcatDataset` of multiple sources.

    Each source contributes an equal share of the sampler's output (1/N of
    `sum(source_lengths)` for N sources). When a source is smaller than its
    quota, its chunk list is re-shuffled and cycled until the quota is met,
    so the larger source is never under-exposed and the smaller source is
    over-sampled rather than padded with repeats.

    Within each source, indices are emitted in groups of `chunk_size` before
    switching to the next source. That preserves the sequential-shard I/O
    speedup that `ChunkedRandomSampler` exploits (memmap reads stay
    contiguous within a shard before the OS page cache has to evict it).

    Args:
        source_lengths: iterable of int. Per-source dataset lengths in the
            same order they were passed to `ConcatDataset`. Source i
            occupies indices [sum(source_lengths[:i]), sum(source_lengths[:i+1])).
        chunk_size: size of each contiguous index group emitted before the
            sampler switches to the next source.
        shuffle_within: shuffle indices within each chunk.
    """

    def __init__(self, source_lengths, chunk_size, shuffle_within=True):
        self.source_lengths = list(source_lengths)
        self.chunk_size = chunk_size
        self.shuffle_within = shuffle_within
        self.total_len = sum(self.source_lengths)
        self.offsets = []
        cum = 0
        for L in self.source_lengths:
            self.offsets.append(cum)
            cum += L

    def __len__(self):
        return self.total_len

    def __iter__(self):
        n = len(self.source_lengths)
        per_source = [self.total_len // n] * n
        for i in range(self.total_len % n):
            per_source[i] += 1
        streams = [
            self._source_stream(self.offsets[i], self.source_lengths[i], per_source[i])
            for i in range(n)
        ]
        active = [True] * n
        while any(active):
            for i in range(n):
                if not active[i]:
                    continue
                emitted = 0
                while emitted < self.chunk_size:
                    try:
                        yield next(streams[i])
                        emitted += 1
                    except StopIteration:
                        active[i] = False
                        break

    def _source_stream(self, offset, length, target):
        emitted = 0
        while emitted < target:
            n_chunks = (length + self.chunk_size - 1) // self.chunk_size
            chunk_order = torch.randperm(n_chunks).tolist()
            for ci in chunk_order:
                start = ci * self.chunk_size
                end = min(start + self.chunk_size, length)
                indices = list(range(offset + start, offset + end))
                if self.shuffle_within:
                    perm = torch.randperm(len(indices)).tolist()
                    indices = [indices[j] for j in perm]
                for idx in indices:
                    if emitted >= target:
                        return
                    yield idx
                    emitted += 1


class LegacyMethylDataset(IterableDataset):
    def __init__(self, data_path, means, stds, context, restrict_row_groups=100, single_strand=False, inference=False, norm=True):
        super().__init__()
        self.data_path = Path(data_path)
        self.means, self.stds = means, stds
        self.context = context
        self.single_strand = single_strand
        self.inference = inference
        self.restrict = restrict_row_groups
        self.norm = norm

        self.kin_feats = ['fi', 'fp', 'ri', 'rp']
        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
        self.comp_map = torch.tensor([3, 2, 1, 0, 4], dtype=torch.long)

        try:
            meta = pq.read_metadata(self.data_path)
            self.n_groups = meta.num_row_groups
            use_groups = min(self.restrict, self.n_groups) if self.restrict else self.n_groups

            # fast row count
            n_rows = sum(meta.row_group(i).num_rows for i in range(use_groups))
            self.len = n_rows * (2 if single_strand else 1)
        except Exception:
            print(f'Failed to read parquet: {self.data_path}')
            self.n_groups, self.len = 0, 0

    def __len__(self):
        return self.len

    def _process_batch(self, df):
        seq_arr = np.stack(df['seq'].str.split("").list.eval(pl.element().replace_strict(self.vocab, default=4)).to_numpy())
        seq_t = torch.tensor(seq_arr, dtype=torch.long)

        kin_list = []
        for k in self.kin_feats:
            if self.norm:
                raw = np.nan_to_num(df[k].to_numpy(), nan=0.0).astype(np.float32)
                np.clip(raw, 0, None, out=raw)
                vals = (np.log1p(raw) - self.means[k]) / (self.stds[k] + 0.1)
            else:
                vals = df[k].to_numpy()
            kin_list.append(vals)
        kin_t = torch.tensor(np.stack(kin_list, axis=1), dtype=torch.float)

        mask = torch.zeros((seq_t.shape[0], seq_t.shape[1], 1), dtype=torch.float)
        labels = torch.tensor(df['label'].to_numpy(), dtype=torch.long) if not self.inference else None

        if self.inference:
            r_names, pos = df['read_name'].to_list(), df['cg_pos'].to_list()

        fwd_data = torch.cat([seq_t.unsqueeze(-1).to(torch.float), kin_t[:, 0:2].permute(0, 2, 1), mask], dim=2)

        rev_data = None
        if self.single_strand:
            rev_seq_t = torch.flip(self.comp_map[seq_t], dims=[1])
            rev_kin = torch.flip(kin_t[:, 2:4], dims=[2]).permute(0, 2, 1)
            rev_data = torch.cat([rev_seq_t.unsqueeze(-1).to(torch.float), rev_kin, mask], dim=2)

        for i in range(len(df)):
            item_fwd = {'data': fwd_data[i].clone()}
            if labels is not None: item_fwd['label'] = labels[i]
            
            if self.inference:
                item_fwd['metadata'] = {'read_name': r_names[i], 'position': pos[i], 'strand': 'fwd' if self.single_strand else 'ds'}
            yield item_fwd

            if rev_data is not None:
                item_rev = {'data': rev_data[i].clone()}
                if labels is not None: item_rev['label'] = labels[i]
                
                if self.inference:
                    item_rev['metadata'] = {'read_name': r_names[i], 'position': pos[i], 'strand': 'rev'}
                yield item_rev
    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        valid_groups = min(self.restrict, self.n_groups) if self.restrict else self.n_groups
        indices = np.arange(valid_groups)

        if worker:
            indices = np.array_split(indices, worker.num_workers)[worker.id]

        pqf = pq.ParquetFile(self.data_path)
        for i in indices:
            # array cast
            df = pl.from_arrow(pqf.read_row_group(i)).with_columns([
                pl.col(c).list.to_array(self.context) for c in self.kin_feats
            ])
            yield from self._process_batch(df)
