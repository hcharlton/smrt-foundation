import torch
import polars as pl
import glob
import os
import numpy as np
from collections import OrderedDict
from torch.utils.data import Dataset, Sampler

class ChunkedRandomSampler(Sampler):
    def __init__(self, data_source, chunk_size, shuffle_within=True):
        self.num_samples = len(data_source)
        self.chunk_size = chunk_size
        self.shuffle_within = shuffle_within

    def __iter__(self):
        chunks = [range(i, min(i + self.chunk_size, self.num_samples)) 
                  for i in range(0, self.num_samples, self.chunk_size)]
        
        for chunk_idx in torch.randperm(len(chunks)).tolist():
            chunk = chunks[chunk_idx]
            if self.shuffle_within:
                for idx in torch.randperm(len(chunk)).tolist():
                    yield chunk[idx]
            else:
                yield from chunk

    def __len__(self):
        return self.num_samples


class ShardedMemmapDataset(Dataset):
    def __init__(self, data_dir, cache_size=100, limit=0):
        expanded_dir = os.path.expandvars(data_dir)
        self.shard_paths = sorted(glob.glob(os.path.join(expanded_dir, "*.npy")))
        first_shard = np.load(self.shard_paths[0], mmap_mode='r')
        self.shard_size = first_shard.shape[0]
        last_shard = np.load(self.shard_paths[-1], mmap_mode='r')
        self.full_len = ((len(self.shard_paths) - 1) * self.shard_size) + last_shard.shape[0]
        self.len = self.full_len if limit == 0 else min(self.full_len, limit)
        self.cache_size = cache_size
        self.memmaps = OrderedDict()

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.len:
            raise IndexError(f"Index {idx} out of range")
        shard_idx = idx // self.shard_size
        local_idx = idx % self.shard_size
        if shard_idx not in self.memmaps:
            if len(self.memmaps) >= self.cache_size:
                self.memmaps.popitem(last=False)
            self.memmaps[shard_idx] = np.load(self.shard_paths[shard_idx], mmap_mode='r')
        else:
            self.memmaps.move_to_end(shard_idx)
        # return torch.from_numpy(np.array(self.memmaps[shard_idx][local_idx])).bfloat16()
        return torch.from_numpy(np.array(self.memmaps[shard_idx][local_idx])).float()

class LabeledMemmapDataset(Dataset):
    def __init__(self, pos_dir, neg_dir, norm_fn=None, cache_size=100, limit=0, balance=True,
                 offset=0):
        self.pos_paths = sorted(glob.glob(os.path.join(os.path.expandvars(pos_dir), "*.npy")))
        self.neg_paths = sorted(glob.glob(os.path.join(os.path.expandvars(neg_dir), "*.npy")))
        # A wrong path must fail loudly: a silently empty dataset trains and
        # evaluates on nothing and only surfaces at metric compute.
        if not self.pos_paths:
            raise FileNotFoundError(f"No .npy shards in pos_dir: {pos_dir}")
        if not self.neg_paths:
            raise FileNotFoundError(f"No .npy shards in neg_dir: {neg_dir}")

        def get_stats(p):
            if not p: return 0, 0
            sz = np.load(p[0], mmap_mode='r').shape[0]
            return (len(p) - 1) * sz + np.load(p[-1], mmap_mode='r').shape[0], sz
        if balance:
            n_pos_shards, n_neg_shards = len(self.pos_paths), len(self.neg_paths)
            self.pos_paths = self.pos_paths[:min(n_pos_shards, n_neg_shards)]
            self.neg_paths = self.neg_paths[:min(n_pos_shards, n_neg_shards)]
            
        pos_full, self.pos_sz = get_stats(self.pos_paths)
        neg_full, self.neg_sz = get_stats(self.neg_paths)

        # `offset` skips the first `offset` rows of EACH class (sorted shard
        # order) before the limit split, so replicate r can train on a chunk
        # disjoint from replicates 0..r-1. A short pool must fail loudly here:
        # silently shrinking or redistributing would overlap the chunks.
        if offset > 0:
            if limit <= 0:
                raise ValueError("offset > 0 requires a positive limit")
            need_pos = limit // 2
            need_neg = limit - need_pos
            if offset + need_pos > pos_full or offset + need_neg > neg_full:
                raise ValueError(
                    f"offset {offset} + requested {limit} exceeds the pool "
                    f"(pos {pos_full}, neg {neg_full})")
        self.offset = offset
        pos_avail, neg_avail = pos_full - offset, neg_full - offset

        if limit > 0:
            self.pos_len = min(pos_avail, limit // 2 + max(0, limit - limit // 2 - neg_avail))
            self.neg_len = min(neg_avail, limit - self.pos_len)
            self.pos_len = min(pos_avail, limit - self.neg_len)
        else:
            self.pos_len, self.neg_len = pos_avail, neg_avail
            
        self.len = self.pos_len + self.neg_len
        self.cache_size = cache_size
        self.norm_fn = norm_fn
        self.memmaps = None 
        self.cache_hits = 0
        self.cache_misses = 0

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if not 0 <= idx < self.len: 
            raise IndexError(idx)
            
        if self.memmaps is None:
            self.memmaps = OrderedDict()

        is_pos = idx < self.pos_len
        paths, sz = (self.pos_paths, self.pos_sz) if is_pos else (self.neg_paths, self.neg_sz)
        shard_idx, local_idx = divmod(self.offset + (idx if is_pos else idx - self.pos_len), sz)
        cache_key = (is_pos, shard_idx)
        
        if cache_key not in self.memmaps:
            self.cache_misses += 1
            if len(self.memmaps) >= self.cache_size: 
                self.memmaps.popitem(last=False)
            self.memmaps[cache_key] = np.load(paths[shard_idx], mmap_mode='r')
        else:
            self.cache_hits += 1
            self.memmaps.move_to_end(cache_key)
            
        x = torch.from_numpy(np.array(self.memmaps[cache_key][local_idx])).float()
        y = torch.tensor(1.0 if is_pos else 0.0, dtype=torch.float32)
        
        if self.norm_fn:
            x = self.norm_fn(x)
        return x, y

def compute_log_normalization_stats(df, features, epsilon=1):
    def clean(col):
        return df[col].explode().fill_null(0).cast(pl.Float32).clip(lower_bound=0).log1p()
    means = {col: clean(col).mean() for col in features}
    stds = {col: clean(col).std() for col in features}
    return means, stds

class PairedGapMemmapDataset(Dataset):
    """Frozen SSL pair validation set with known gap distances.

    Loads positive pairs from a directory written by
    `scripts/build_ssl_pair_val.py`. Each pair is a (view1, view2) tuple
    of non-overlapping `target_len`-base windows from the same molecule,
    separated by a known number of real (non-pad) bases. The integer gap
    label is exposed alongside the views so the eval loop can compute
    per-gap top-k accuracy / cosine-sim correlation without any extra
    bookkeeping.

    Directory layout (mirrors the build script):
        <data_dir>/
            pairs/
                shard_00000.npy    # shape (shard_size, 2, T, n_features) float16
                shard_00001.npy
                ...
            gaps.npy                # shape (N_total,) int32
            metadata.yaml           # gaps used, target_len, source, etc.

    Args:
        data_dir: Path to the val set directory.
        norm_fn: Optional normalization callable (e.g. KineticsNorm). When
            provided it is applied independently to view1 and view2 — same
            semantics as `LabeledMemmapDataset.norm_fn`.
        cache_size: Max number of shard memmaps held open at once. LRU.
        gap_filter: Optional iterable of gap_bp values to restrict the
            dataset to (useful for evaluating one gap at a time without
            loading the rest). When None, all pairs are exposed.
        limit: If > 0, cap the total number of pairs returned.

    `__getitem__(idx)` returns `(view1, view2, gap_bp)` where view1 and
    view2 are float tensors of shape `(target_len, n_features)` and
    `gap_bp` is a Python int.
    """

    def __init__(self, data_dir, norm_fn=None, cache_size=100, gap_filter=None, limit=0):
        self.data_dir = os.path.expandvars(data_dir)
        self.pairs_dir = os.path.join(self.data_dir, "pairs")
        self.shard_paths = sorted(glob.glob(os.path.join(self.pairs_dir, "*.npy")))
        if not self.shard_paths:
            raise FileNotFoundError(f"No pair shards found in {self.pairs_dir}")

        # Load gap sidecar.
        gaps_path = os.path.join(self.data_dir, "gaps.npy")
        if not os.path.exists(gaps_path):
            raise FileNotFoundError(f"Missing gaps sidecar at {gaps_path}")
        self.gaps_all = np.load(gaps_path)

        # Compute shard sizes from the actual files (last shard may be partial).
        first_shard = np.load(self.shard_paths[0], mmap_mode='r')
        self.shard_size = int(first_shard.shape[0])
        last_shard = np.load(self.shard_paths[-1], mmap_mode='r')
        full_len = (len(self.shard_paths) - 1) * self.shard_size + int(last_shard.shape[0])
        if full_len != len(self.gaps_all):
            raise ValueError(
                f"Pair count mismatch: {full_len} pairs in shards but "
                f"{len(self.gaps_all)} entries in gaps.npy. Build script "
                f"or directory has been corrupted."
            )

        # Apply gap filter (and optional limit) to derive the index list
        # this dataset actually exposes. Original (unfiltered) shard
        # offsets stay in self.gaps_all so the cache key arithmetic is
        # straightforward.
        if gap_filter is not None:
            mask = np.isin(self.gaps_all, np.asarray(list(gap_filter), dtype=np.int32))
            self.indices = np.nonzero(mask)[0]
        else:
            self.indices = np.arange(full_len, dtype=np.int64)
        if limit and limit > 0:
            self.indices = self.indices[:limit]

        self.cache_size = cache_size
        self.norm_fn = norm_fn
        self.memmaps = OrderedDict()

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.indices):
            raise IndexError(f"Index {idx} out of range")
        true_idx = int(self.indices[idx])
        shard_idx, local_idx = divmod(true_idx, self.shard_size)
        if shard_idx not in self.memmaps:
            if len(self.memmaps) >= self.cache_size:
                self.memmaps.popitem(last=False)
            self.memmaps[shard_idx] = np.load(self.shard_paths[shard_idx], mmap_mode='r')
        else:
            self.memmaps.move_to_end(shard_idx)
        pair = np.array(self.memmaps[shard_idx][local_idx])  # (2, T, C)
        v1 = torch.from_numpy(pair[0]).float()
        v2 = torch.from_numpy(pair[1]).float()
        if self.norm_fn is not None:
            v1 = self.norm_fn(v1)
            v2 = self.norm_fn(v2)
        return v1, v2, int(self.gaps_all[true_idx])

    @property
    def gaps(self):
        """Per-sample gap labels for the *exposed* (post-filter) indices.

        Convenience for downstream batch-stratified evaluators that need
        to know each sample's gap without calling `__getitem__`.
        """
        return self.gaps_all[self.indices]


class PairedViewDataset(Dataset):
    """Wrap any Dataset that yields a single tensor and return (view1, view2).

    For SimCLR-style contrastive pretraining. On each __getitem__ call, the
    inner dataset is read once (one disk/memmap hit), then `policy(x)` is
    invoked, returning a pair of independently-augmented views of the same
    sample. Each pair shares the same underlying read — that shared origin
    is what makes them a positive in the contrastive task.

    The inner dataset is expected to return either a bare tensor `[T, C]`
    or a tuple whose first element is such a tensor; if a labelled dataset
    is passed by mistake the label is dropped (contrastive SSL discards
    labels during pretraining).

    The `policy` object must be callable with a single tensor argument and
    must return a `(view1, view2)` tuple. See
    `smrt_foundation.augment.AugmentationPolicy` for the canonical
    implementation.

    Usage:
        inner = ShardedMemmapDataset(ssl_memmap_path, limit=200_000)
        policy = AugmentationPolicy(target_len=32, ...)
        ds = PairedViewDataset(inner, policy=policy, norm_fn=ssl_norm)
        dl = DataLoader(ds, batch_size=512, num_workers=8, pin_memory=True)

    If `norm_fn` is provided it is applied to the raw sample *before* the
    augmentation policy. That matches the convention in ssl_26 / ssl_29
    (KineticsNorm applied dataset-side) and means augmentations operate in
    z-scored space, where a kinetic value of 0 = per-channel mean.
    """

    def __init__(self, inner: Dataset, policy, norm_fn=None):
        self.inner = inner
        self.policy = policy
        self.norm_fn = norm_fn

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        x = self.inner[idx]
        if isinstance(x, (tuple, list)):
            x = x[0]
        if self.norm_fn is not None:
            x = self.norm_fn(x)
        v1, v2 = self.policy(x)
        return v1, v2


class NormedDataset(Dataset):
    """Thin wrapper that applies a normalization callable to each sample,
    plus an optional random crop down to `crop_len` along the time axis.

    Expects `inner[idx]` to return a Tensor (not a `(x, y)` tuple). When
    `crop_len` is set and the sample is longer along axis 0, a random
    contiguous window of length `crop_len` is taken — this is how
    short-context SSL runs train on native-length (~4096 bp) reads
    without the model's PositionalEncoding buffer hitting a shape
    mismatch. ssl_29 set the precedent ("random cropping from 4096->128").
    """

    def __init__(self, inner, norm_fn, crop_len=None):
        self.inner = inner
        self.norm_fn = norm_fn
        self.crop_len = crop_len

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        sample = self.norm_fn(self.inner[idx])
        if self.crop_len is not None and sample.shape[0] > self.crop_len:
            start = int(torch.randint(0, sample.shape[0] - self.crop_len + 1, (1,)).item())
            sample = sample[start:start + self.crop_len]
        return sample
