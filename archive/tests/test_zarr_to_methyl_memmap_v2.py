"""
End-to-end tests for zarr_to_methyl_memmap_v2.py.

Verifies every step from Zarr → shards → LabeledMemmapDataset → DataLoader.

Zarr sourcing: uses the small prebuilt subset zarrs when they exist (gwf
targets cpg_{pos,neg}_subset_to_zarr); otherwise builds a bounded temp zarr
from the first N_FALLBACK_READS reads of the subset BAM. The full production
zarrs are deliberately NOT candidates: falling back to cpg_pos.zarr (21 GB)
once put a whole-dataset conversion inside this session fixture (2026-08-25,
~40 min at 18 GB RSS on the login node before it was killed).

Run:
    python -m pytest tests/test_zarr_to_methyl_memmap_v2.py -v -s
"""

import os
import glob
import tempfile

import numpy as np
import pytest
import torch
import yaml
import zarr

from scripts.bam_to_zarr import bam_to_zarr
from scripts.zarr_to_methyl_memmap_v2 import (
    zarr_to_methyl_memmap_v2,
    find_cpg_positions,
    extract_cpg_windows,
    build_rc_lookup,
)
from smrt_foundation.dataset import LabeledMemmapDataset

# ---------------------------------------------------------------------------
# Config & paths
# ---------------------------------------------------------------------------

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
ZARR_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', '01_processed', 'ssl_sets')
LABELED_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', '00_raw', 'labeled')
# Small subset artifacts ONLY; never fall back to the full production zarrs.
POS_ZARR_CANDIDATES = ['cpg_pos_subset.zarr']
NEG_ZARR_CANDIDATES = ['cpg_neg_subset.zarr']
POS_BAM_CANDIDATES = ['methylated_subset.bam', 'methylated_hifi_reads.bam']
NEG_BAM_CANDIDATES = ['unmethylated_subset.bam', 'unmethylated_hifi_reads.bam']
N_FALLBACK_READS = 200
CONTEXT = 32
SHARD_SIZE = 4096  # small for testing
SPLITS = ("train", "val1", "val2", "val3")
SPLIT_PCTS = {"val1_pct": 0.10, "val2_pct": 0.10, "val3_pct": 0.10}
SEED = 42


def _find_zarr(candidates):
    for name in candidates:
        path = os.path.join(ZARR_DIR, name)
        if os.path.exists(path):
            return path
    return None


def _zarr_or_build(zarr_candidates, bam_candidates, config, tmp_path_factory, label):
    """A subset zarr from disk, else a bounded temp zarr built from the BAM."""
    path = _find_zarr(zarr_candidates)
    if path is not None:
        return path
    for name in bam_candidates:
        bam = os.path.join(LABELED_DIR, name)
        if os.path.exists(bam):
            out = os.path.join(str(tmp_path_factory.mktemp(f"zarr_{label}")),
                               f"{label}.zarr")
            bam_to_zarr(bam_path=bam, zarr_path=out, n_reads=N_FALLBACK_READS,
                        optional_tags=[], config=config)
            return out
    pytest.skip(f"No {label} subset zarr in {ZARR_DIR} and no BAM in {LABELED_DIR}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def config():
    with open(CONFIG_PATH, 'r') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def pos_zarr(config, tmp_path_factory):
    return _zarr_or_build(POS_ZARR_CANDIDATES, POS_BAM_CANDIDATES,
                          config, tmp_path_factory, "pos")


@pytest.fixture(scope="session")
def neg_zarr(config, tmp_path_factory):
    return _zarr_or_build(NEG_ZARR_CANDIDATES, NEG_BAM_CANDIDATES,
                          config, tmp_path_factory, "neg")


@pytest.fixture(scope="session")
def pos_shards(pos_zarr, config, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("v2_pos"))
    zarr_to_methyl_memmap_v2(
        pos_zarr, out, config,
        context=CONTEXT, shard_size=SHARD_SIZE,
        seed=SEED, **SPLIT_PCTS,
    )
    return out


@pytest.fixture(scope="session")
def neg_shards(neg_zarr, config, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("v2_neg"))
    zarr_to_methyl_memmap_v2(
        neg_zarr, out, config,
        context=CONTEXT, shard_size=SHARD_SIZE,
        seed=SEED, **SPLIT_PCTS,
    )
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_all_shards(directory):
    paths = sorted(glob.glob(os.path.join(directory, "shard_*.npy")))
    if not paths:
        return np.empty((0,))
    return np.concatenate([np.load(p) for p in paths], axis=0)


def split_assignment(n_reads):
    """Mirror the builder's permutation_v1 split: 0=train, 1=val1, 2=val2, 3=val3.

    Must stay in lockstep with zarr_to_methyl_memmap_v2 (same RandomState seed,
    val fractions taken from the FRONT of the permutation)."""
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(n_reads)
    n_val = {k: int(n_reads * v) for k, v in SPLIT_PCTS.items()}
    split = np.zeros(n_reads, dtype=np.uint8)
    split[perm[:n_val['val1_pct']]] = 1
    split[perm[n_val['val1_pct']:n_val['val1_pct'] + n_val['val2_pct']]] = 2
    split[perm[n_val['val1_pct'] + n_val['val2_pct']:
               n_val['val1_pct'] + n_val['val2_pct'] + n_val['val3_pct']]] = 3
    return split


def get_first_train_read(zarr_path):
    """Return the data array and feature list of the first read the builder
    assigns to train that contains at least one CpG. Its first CpG produces
    train rows 0 (forward) and 1 (reverse)."""
    root = zarr.open(zarr_path, mode='r')
    indptr = root['indptr'][:]
    feats = root.attrs['features']
    seq_idx = feats.index('seq')
    split = split_assignment(len(indptr) - 1)
    for r in np.nonzero(split == 0)[0]:
        start, end = int(indptr[r]), int(indptr[r + 1])
        data = root['data'][start:end, :]
        if next(find_cpg_positions(data[:, seq_idx], CONTEXT), None) is not None:
            return data, feats
    pytest.skip("No train read with a CpG")


# ---------------------------------------------------------------------------
# Stage 1: CpG extraction correctness
# ---------------------------------------------------------------------------

class TestCpgExtraction:
    """Verify CpG window finding and counting."""

    def test_all_windows_have_cg_at_center(self, pos_shards):
        """Every shard row should have C=1, G=2 at the center."""
        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) == 0:
            pytest.skip("No data")

        pad = (CONTEXT - 2) // 2
        seq = all_data[:, :, 0]
        assert (seq[:, pad] == 1.0).all(), "Not all windows have C at center"
        assert (seq[:, pad + 1] == 2.0).all(), "Not all windows have G at center+1"

    def test_window_count_matches_zarr(self, pos_zarr, pos_shards, config):
        """Windows summed over all four splits should equal 2x the number of
        CpG sites found in Zarr (one forward + one reverse view per CpG)."""
        root = zarr.open(pos_zarr, mode='r')
        indptr = root['indptr'][:]
        z_data = root['data']
        feats = root.attrs['features']
        seq_idx = feats.index('seq')

        # Count CpG sites across all reads
        total_cpg = 0
        n_reads = len(indptr) - 1
        for r in range(n_reads):
            start, end = int(indptr[r]), int(indptr[r + 1])
            seq = z_data[start:end, seq_idx]
            total_cpg += sum(1 for _ in find_cpg_positions(seq, CONTEXT))

        total_windows = 0
        for split in SPLITS:
            data = load_all_shards(os.path.join(pos_shards, split))
            total_windows += len(data) if data.ndim == 3 else 0

        assert total_windows == 2 * total_cpg, (
            f"Expected 2 * {total_cpg} = {2*total_cpg} windows, got {total_windows}"
        )

    def test_forward_and_reverse_alternate(self, pos_shards):
        """Windows are written in pairs: fwd then rev. Both should have CG at center."""
        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) < 2:
            pytest.skip("Need at least 2 windows")

        pad = (CONTEXT - 2) // 2
        # Check pairs
        for i in range(0, min(20, len(all_data)), 2):
            fwd = all_data[i]
            rev = all_data[i + 1]
            # Both should have CG at center
            assert fwd[pad, 0] == 1.0 and fwd[pad + 1, 0] == 2.0, f"Fwd window {i} missing CG"
            assert rev[pad, 0] == 1.0 and rev[pad + 1, 0] == 2.0, f"Rev window {i+1} missing CG"


# ---------------------------------------------------------------------------
# Stage 2: Kinetics alignment
# ---------------------------------------------------------------------------

class TestKineticsAlignment:
    """Verify kinetics values match the Zarr source at correct positions."""

    def test_forward_kinetics_match_zarr(self, pos_zarr, pos_shards, config):
        """Forward view fi/fp should match Zarr fi/fp at [win_start:win_end]."""
        read_data, feats = get_first_train_read(pos_zarr)
        feature_idx = {f: feats.index(f) for f in ['seq', 'fi', 'fp', 'ri', 'rp']}

        seq = read_data[:, feature_idx['seq']]
        fi = read_data[:, feature_idx['fi']]
        fp = read_data[:, feature_idx['fp']]

        win_start, win_end, _, _ = next(find_cpg_positions(seq, CONTEXT))

        expected_fi = fi[win_start:win_end].astype(np.float16)
        expected_fp = fp[win_start:win_end].astype(np.float16)

        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) == 0:
            pytest.skip("No windows")

        fwd_row = all_data[0]
        np.testing.assert_array_equal(
            fwd_row[:, 1], expected_fi,
            err_msg="Forward fi doesn't match Zarr"
        )
        np.testing.assert_array_equal(
            fwd_row[:, 2], expected_fp,
            err_msg="Forward fp doesn't match Zarr"
        )

    def test_reverse_kinetics_match_zarr(self, pos_zarr, pos_shards, config):
        """Reverse view should have ri/rp from reverse-indexed positions, flipped."""
        read_data, feats = get_first_train_read(pos_zarr)
        feature_idx = {f: feats.index(f) for f in ['seq', 'fi', 'fp', 'ri', 'rp']}

        seq = read_data[:, feature_idx['seq']]
        ri = read_data[:, feature_idx['ri']]
        rp = read_data[:, feature_idx['rp']]

        _, _, rev_start, rev_end = next(find_cpg_positions(seq, CONTEXT))

        # Legacy: ri[L-win_end:L-win_start] then flip
        expected_ri = ri[rev_start:rev_end][::-1].astype(np.float16)
        expected_rp = rp[rev_start:rev_end][::-1].astype(np.float16)

        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) < 2:
            pytest.skip("Need at least 2 windows")

        rev_row = all_data[1]  # second row = reverse view
        np.testing.assert_array_equal(
            rev_row[:, 1], expected_ri,
            err_msg="Reverse ri doesn't match expected"
        )
        np.testing.assert_array_equal(
            rev_row[:, 2], expected_rp,
            err_msg="Reverse rp doesn't match expected"
        )

    def test_reverse_seq_is_rc_of_forward(self, pos_shards, config):
        """Reverse view sequence should be the reverse complement of forward."""
        token_map = config['data']['token_map']
        rc_map = config['data']['rc_map']
        rc_lookup = build_rc_lookup(token_map, rc_map)

        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) < 2:
            pytest.skip("Need at least 2 windows")

        for i in range(0, min(20, len(all_data)), 2):
            fwd_seq = all_data[i, :, 0].astype(np.uint8)
            rev_seq = all_data[i + 1, :, 0].astype(np.uint8)
            expected_rc = rc_lookup[fwd_seq][::-1]
            np.testing.assert_array_equal(
                rev_seq, expected_rc,
                err_msg=f"Rev seq at pair {i//2} is not RC of fwd"
            )


# ---------------------------------------------------------------------------
# Stage 3: Shard integrity
# ---------------------------------------------------------------------------

class TestShardIntegrity:
    """Verify shard format and metadata."""

    def test_shard_shape(self, pos_shards):
        """Each shard should have shape (N, context, 4)."""
        paths = sorted(glob.glob(os.path.join(pos_shards, "train", "shard_*.npy")))
        if not paths:
            pytest.skip("No shards")
        for p in paths:
            arr = np.load(p)
            assert arr.ndim == 3, f"Expected 3D, got {arr.ndim}D"
            assert arr.shape[1] == CONTEXT, f"Expected context={CONTEXT}, got {arr.shape[1]}"
            assert arr.shape[2] == 4, f"Expected 4 features, got {arr.shape[2]}"

    def test_mask_is_zero(self, pos_shards):
        """Mask channel (column 3) should be 0.0 for all positions."""
        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) == 0:
            pytest.skip("No data")
        assert (all_data[:, :, 3] == 0.0).all(), "Mask channel has non-zero values"

    def test_no_nan_inf(self, pos_shards):
        """No NaN or Inf values in shards."""
        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) == 0:
            pytest.skip("No data")
        assert np.isfinite(all_data).all(), "Found NaN or Inf in shards"

    def test_seq_tokens_valid(self, pos_shards):
        """Sequence tokens should be in {0, 1, 2, 3, 4}."""
        all_data = load_all_shards(os.path.join(pos_shards, "train"))
        if len(all_data) == 0:
            pytest.skip("No data")
        seq = all_data[:, :, 0]
        assert seq.min() >= 0.0, f"Seq token below 0: {seq.min()}"
        assert seq.max() <= 4.0, f"Seq token above 4: {seq.max()}"

    def test_schema_written(self, pos_shards):
        """Schema JSON should exist in each split dir and record the split."""
        import json
        for split in SPLITS:
            schema_path = os.path.join(pos_shards, split, "schema.json")
            assert os.path.exists(schema_path), f"Missing {schema_path}"
            with open(schema_path) as f:
                schema = json.load(f)
            assert schema["splits"]["scheme"] == "permutation_v1"
            assert schema["splits"]["seed"] == SEED

    def test_splits_partition_all_windows(self, pos_zarr, pos_shards, config):
        """The four splits should partition the windows: per-split counts sum
        to 2x the CpG total, so no read is duplicated or dropped."""
        root = zarr.open(pos_zarr, mode='r')
        indptr = root['indptr'][:]
        z_data = root['data']
        feats = root.attrs['features']
        seq_idx = feats.index('seq')

        total_cpg = 0
        for r in range(len(indptr) - 1):
            start, end = int(indptr[r]), int(indptr[r + 1])
            seq = z_data[start:end, seq_idx]
            total_cpg += sum(1 for _ in find_cpg_positions(seq, CONTEXT))

        counts = {}
        for split in SPLITS:
            data = load_all_shards(os.path.join(pos_shards, split))
            counts[split] = len(data) if data.ndim == 3 else 0

        assert sum(counts.values()) == 2 * total_cpg, (
            f"Split counts {counts} do not sum to 2 * total CpGs ({total_cpg})"
        )
        assert all(counts[s] > 0 for s in SPLITS), (
            f"Empty split produced: {counts}"
        )


# ---------------------------------------------------------------------------
# Stage 4: DataLoader integration
# ---------------------------------------------------------------------------

class TestDataLoaderIntegration:
    """Verify LabeledMemmapDataset loads shards correctly."""

    def test_dataset_loads(self, pos_shards, neg_shards):
        """LabeledMemmapDataset should instantiate without error."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(pos_shards, "train"),
            neg_dir=os.path.join(neg_shards, "train"),
        )
        assert len(ds) > 0, "Dataset is empty"

    def test_sample_shape(self, pos_shards, neg_shards):
        """Each sample should be (context, 4) float32 with a scalar label."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(pos_shards, "train"),
            neg_dir=os.path.join(neg_shards, "train"),
        )
        x, y = ds[0]
        assert x.shape == (CONTEXT, 4), f"Expected ({CONTEXT}, 4), got {x.shape}"
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32
        assert y.item() in (0.0, 1.0)

    def test_model_input_channels(self, pos_shards, neg_shards):
        """Verify the model's expected channel layout:
        x[...,0] = seq tokens, x[...,1:3] = kinetics, x[...,3] = mask."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(pos_shards, "train"),
            neg_dir=os.path.join(neg_shards, "train"),
        )
        x, _ = ds[0]

        # Seq tokens: integers 0-4
        seq = x[:, 0]
        assert seq.min() >= 0.0 and seq.max() <= 4.0, "Seq out of range"
        assert (seq == seq.int().float()).all(), "Seq tokens not integer-valued"

        # Kinetics: non-negative (raw uint8 values)
        kin = x[:, 1:3]
        assert kin.min() >= 0.0, "Negative kinetics"
        assert kin.max() <= 255.0, "Kinetics above uint8 range"

        # Mask: all zero
        mask = x[:, 3]
        assert (mask == 0.0).all(), "Mask not zero"

    def test_positive_label_is_one(self, pos_shards, neg_shards):
        """First pos_len samples should have label 1.0."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(pos_shards, "train"),
            neg_dir=os.path.join(neg_shards, "train"),
        )
        _, y = ds[0]
        assert y.item() == 1.0, f"First sample label should be 1.0, got {y.item()}"

    def test_negative_label_is_zero(self, pos_shards, neg_shards):
        """Samples after pos_len should have label 0.0."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(pos_shards, "train"),
            neg_dir=os.path.join(neg_shards, "train"),
        )
        _, y = ds[ds.pos_len]  # first negative sample
        assert y.item() == 0.0, f"First neg sample label should be 0.0, got {y.item()}"
