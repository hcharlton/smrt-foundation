"""
End-to-end fidelity tests for the BAM -> Zarr -> CpG memmap pipeline
(scripts/bam_to_zarr.py, then scripts/zarr_to_methyl_memmap_v3.py).

Verifies that the kinetics features surrounding every CpG site in the
original BAM reads are faithfully transferred through the intermediate
Zarr representation and into the final sharded numpy output, using the
BAM tag data as the independent oracle.

This file owns the BAM-anchored checks: BAM -> Zarr fidelity, the split
routing and the structure of the shards, BAM -> shard end-to-end, extractor
unit tests on hand-built reads, and the DataLoader-vs-BAM comparison. The
physical check of the two strand views on real reads (each base beside its
own kinetics) is tests/test_strand_views.py.

The builder writes a four-way train/val1/val2/val3 read-level split, emits
one (forward, reverse) window pair per CpG whose BOTH windows fit, always
reverse-complements the sequence of the reverse view, and stores raw values
only (normalization is the dataloader's job by design). The reverse view
carries the reverse-strand kinetics as stored: PacBio writes ri / rp from
the last base to the first (element j belongs to forward position L-1-j),
so the slice ri[L-win_end:L-win_start] is already in the order of the
reverse-complemented window and is not flipped
(tracking/indexing_bug_v3.md, defect A).

All pipeline parameters (context, features, etc.) are read from
configs/data.yaml so the tests stay correct when configuration changes.
"""

import glob
import json
import os

import numpy as np
import pysam
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.bam_to_zarr import bam_to_zarr, _process_read
from scripts.zarr_to_methyl_memmap_v3 import (
    zarr_to_methyl_memmap_v3,
    extract_cpg_windows,
    find_cpg_positions,
    build_rc_lookup,
)
from smrt_foundation.dataset import LabeledMemmapDataset

import zarr

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
LABELED_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', '00_raw', 'labeled')

# Accepted BAM filenames in order of preference (subset first for speed)
POS_BAM_CANDIDATES = ['methylated_subset.bam', 'methylated_hifi_reads.bam']
NEG_BAM_CANDIDATES = ['unmethylated_subset.bam', 'unmethylated_hifi_reads.bam']

N_TEST_READS = 50
SPLITS = ("train", "val1", "val2", "val3")
FEATURE_ORDER = ['seq', 'fi', 'fp', 'ri', 'rp']
FEATURE_IDX = {f: i for i, f in enumerate(FEATURE_ORDER)}
N_OUT_FEATURES = 4  # rows are [seq, kin1, kin2, mask]

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _find_bam(candidates):
    """Return the first existing BAM path from a list of candidates."""
    for name in candidates:
        path = os.path.join(LABELED_DIR, name)
        if os.path.exists(path):
            return path
    pytest.skip(
        f"No BAM file found in {LABELED_DIR}. "
        f"Tried: {candidates}"
    )


@pytest.fixture(scope="session")
def config():
    with open(CONFIG_PATH, 'r') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def seq_map(config):
    return config['data']['token_map']


@pytest.fixture(scope="session")
def context(config):
    return config['cpg_pipeline']['context']


@pytest.fixture(scope="session")
def rc_lookup(config):
    return build_rc_lookup(config['data']['token_map'], config['data']['rc_map'])


@pytest.fixture(scope="session")
def sample_bam():
    """Path to methylated (positive) BAM."""
    return _find_bam(POS_BAM_CANDIDATES)


@pytest.fixture(scope="session")
def sample_bam_neg():
    """Path to unmethylated (negative) BAM."""
    return _find_bam(NEG_BAM_CANDIDATES)


@pytest.fixture(scope="session")
def zarr_dir(sample_bam, config, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("zarr"))
    zarr_path = os.path.join(out, "test.zarr")
    bam_to_zarr(
        bam_path=sample_bam,
        zarr_path=zarr_path,
        n_reads=N_TEST_READS,
        optional_tags=[],
        config=config,
    )
    return zarr_path


@pytest.fixture(scope="session")
def memmap_dir(zarr_dir, config, context, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("memmap"))
    zarr_to_methyl_memmap_v3(
        zarr_dir, out, config,
        context=context, shard_size=4096,
    )
    return out


# --- Negative (unmethylated) pipeline for the dataloader tests ---

@pytest.fixture(scope="session")
def zarr_dir_neg(sample_bam_neg, config, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("zarr_neg"))
    zarr_path = os.path.join(out, "test_neg.zarr")
    bam_to_zarr(
        bam_path=sample_bam_neg,
        zarr_path=zarr_path,
        n_reads=N_TEST_READS,
        optional_tags=[],
        config=config,
    )
    return zarr_path


@pytest.fixture(scope="session")
def memmap_dir_neg(zarr_dir_neg, config, context, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("memmap_neg"))
    zarr_to_methyl_memmap_v3(
        zarr_dir_neg, out, config,
        context=context, shard_size=4096,
    )
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_all_shards(directory):
    """Load and concatenate all shard .npy files from a directory."""
    paths = sorted(glob.glob(os.path.join(directory, "shard_*.npy")))
    if not paths:
        return np.empty((0,))
    return np.concatenate([np.load(p) for p in paths], axis=0)


def load_all_splits(base_dir):
    """Concatenate the shard rows of every split under base_dir."""
    parts = [load_all_shards(os.path.join(base_dir, s)) for s in SPLITS]
    parts = [p for p in parts if p.ndim == 3]
    if not parts:
        return np.empty((0,))
    return np.concatenate(parts, axis=0)


def bam_reads_to_list(bam_path, n_reads, tags):
    """Extract the first n_reads valid reads from a BAM as dicts."""
    reads = []
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for i, read in enumerate(bam):
            if n_reads and i >= n_reads:
                break
            rd = _process_read(read, tags)
            if rd is not None:
                reads.append(rd)
    return reads


def _read_data_from_bam(rd, seq_map):
    """One BAM read dict -> an (L, 5) float32 array in FEATURE_ORDER,
    mirroring the column view the builder takes of the zarr."""
    lookup = np.zeros(128, dtype=np.uint8)
    for base, val in seq_map.items():
        if len(base) == 1:
            lookup[ord(base)] = val
    seq_tokens = lookup[np.frombuffer(
        rd['data']['seq'].upper().encode('ascii'), dtype=np.uint8)]
    cols = [seq_tokens.astype(np.float32)]
    for f in FEATURE_ORDER[1:]:
        cols.append(np.array(rd['data'][f], dtype=np.float32))
    return np.stack(cols, axis=1)


def _collect_expected_windows_from_bam(bam_path, n_reads, config, rc_lookup):
    """Extract all CpG window rows (fwd + rev, in builder order) directly
    from a BAM file via the same extractor the builder uses. The data path
    (BAM tags, no zarr) is independent; TestBamToZarr covers the zarr hop.

    Returns an (N, context, 4) float16 array.
    """
    seq_map = config['data']['token_map']
    context = config['cpg_pipeline']['context']
    tags = ['seq', 'qual'] + sorted(config['data']['kinetics_features'])

    rows = []
    for rd in bam_reads_to_list(bam_path, n_reads, tags):
        read_data = _read_data_from_bam(rd, seq_map)
        for fwd_row, rev_row in extract_cpg_windows(
                read_data, FEATURE_IDX, context, rc_lookup):
            rows.append(fwd_row)
            rows.append(rev_row)

    if not rows:
        return np.empty((0, context, N_OUT_FEATURES), dtype=np.float16)
    return np.stack(rows)


def _sort_samples(arr):
    """Lexicographic sort of an (N, ...) array by flattened rows."""
    flat = arr.reshape(arr.shape[0], -1)
    return arr[np.lexsort(flat[:, ::-1].T)]


# ---------------------------------------------------------------------------
# Stage 1: BAM -> Zarr fidelity
# ---------------------------------------------------------------------------

class TestBamToZarr:
    """Verify that the Zarr store faithfully captures BAM read data."""

    def test_zarr_has_expected_arrays(self, zarr_dir):
        root = zarr.open(zarr_dir, mode='r')
        assert 'data' in root
        assert 'indptr' in root
        assert 'features' in root.attrs

    def test_read_count_matches(self, zarr_dir, sample_bam, config):
        root = zarr.open(zarr_dir, mode='r')
        indptr = root['indptr'][:]
        n_zarr_reads = len(indptr) - 1

        tags = ['seq', 'qual'] + sorted(config['data']['kinetics_features'])
        bam_reads = bam_reads_to_list(sample_bam, N_TEST_READS, tags)

        assert n_zarr_reads == len(bam_reads)

    def test_sequence_fidelity(self, zarr_dir, sample_bam, config):
        """Every base in the Zarr seq column matches the BAM sequence."""
        root = zarr.open(zarr_dir, mode='r')
        data = root['data'][:]
        indptr = root['indptr'][:]
        feats = root.attrs['features']
        seq_idx = feats.index('seq')
        seq_map = config['data']['token_map']
        inv_map = {v: k for k, v in seq_map.items()}

        tags = ['seq', 'qual'] + sorted(config['data']['kinetics_features'])
        bam_reads = bam_reads_to_list(sample_bam, N_TEST_READS, tags)

        for i, rd in enumerate(bam_reads):
            start, end = indptr[i], indptr[i + 1]
            zarr_seq = "".join(inv_map.get(int(x), 'N') for x in data[start:end, seq_idx])
            assert zarr_seq == rd['data']['seq'], f"Sequence mismatch in read {i}"

    def test_kinetics_fidelity(self, zarr_dir, sample_bam, config):
        """Kinetics tag values in the Zarr match the BAM exactly."""
        root = zarr.open(zarr_dir, mode='r')
        data = root['data'][:]
        indptr = root['indptr'][:]
        feats = root.attrs['features']

        kin_tags = sorted(config['data']['kinetics_features'])
        tags = ['seq', 'qual'] + kin_tags
        bam_reads = bam_reads_to_list(sample_bam, N_TEST_READS, tags)

        for tag in kin_tags:
            col = feats.index(tag)
            for i, rd in enumerate(bam_reads):
                start, end = indptr[i], indptr[i + 1]
                zarr_vals = data[start:end, col].astype(np.uint8)
                bam_vals = np.array(rd['data'][tag], dtype=np.uint8)
                np.testing.assert_array_equal(
                    zarr_vals, bam_vals,
                    err_msg=f"Tag '{tag}' mismatch in read {i}",
                )


# ---------------------------------------------------------------------------
# Stage 2: Zarr -> shards (split routing and writer plumbing)
# ---------------------------------------------------------------------------

class TestZarrToShards:
    """The four-way builder must route every window into some split without
    loss or duplication, and every row must have the structure the
    dataloader assumes (shape, dtype, mask, the CpG at the window centre)."""

    def test_shards_exist(self, memmap_dir):
        all_rows = load_all_splits(memmap_dir)
        assert all_rows.ndim == 3 and len(all_rows) > 0, "No shards produced"

    def test_schema_written(self, memmap_dir, config, context):
        """Every split carries the schema, and the schema names the writer and
        the definition of the reverse view the rows were built under."""
        cpg = config['cpg_pipeline']
        for split in SPLITS:
            schema_path = os.path.join(memmap_dir, split, "schema.json")
            assert os.path.exists(schema_path)
            with open(schema_path) as f:
                schema = json.load(f)
            assert schema["features"] == ['seq', 'kin1', 'kin2', 'mask']
            assert schema["output_shape"] == ["N", context, N_OUT_FEATURES]
            assert schema["context"] == context and schema["dtype"] == "float16"
            assert schema["fwd_kinetics"] == cpg['fwd_features'][1:]
            assert schema["rev_kinetics"] == cpg['rev_features'][1:]
            assert schema["source"] == "zarr_to_methyl_memmap_v3"
            assert schema["rev_kinetics_indexing"] == "ri[L-win_end:L-win_start]"
            assert schema["splits"]["scheme"] == "permutation_v1"

    def test_row_structure(self, memmap_dir, seq_map, context):
        """Rows are float16 (N, context, 4), written as (forward, reverse)
        pairs, no padding, and both views hold the CpG at the window centre
        (the reverse complement of a centred CG is a centred CG)."""
        pad = (context - 2) // 2
        for split in SPLITS:
            rows = load_all_shards(os.path.join(memmap_dir, split))
            if rows.ndim != 3:
                continue  # a split that drew no read with a CpG window
            assert rows.dtype == np.float16 and rows.shape[1:] == (context, N_OUT_FEATURES)
            assert len(rows) % 2 == 0, f"{split}: odd row count, a window pair was split"
            assert (rows[:, :, 3] == 0).all(), f"{split}: mask set on a CpG window"
            assert (rows[:, pad, 0] == seq_map['C']).all() and (rows[:, pad + 1, 0] == seq_map['G']).all(), (
                f"{split}: a row without CG at positions {pad}, {pad + 1}")

    def test_window_values_match_zarr(self, memmap_dir, zarr_dir, config, rc_lookup):
        """Every window extracted from the Zarr appears exactly once across
        the union of the four splits (sorted multiset equality)."""
        root = zarr.open(zarr_dir, mode='r')
        z_data = root['data'][:]
        indptr = root['indptr'][:]
        feats = root.attrs['features']
        feature_idx = {f: feats.index(f) for f in FEATURE_ORDER}
        context = config['cpg_pipeline']['context']

        expected = []
        for r in range(len(indptr) - 1):
            read_raw = z_data[indptr[r]:indptr[r + 1]]
            for fwd_row, rev_row in extract_cpg_windows(
                    read_raw, feature_idx, context, rc_lookup):
                expected.append(fwd_row)
                expected.append(rev_row)
        if not expected:
            pytest.skip("No CpG sites in test data")
        expected = np.stack(expected)

        all_samples = load_all_splits(memmap_dir)
        assert len(all_samples) == len(expected), (
            f"CpG window count mismatch: got {len(all_samples)}, expected {len(expected)}"
        )
        np.testing.assert_array_equal(
            _sort_samples(all_samples), _sort_samples(expected),
            err_msg="CpG windows differ between Zarr and memmap output",
        )


# ---------------------------------------------------------------------------
# Stage 3: End-to-end BAM -> memmap CpG feature fidelity
# ---------------------------------------------------------------------------

class TestEndToEndFidelity:
    """Go directly from BAM reads to memmap output and verify that the
    windows written to the shards match the original BAM tag data."""

    def test_bam_cpg_features_in_shards(self, sample_bam, memmap_dir, config, rc_lookup):
        expected = _collect_expected_windows_from_bam(
            sample_bam, N_TEST_READS, config, rc_lookup)
        if len(expected) == 0:
            pytest.skip("No CpG sites in test BAM subset")

        all_samples = load_all_splits(memmap_dir)

        assert len(all_samples) == len(expected), (
            f"Window count mismatch: shards have {len(all_samples)}, BAM has {len(expected)}"
        )
        np.testing.assert_array_equal(
            _sort_samples(all_samples), _sort_samples(expected),
            err_msg="End-to-end: CpG windows in shards do not match BAM features",
        )


# ---------------------------------------------------------------------------
# Unit tests for find_cpg_positions / extract_cpg_windows (hand-built reads)
# ---------------------------------------------------------------------------

def _mk_read(seq_tokens, base=100):
    """(L, 5) float32 read with distinct, recognisable kinetics per column."""
    L = len(seq_tokens)
    read = np.zeros((L, 5), dtype=np.float32)
    read[:, 0] = seq_tokens
    for col in range(1, 5):
        read[:, col] = base * col + np.arange(L)
    return read


class TestExtractCpgWindows:
    """Extractor semantics on hand-built reads: one (fwd, rev) pair per CpG
    whose forward AND reverse windows both fit; the reverse view is the
    reverse-complemented sequence beside the reverse-strand kinetics as
    stored (the slice [L-win_end, L-win_start), no flip)."""

    CONTEXT = 4  # pad = 1

    def test_single_pair(self, rc_lookup):
        # A C G T: CpG at position 1, window [0:4] and reverse [0:4] both fit
        read = _mk_read([0, 1, 2, 3])
        pairs = extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup)
        assert len(pairs) == 1
        fwd, rev = pairs[0]
        assert fwd.shape == (self.CONTEXT, 4) and rev.shape == (self.CONTEXT, 4)
        # Forward: seq + fi + fp verbatim, mask 0
        np.testing.assert_array_equal(fwd[:, 0], read[:, 0])
        np.testing.assert_array_equal(fwd[:, 1], read[:, 1].astype(np.float16))
        np.testing.assert_array_equal(fwd[:, 2], read[:, 2].astype(np.float16))
        assert (fwd[:, 3] == 0).all() and (rev[:, 3] == 0).all()

    def test_reverse_seq_is_rc(self, rc_lookup):
        read = _mk_read([0, 1, 2, 3])  # ACGT
        _, rev = extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup)[0]
        expected = rc_lookup[np.array([0, 1, 2, 3], dtype=np.uint8)][::-1]
        np.testing.assert_array_equal(rev[:, 0].astype(np.uint8), expected)

    def test_reverse_kinetics_alignment(self, rc_lookup):
        # CpG off the read centre so the reverse slice differs from the forward one: L=9, CG at 3
        read = _mk_read([0, 0, 0, 1, 2, 0, 0, 0, 0])
        _, rev = extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup)[0]
        # fwd window [2:6] -> the stored slice [L-6:L-2] = [3:7] of ri/rp, in stored order (no flip)
        np.testing.assert_array_equal(
            rev[:, 1], read[3:7, FEATURE_IDX['ri']].astype(np.float16))
        np.testing.assert_array_equal(
            rev[:, 2], read[3:7, FEATURE_IDX['rp']].astype(np.float16))

    def test_reverse_view_pairs_each_base_with_its_own_kinetics(self, rc_lookup):
        """The same expectation stated per element, without the writer's slice:
        element k of the reverse view is forward position p = win_end-1-k, its
        base is the complement of seq[p], and its kinetics are the reverse-strand
        values of that position, which the BAM tags hold at index L-1-p."""
        read = _mk_read([0, 0, 0, 1, 2, 0, 0, 0, 0])
        L, win_end = len(read), 6
        _, rev = extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup)[0]
        for k in range(self.CONTEXT):
            p = win_end - 1 - k
            assert rev[k, 0] == rc_lookup[int(read[p, FEATURE_IDX['seq']])]
            assert rev[k, 1] == read[L - 1 - p, FEATURE_IDX['ri']]
            assert rev[k, 2] == read[L - 1 - p, FEATURE_IDX['rp']]

    def test_boundary_exclusion(self, rc_lookup):
        # CG at position 0: forward window would start at -1
        read = _mk_read([1, 2, 0, 0])
        assert extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup) == []
        # CG at the tail: forward window would run past the read
        read = _mk_read([0, 0, 1, 2])
        assert extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup) == []

    def test_no_match(self, rc_lookup):
        read = _mk_read([0, 3, 0, 3])
        assert extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup) == []

    def test_multiple_matches(self, rc_lookup):
        seq = np.zeros(20, dtype=np.int64)
        seq[5], seq[6] = 1, 2
        seq[12], seq[13] = 1, 2
        read = _mk_read(seq)
        pairs = extract_cpg_windows(read, FEATURE_IDX, self.CONTEXT, rc_lookup)
        assert len(pairs) == 2
        assert len(list(find_cpg_positions(seq, self.CONTEXT))) == 2


# ---------------------------------------------------------------------------
# Stage 4: Full pipeline BAM -> Zarr -> memmap -> LabeledMemmapDataset
# ---------------------------------------------------------------------------

class TestFullPipelineDataLoader:
    """BAM -> Zarr -> memmap -> LabeledMemmapDataset -> DataLoader.

    Verifies that samples retrieved through the DataLoader (the exact
    interface used by training) match the original BAM feature data.
    """

    def test_dataloader_labels(self, memmap_dir, memmap_dir_neg):
        """Positive samples should have label 1.0, negatives 0.0."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(memmap_dir, "train"),
            neg_dir=os.path.join(memmap_dir_neg, "train"),
        )
        assert len(ds) > 0

        _, pos_label = ds[0]
        assert pos_label.item() == 1.0

        _, neg_label = ds[ds.pos_len]
        assert neg_label.item() == 0.0

    def test_dataloader_shape(self, memmap_dir, memmap_dir_neg, context):
        """Each sample from the DataLoader should have the expected shape."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(memmap_dir, "train"),
            neg_dir=os.path.join(memmap_dir_neg, "train"),
        )
        batch_data, batch_labels = next(iter(DataLoader(ds, batch_size=64)))
        assert batch_data.shape == (64, context, N_OUT_FEATURES)
        assert batch_labels.shape == (64,)
        assert batch_data.dtype == torch.float32

    def test_positive_samples_match_bam(
        self, sample_bam, memmap_dir, memmap_dir_neg, config, rc_lookup
    ):
        """Every positive train sample from the DataLoader matches a CpG
        window extracted directly from the methylated BAM."""
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(memmap_dir, "train"),
            neg_dir=os.path.join(memmap_dir_neg, "train"),
        )
        loader = DataLoader(ds, batch_size=ds.pos_len, shuffle=False)
        batch_data, batch_labels = next(iter(loader))

        pos_data = batch_data[:ds.pos_len]
        assert torch.all(batch_labels[:ds.pos_len] == 1.0)
        pos_features = pos_data[:, :, :3].numpy()

        expected_all = _collect_expected_windows_from_bam(
            sample_bam, N_TEST_READS, config, rc_lookup)
        assert len(expected_all) > 0, "No CpG windows in methylated BAM"

        def to_row_set(arr):
            return set(map(bytes, arr.reshape(arr.shape[0], -1).astype(np.float32)))

        missing = to_row_set(pos_features) - to_row_set(expected_all[:, :, :3])
        assert len(missing) == 0, (
            f"{len(missing)} positive DataLoader samples have no match in the BAM"
        )

    def test_dataset_length_matches_shards(self, memmap_dir, memmap_dir_neg):
        """The dataset exposes exactly the on-disk train rows of both classes
        (the BAM-total accounting is TestEndToEndFidelity's job)."""
        pos_rows = load_all_shards(os.path.join(memmap_dir, "train"))
        neg_rows = load_all_shards(os.path.join(memmap_dir_neg, "train"))
        ds = LabeledMemmapDataset(
            pos_dir=os.path.join(memmap_dir, "train"),
            neg_dir=os.path.join(memmap_dir_neg, "train"),
        )
        assert ds.pos_len == len(pos_rows)
        assert len(ds) == len(pos_rows) + len(neg_rows)
