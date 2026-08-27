"""
End-to-end tests for scripts/npy_to_m6a_memmap.py and scripts/audit_m6a_memmap.py.

Verifies every step from a fibertools-format npy dir -> shards ->
LabeledMemmapDataset -> DataLoader, plus the reverse-translation audit that
maps shard rows back to source rows and re-checks the encoding.

The synthetic fixture builds a small source dir in the exact shipped format
(features [N,6,15] float64 one-hot + /255 kinetics, labels bool, fibers
unicode, grouped by fiber, forced center T, ~13% positive). The real-file
smoke test converts a 20k-row prefix of the actual Revio train dir and audits
it against the source mmap; it skips when the data is absent.

Run:
    python -m pytest tests/test_npy_to_m6a_memmap.py -v
"""

import os
import glob
import json
import shutil

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from scripts.npy_to_m6a_memmap import (
    convert_npy_to_m6a_memmap,
    derive_fiber_split,
    leaf_source_indices,
    parse_split_spec,
    DEFAULT_SPLIT_SPEC,
)
from scripts.audit_m6a_memmap import run_audit
from scripts.score_m6a_reference import (
    DEFAULT_MODEL,
    DEFAULT_PRECISION_TABLE,
    build_score_frame,
    load_reference_model,
    read_t95,
    score_source_rows,
)
from smrt_foundation.dataset import LabeledMemmapDataset
from smrt_foundation.normalization import KineticsNorm

# ---------------------------------------------------------------------------
# Config & constants
# ---------------------------------------------------------------------------

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
REAL_NPY_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', '00_raw',
                            'labeled', 'm6a', 'Revio.GM12878.244.ec.6_train_npy')
REAL_2_2_NPY_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', '00_raw',
                                'labeled', 'm6a', 'PS00109_2_npy')

CONTEXT = 32
WINDOW = 15
WINDOW_OFFSET = 8      # center_index (15) - window // 2 (7)
CENTER_INDEX = 15      # the CpG-C slot
SHARD_SIZE = 64        # small for testing
SEED = 42
N_ROWS = 1200
N_FIBERS = 24
SPLITS = ("train", "val1", "val2", "val3")


@pytest.fixture(scope="session")
def config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Synthetic source fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def source(tmp_path_factory):
    """Synthetic fibertools-format npy dir plus its ground-truth arrays."""
    rng = np.random.RandomState(7)
    fibers = np.repeat(
        np.array([f"fiber_{i:03d}" for i in range(N_FIBERS)]),
        N_ROWS // N_FIBERS)
    tokens = rng.randint(0, 4, size=(N_ROWS, WINDOW))
    tokens[:, WINDOW // 2] = 3  # center T, as in the real data
    kin_ints = rng.randint(0, 256, size=(N_ROWS, 2, WINDOW))
    features = np.zeros((N_ROWS, 6, WINDOW), dtype=np.float64)
    features[:, 0:4, :] = tokens[:, None, :] == np.arange(4)[None, :, None]
    features[:, 4:6, :] = kin_ints / 255.0
    labels = rng.rand(N_ROWS) < 0.13

    d = tmp_path_factory.mktemp("m6a_source")
    np.save(d / "features.npy", features)
    np.save(d / "labels.npy", labels)
    np.save(d / "fibers.npy", fibers)
    return {"dir": str(d), "features": features, "labels": labels,
            "fibers": fibers, "tokens": tokens, "kin_ints": kin_ints}


@pytest.fixture(scope="session")
def converted(source, config, tmp_path_factory):
    out = os.path.join(str(tmp_path_factory.mktemp("m6a_conv")), "m6a.memmap")
    convert_npy_to_m6a_memmap(
        input_dir=source["dir"], output_dir=out, config=config,
        context=CONTEXT, shard_size=SHARD_SIZE, seed=SEED,
        split_spec=DEFAULT_SPLIT_SPEC, chemistry="synthetic")
    return out


@pytest.fixture(scope="session")
def routing(source):
    """Ground-truth routing, derived with the shared helper."""
    fractions = parse_split_spec(DEFAULT_SPLIT_SPEC)
    uniq, fiber_split, row_split = derive_fiber_split(
        source["fibers"], fractions, SEED)
    return {"uniq": uniq, "fiber_split": fiber_split, "row_split": row_split,
            "names": list(fractions)}


def _malformed_dir(source, tmp_path, mutate):
    """Copy of the synthetic source with `mutate` applied to features."""
    features = source["features"].copy()
    mutate(features)
    d = tmp_path / "bad_src"
    d.mkdir()
    np.save(d / "features.npy", features)
    np.save(d / "labels.npy", source["labels"])
    np.save(d / "fibers.npy", source["fibers"])
    return str(d)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def leaf_dir(root, is_pos, split):
    return os.path.join(root, "pos" if is_pos else "neg", split)


def load_all_shards(directory):
    paths = sorted(glob.glob(os.path.join(directory, "shard_*.npy")))
    if not paths:
        return np.zeros((0, CONTEXT, 4), dtype=np.float16)
    return np.concatenate([np.load(p) for p in paths], axis=0)


def iter_leaves(routing, source):
    """(is_pos, split_idx, split_name, source_indices) for every leaf."""
    for is_pos in (True, False):
        for split_idx, name in enumerate(routing["names"]):
            yield is_pos, split_idx, name, leaf_source_indices(
                routing["row_split"], source["labels"], split_idx, is_pos)


# ---------------------------------------------------------------------------
# Stage 1: extraction correctness
# ---------------------------------------------------------------------------

class TestExtraction:

    def test_tokens_match_argmax_oracle(self, converted, source, routing):
        """Every routed row's tokens equal argmax over the source one-hot."""
        checked = 0
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            rows = load_all_shards(leaf_dir(converted, is_pos, name))
            assert len(rows) == len(src_idx)
            expected = np.argmax(source["features"][src_idx, 0:4, :], axis=1)
            np.testing.assert_array_equal(
                rows[:, WINDOW_OFFSET:WINDOW_OFFSET + WINDOW, 0], expected)
            checked += len(rows)
        assert checked == N_ROWS

    def test_center_token_is_T(self, converted, config, routing):
        t = config["data"]["token_map"]["T"]
        for is_pos in (True, False):
            for name in routing["names"]:
                rows = load_all_shards(leaf_dir(converted, is_pos, name))
                if len(rows):
                    assert (rows[:, CENTER_INDEX, 0] == t).all()

    def test_raises_on_two_hot(self, source, config, tmp_path):
        def mutate(features):
            features[0, 0:4, 3] = 0.0
            features[0, 0, 3] = 1.0
            features[0, 1, 3] = 1.0
        bad = _malformed_dir(source, tmp_path, mutate)
        with pytest.raises(ValueError, match="one-hot"):
            convert_npy_to_m6a_memmap(bad, str(tmp_path / "out"), config,
                                      context=CONTEXT, shard_size=SHARD_SIZE)

    def test_raises_on_non_T_center(self, source, config, tmp_path):
        def mutate(features):
            features[0, 0:4, WINDOW // 2] = 0.0
            features[0, 0, WINDOW // 2] = 1.0  # A at the center
        bad = _malformed_dir(source, tmp_path, mutate)
        with pytest.raises(ValueError, match="center"):
            convert_npy_to_m6a_memmap(bad, str(tmp_path / "out"), config,
                                      context=CONTEXT, shard_size=SHARD_SIZE)


# ---------------------------------------------------------------------------
# Stage 2: kinetics fidelity
# ---------------------------------------------------------------------------

class TestKinetics:

    def test_kinetics_float16_exact(self, converted, source, routing):
        """Shard kinetics == round(source * 255), exactly, in both channels."""
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            rows = load_all_shards(leaf_dir(converted, is_pos, name))
            win = rows[:, WINDOW_OFFSET:WINDOW_OFFSET + WINDOW, :]
            np.testing.assert_array_equal(win[:, :, 1], source["kin_ints"][src_idx, 0, :])
            np.testing.assert_array_equal(win[:, :, 2], source["kin_ints"][src_idx, 1, :])

    def test_div255_round_trips(self, converted, source, routing):
        """Shard kinetics / 255 reproduces the source /255 domain exactly."""
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            rows = load_all_shards(leaf_dir(converted, is_pos, name))
            win = rows[:, WINDOW_OFFSET:WINDOW_OFFSET + WINDOW, :].astype(np.float64)
            np.testing.assert_array_equal(win[:, :, 1] / 255.0,
                                          source["features"][src_idx, 4, :])
            np.testing.assert_array_equal(win[:, :, 2] / 255.0,
                                          source["features"][src_idx, 5, :])


# ---------------------------------------------------------------------------
# Stage 3: padding geometry
# ---------------------------------------------------------------------------

class TestPaddingGeometry:

    def test_padding_outside_window(self, converted, routing):
        """Offsets 0-7 and 23-31: seq 0, kin 0, mask 1."""
        pad_cols = np.r_[0:WINDOW_OFFSET, WINDOW_OFFSET + WINDOW:CONTEXT]
        for is_pos in (True, False):
            for name in routing["names"]:
                rows = load_all_shards(leaf_dir(converted, is_pos, name))
                if not len(rows):
                    continue
                assert (rows[:, pad_cols, 0:3] == 0.0).all()
                assert (rows[:, pad_cols, 3] == 1.0).all()

    def test_mask_zero_inside_window(self, converted, routing):
        for is_pos in (True, False):
            for name in routing["names"]:
                rows = load_all_shards(leaf_dir(converted, is_pos, name))
                if len(rows):
                    assert (rows[:, WINDOW_OFFSET:WINDOW_OFFSET + WINDOW, 3] == 0.0).all()


# ---------------------------------------------------------------------------
# Stage 4: partition and shard integrity
# ---------------------------------------------------------------------------

class TestPartitionAndShards:

    def test_partition_covers_all_fibers_once(self, converted, source):
        partition = pl.read_csv(os.path.join(converted, "partition.csv"))
        assert partition.height == N_FIBERS
        assert partition["fiber"].n_unique() == N_FIBERS
        assert set(partition["fiber"]) == set(np.unique(source["fibers"]))

    def test_row_and_label_counts_per_split(self, converted, source, routing):
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            rows = load_all_shards(leaf_dir(converted, is_pos, name))
            assert len(rows) == len(src_idx), f"{'pos' if is_pos else 'neg'}/{name}"

    def test_fiber_splits_disjoint_and_consistent(self, converted, source, routing):
        """Every row of a fiber lands in the split partition.csv assigns it."""
        partition = pl.read_csv(os.path.join(converted, "partition.csv"))
        mapping = dict(zip(partition["fiber"], partition["split"]))
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            leaf_fibers = np.unique(source["fibers"][src_idx])
            assert all(mapping[f] == name for f in leaf_fibers)

    def test_rederived_permutation_matches_csv(self, converted, routing):
        partition = pl.read_csv(os.path.join(converted, "partition.csv")).sort("fiber")
        derived = pl.DataFrame({
            "fiber": routing["uniq"],
            "split": [routing["names"][s] for s in routing["fiber_split"]],
        }).sort("fiber")
        assert partition.equals(derived)

    def test_schema_in_all_leaves(self, converted, routing):
        for is_pos in (True, False):
            for name in routing["names"]:
                path = os.path.join(leaf_dir(converted, is_pos, name), "schema.json")
                assert os.path.exists(path)
                with open(path) as f:
                    schema = json.load(f)
                assert schema["splits"]["scheme"] == "fiber_permutation_v1"
                assert schema["splits"]["seed"] == SEED
                assert schema["splits"]["n_fibers"] == N_FIBERS
                assert schema["window"] == WINDOW
                assert schema["window_offset"] == WINDOW_OFFSET
                assert schema["center_index"] == CENTER_INDEX
                assert schema["center_base"] == "T"
                assert schema["label"] == ("pos" if is_pos else "neg")
                assert schema["split"] == name

    def test_shard_shape_dtype_and_order(self, converted, routing):
        for is_pos in (True, False):
            for name in routing["names"]:
                paths = sorted(glob.glob(os.path.join(
                    leaf_dir(converted, is_pos, name), "shard_*.npy")))
                for i, p in enumerate(paths):
                    assert os.path.basename(p) == f"shard_{i:05d}.npy"
                    arr = np.load(p)
                    assert arr.dtype == np.float16
                    assert arr.shape[1:] == (CONTEXT, 4)
                    if i < len(paths) - 1:
                        assert arr.shape[0] == SHARD_SIZE


# ---------------------------------------------------------------------------
# Stage 5: reverse-translation audit
# ---------------------------------------------------------------------------

class TestRoundTripAudit:

    def test_audit_passes_on_clean_conversion(self, converted, source, config):
        report = run_audit(converted, source["dir"], config, sample=0)
        assert report["ok"]
        assert report["rows_checked"] == N_ROWS
        assert report["total_mismatches"] == 0

    def test_sampled_audit_consistent(self, converted, source, config):
        report = run_audit(converted, source["dir"], config, sample=200)
        assert report["ok"]
        assert 0 < report["rows_checked"] <= N_ROWS

    @pytest.mark.parametrize("corruption,counter", [
        ("token", "tokens"),
        ("kinetics", "kinetics"),
        ("mask", "padding"),
    ])
    def test_audit_fails_on_corruption(self, converted, source, config,
                                       tmp_path, corruption, counter):
        root = str(tmp_path / "corrupt")
        shutil.copytree(converted, root)
        shard_path = sorted(glob.glob(os.path.join(
            root, "pos", "train", "shard_*.npy")))[0]
        rows = np.load(shard_path)
        if corruption == "token":
            rows[0, WINDOW_OFFSET, 0] = (rows[0, WINDOW_OFFSET, 0] + 1) % 4
        elif corruption == "kinetics":
            rows[0, WINDOW_OFFSET + 2, 1] = (rows[0, WINDOW_OFFSET + 2, 1] + 1) % 256
        elif corruption == "mask":
            rows[0, 0, 3] = 0.0
        np.save(shard_path, rows)

        report = run_audit(root, source["dir"], config, sample=0)
        assert not report["ok"]
        assert report["leaves"]["pos/train"][counter] > 0


# ---------------------------------------------------------------------------
# Stage 6: DataLoader integration
# ---------------------------------------------------------------------------

class TestDataLoaderIntegration:

    @pytest.fixture()
    def dataset(self, converted):
        return LabeledMemmapDataset(
            pos_dir=leaf_dir(converted, True, "train"),
            neg_dir=leaf_dir(converted, False, "train"))

    def test_sample_shape_and_labels(self, dataset):
        assert len(dataset) > 0
        x, y = dataset[0]
        assert x.shape == (CONTEXT, 4)
        assert x.dtype == torch.float32
        assert y.item() == 1.0
        _, y_neg = dataset[dataset.pos_len]
        assert y_neg.item() == 0.0

    def test_kinetics_norm_leaves_seq_and_mask(self, dataset):
        norm = KineticsNorm(dataset, log_transform=True)
        x, _ = dataset[0]
        orig = x.clone()  # __call__ normalizes in place
        z = norm(x)
        np.testing.assert_array_equal(z[:, 0].numpy(), orig[:, 0].numpy())
        np.testing.assert_array_equal(z[:, 3].numpy(), orig[:, 3].numpy())
        assert not torch.equal(z[:, 1:3], orig[:, 1:3])

    def test_dataloader_smoke(self, dataset):
        loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)
        for i, (x, y) in enumerate(loader):
            assert x.shape[1:] == (CONTEXT, 4)
            assert set(y.unique().tolist()) <= {0.0, 1.0}
            if i >= 1:
                break


class TestEmptyDirRaises:

    def test_missing_pos_dir_raises(self, converted, tmp_path):
        with pytest.raises(FileNotFoundError, match="pos_dir"):
            LabeledMemmapDataset(pos_dir=str(tmp_path / "nope"),
                                 neg_dir=leaf_dir(converted, False, "train"))

    def test_missing_neg_dir_raises(self, converted, tmp_path):
        with pytest.raises(FileNotFoundError, match="neg_dir"):
            LabeledMemmapDataset(pos_dir=leaf_dir(converted, True, "train"),
                                 neg_dir=str(tmp_path / "nope"))


# ---------------------------------------------------------------------------
# Stage 7: real-file smoke
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.isdir(REAL_NPY_DIR),
                    reason="real Revio train npy dir not on this machine")
class TestRealFileSmoke:

    def test_convert_and_audit_prefix(self, config, tmp_path):
        out = str(tmp_path / "revio_smoke.memmap")
        convert_npy_to_m6a_memmap(
            input_dir=REAL_NPY_DIR, output_dir=out, config=config,
            context=CONTEXT, shard_size=4096, seed=SEED,
            max_rows=20000, chemistry="revio")
        report = run_audit(out, REAL_NPY_DIR, config, sample=0)
        assert report["ok"], report
        assert report["rows_checked"] == 20000


# ---------------------------------------------------------------------------
# Stage 8: reference-scorer sidecar mapping (synthetic fixture)
# ---------------------------------------------------------------------------

class TestReferenceMapping:

    @pytest.fixture(scope="class")
    def frame(self, converted, source):
        """Sidecar frame with scores = source-row index, the gather oracle."""
        scores = np.arange(N_ROWS, dtype=np.float32)
        return build_score_frame(converted, source["dir"], scores)

    def test_covers_every_source_row_once(self, frame):
        assert frame.height == N_ROWS
        np.testing.assert_array_equal(
            np.sort(frame["source_row"].to_numpy()), np.arange(N_ROWS))

    def test_score_gathered_by_source_row(self, frame):
        """scores was arange, so the score column must equal source_row."""
        np.testing.assert_array_equal(frame["score"].to_numpy(),
                                      frame["source_row"].to_numpy())

    def test_leaf_order_matches_audit_definition(self, frame, source, routing):
        """Per leaf, source rows appear in leaf_source_indices order - the
        same write-order contract run_audit maps shard rows back through."""
        for is_pos, _, name, src_idx in iter_leaves(routing, source):
            leaf = f"{'pos' if is_pos else 'neg'}/{name}"
            got = frame.filter(pl.col("leaf") == leaf)
            np.testing.assert_array_equal(got["source_row"].to_numpy(), src_idx)
            assert (got["split"] == name).all()
            assert (got["label"] == int(is_pos)).all()

    def test_shard_coords_address_the_source_row(self, frame, converted, source):
        """The shard file at (leaf, shard, shard_row) holds the conversion of
        source_row: kinetics and tokens must match column for column."""
        for (leaf,), group in frame.group_by("leaf"):
            paths = sorted(glob.glob(os.path.join(
                converted, leaf, "shard_*.npy")))
            shards = [np.load(p) for p in paths]
            rows = np.stack([shards[s][r] for s, r in
                             zip(group["shard"], group["shard_row"])])
            src = group["source_row"].to_numpy()
            win = rows[:, WINDOW_OFFSET:WINDOW_OFFSET + WINDOW, :]
            np.testing.assert_array_equal(win[:, :, 0], source["tokens"][src])
            np.testing.assert_array_equal(win[:, :, 1], source["kin_ints"][src, 0, :])
            np.testing.assert_array_equal(win[:, :, 2], source["kin_ints"][src, 1, :])

    def test_raises_on_score_count_mismatch(self, converted, source):
        with pytest.raises(ValueError, match="scores"):
            build_score_frame(converted, source["dir"],
                              np.zeros(N_ROWS - 1, dtype=np.float32))


# ---------------------------------------------------------------------------
# Stage 9: reference scorer on real files (skipped when absent)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (os.path.exists(DEFAULT_MODEL) and os.path.isdir(REAL_2_2_NPY_DIR)),
    reason="fibertools model or PS00109_2 npy dir not on this machine")
class TestReferenceScorerReal:

    def test_jit_load_and_score_2k(self):
        """Their final 2.2 CNN scores matched-chemistry rows well above the
        floor: probabilities in [0, 1] and a loose AUPR floor vs labels."""
        from sklearn.metrics import average_precision_score
        model = load_reference_model(DEFAULT_MODEL)
        features = np.load(os.path.join(REAL_2_2_NPY_DIR, "features.npy"),
                           mmap_mode="r")
        labels = np.load(os.path.join(REAL_2_2_NPY_DIR, "labels.npy"),
                         mmap_mode="r")[:2000]
        scores = score_source_rows(model, features, 2000, batch=512)
        assert scores.shape == (2000,)
        assert scores.dtype == np.float32
        assert np.isfinite(scores).all()
        assert scores.min() >= 0.0 and scores.max() <= 1.0
        assert average_precision_score(np.asarray(labels), scores) > 0.7

    def test_read_t95(self):
        t95 = read_t95(DEFAULT_PRECISION_TABLE)
        assert 0.0 < t95 < 1.0
        tbl = pl.read_csv(DEFAULT_PRECISION_TABLE, separator="\t")
        at_t95 = tbl.filter(pl.col("cnn_score") == t95)["precision"]
        assert (at_t95 >= 0.95).all()
