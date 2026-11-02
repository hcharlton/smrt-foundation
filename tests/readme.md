# Tests

Automated tests for the smrt-foundation data processing and training pipelines. All tests use [pytest](https://docs.pytest.org/) and can be run from the project root.

## Running tests

Run the suite in **`.venv`** (`source .venv/bin/activate`). Since 2026-08-25 it is the single test environment: pysam and scipy were installed there, ending the old torch-vs-pysam env split. Do not run the suite in the `smrt-foundation` conda env (gwf orchestration only; lacks tensorboard/torchmetrics/scipy) or `data_prep` (lacks the torch stack).

```bash
# all tests
python -m pytest tests/ -v

# a single module
python -m pytest tests/test_cpg_pipeline_fidelity.py -v

# a single class or test
python -m pytest tests/test_cpg_pipeline_fidelity.py::TestBamToZarr -v
python -m pytest tests/test_cpg_pipeline_fidelity.py::TestEndToEndFidelity::test_bam_cpg_features_in_shards -v
```

Tests can also be submitted as cluster jobs via gwf. Each `test_*.py` file gets its own target automatically (see the Testing section in `workflow.py`).

## Test data

Tests look for BAM files in `data/00_raw/labeled/`, trying subset files first for speed and falling back to full files:

| Positive (methylated) | Negative (unmethylated) |
|---|---|
| `methylated_subset.bam` | `unmethylated_subset.bam` |
| `methylated_hifi_reads.bam` | `unmethylated_hifi_reads.bam` |

The first file found (in the order above) is used. If neither exists the test session is skipped. Intermediate artifacts (Zarr stores, memmap shards) are created in temporary directories managed by pytest and cleaned up automatically.

## Configuration

All pipeline parameters are read from `configs/data.yaml` so that tests stay in sync with the production pipeline:

- **`data`** section &mdash; `token_map`, `rc_map`, `kinetics_features` (used by `bam_to_zarr` and the tests)
- **`cpg_pipeline`** section &mdash; `context`, `fwd_features`, `rev_features`, `shard_size` (used by `zarr_to_methyl_memmap` and the tests)

If you change a pipeline parameter (e.g. window context, feature set), update `configs/data.yaml` and the tests will automatically use the new values.

---

## Test modules

### `test_cpg_pipeline_fidelity.py`

End-to-end fidelity tests for the BAM &rarr; Zarr &rarr; CpG memmap pipeline. The core question: are the kinetics features surrounding every CpG site in the original BAM faithfully transferred into the final sharded numpy output?

Ported 2026-08-25 from the deleted v1 pipeline API to `zarr_to_methyl_memmap_v2` (four-way train/val1/val2/val3 split, one forward + reverse window pair per CpG, reverse view always reverse-complemented, raw values only). The v1-era offline-normalization tests were dropped: normalization is the dataloader's job by design and the builder no longer has a normalize option. This file owns the BAM-anchored checks; deeper zarr &rarr; shard structural coverage lives in `test_zarr_to_methyl_memmap_v2.py`.

#### Session fixtures

| Fixture | What it does |
|---|---|
| `config` / `context` / `rc_lookup` | Loaded/derived from `configs/data.yaml` |
| `sample_bam` / `sample_bam_neg` | Paths to methylated / unmethylated BAMs (auto-discovered) |
| `zarr_dir` / `zarr_dir_neg` | Runs `bam_to_zarr` on the first 50 reads &rarr; temp Zarr stores |
| `memmap_dir` / `memmap_dir_neg` | Runs `zarr_to_methyl_memmap_v2` &rarr; temp four-way split shards |

#### Test classes

| Class | Verifies |
|---|---|
| `TestBamToZarr` | Zarr arrays present; read count, every sequence base, and every kinetics tag value match the BAM exactly |
| `TestZarrToShards` | Split routing and writer plumbing: shards + schemas in all four splits; every window extracted from the Zarr appears exactly once across the union of splits (sorted multiset equality) |
| `TestEndToEndFidelity` | Highest-confidence check: CpG window rows built directly from BAM tag data (bypassing the Zarr) match the shard union byte-exactly, counts included |
| `TestExtractCpgWindows` | Extractor unit tests on hand-built reads: single pair, reverse view is RC'd with flipped ri/rp, boundary exclusion (both windows must fit), no match, multiple matches |
| `TestFullPipelineDataLoader` | `LabeledMemmapDataset`/`DataLoader` interface: labels, shapes, positive samples exist in the BAM-derived window set, dataset length equals on-disk train rows |

Last run: 2026-08-25, 18 passed in 15s on GenomeDK (CPU, `.venv`, first run with pysam installed there).

---

### `test_legacy_vs_new_pipeline.py` (archived 2026-08-25)

Compared the legacy parquet pipeline against the v1 zarr-to-memmap pipeline. Its subject vanished from the live tree (v1 script deleted, legacy parquet path deprecated), so the module was moved to `archive/` with the experiments it validated. The historical record of what it covered is in git history and `docs/`.

---

### `test_kinetics_norm.py`

Equivalence tests verifying that `KineticsNorm` produces identical statistics and normalized outputs as the original `ZNorm` (on labeled data) and `SSLNorm` (on SSL data). Ensures the unified normalization class is a drop-in replacement.

#### Session fixtures

| Fixture | What it does |
|---|---|
| `labeled_ds` | `LabeledMemmapDataset` with 10,000 samples from CpG subset memmaps |
| `ssl_ds` | `ShardedMemmapDataset` with 10,000 samples from SSL subset memmaps |

#### Test classes

**`TestZNormEquivalence`** &mdash; KineticsNorm matches ZNorm on LabeledMemmapDataset

| Test | Verifies |
|---|---|
| `test_statistics_match` | KineticsNorm means/stds for kinetics channels (cols 1, 2) match ZNorm within atol=1e-4 |
| `test_batch_output_identical` | Normalized tensor output is identical to ZNorm output within atol=1e-5 |
| `test_multiple_samples` | Equivalence holds across 50 different samples |

**`TestSSLNormEquivalence`** &mdash; KineticsNorm matches SSLNorm on ShardedMemmapDataset

| Test | Verifies |
|---|---|
| `test_statistics_match` | KineticsNorm means/stds match SSLNorm within atol=1e-4 |
| `test_batch_output_identical` | Normalized output matches SSLNorm within atol=1e-5 |
| `test_multiple_samples` | Equivalence holds across 50 samples |

> Note: SSLNorm has been removed from `scripts/experiments/ssl_21_pretrain/train.py`, so the import is now guarded and these tests skip via `pytest.mark.skipif`.

**`TestKineticsNormProperties`** &mdash; Internal behavior checks

| Test | Verifies |
|---|---|
| `test_seq_and_mask_unchanged` | Columns 0 (sequence) and 3 (mask) are not modified by normalization |
| `test_kinetics_are_modified` | Columns 1 and 2 (IPD, PW) are modified |
| `test_no_log_transform_mode` | z-score-only mode (log_transform=False) still modifies kinetics |

**`TestKineticsNormNContinuous4`** &mdash; 6-channel tissue layout (n_continuous=4)

Synthetic-data tests for the new tissue path: `KineticsNorm(..., n_continuous=4)` over the layout `[seq, fi, fp, ri, rp, mask]`. Default `n_continuous=2` is preserved bit-for-bit by the existing tests above; these confirm the new path is correct end-to-end and round-trips through `save_stats` / `load_stats`.

| Test | Verifies |
|---|---|
| `test_kin_channels_and_shapes` | `kin_channels == [1, 2, 3, 4]`, `means`/`stds` shape == `(6,)` |
| `test_seq_and_mask_stats_untouched` | Stats at indices 0 (seq) and 5 (mask) remain at the defaults (mean=0, std=1) |
| `test_kin_channel_stats_learned` | All four kinetics channels have non-trivial stds |
| `test_call_preserves_seq_and_mask` | `__call__` does not modify channels 0 or 5 |
| `test_call_modifies_all_four_kinetics_channels` | `__call__` modifies channels 1..4 |
| `test_save_load_round_trip` | `save_stats` records `norm_n_continuous=4`; `load_stats` round-trips means/stds |
| `test_legacy_state_defaults_to_n_continuous_2` | Legacy state (no `norm_n_continuous` key) loads with `n_continuous=2` |

Last run: 2026-05-06, 7 passed in 21s on GenomeDK (synthetic data; no cluster artifacts required).

---

### `test_bam_to_labeled_memmap.py`

Tests for `scripts/bam_to_labeled_memmap.py`, the single-pass BAM &rarr; labeled memmap pipeline used to build the tissue-classification dataset, and `TissueMemmapDataset` (in `smrt_foundation/dataset.py`) which loads it.

Output is uint8 raw BAM values (no normalization &mdash; that is the dataloader's job) with feature channels `[seq, fi, fp, ri, rp, *optional_tags, mask]`. The single source of truth for labels and split logic is `manifest.parquet`, which carries per-window `(shard_idx, row_idx, read_name, tissue_str, cell_str, tissue_id, cell_id, crop_start, read_length)`. There is no separate labels sidecar; the dataset class reads the manifest at construction time and uses it as the index for shard lookups.

The central correctness question: does the row at `(shard_idx, row_idx)` in the data shard actually correspond to the read named in the manifest, with kinetics that match the BAM bytes at the recorded `crop_start`?

#### Test data

The session fixture streams the first 1000 reads of the real yoran BAM (`data/00_raw/unlabeled/yoran_kinetics_diploid.bam`) into a temp BAM and filters the real yoran labels file (`data/01_processed/val_sets/yoran_read_labels.txt`, 24M lines) to those reads. This exercises the actual `<cell>/<zmw>/ccs <tissue>` line format and real read-name conventions on a manageable subset. Empirically the first 1000 reads of the yoran BAM cover all 10 tissues (blood, sperm, colon, lung, liver, muscle, spleen, kidney, testis, skin) across ~10 PacBio cells, with at least 60 reads per tissue. Setup cost: ~1 s to stream the BAM, ~8 s to filter the labels file, done once per session.

The whole suite runs in ~18 s on GenomeDK; tests skip automatically if the yoran BAM or labels file are not present.

#### Session fixtures

| Fixture | What it does |
|---|---|
| `config` | Loads `configs/data.yaml` |
| `seq_lookup` | Builds the ASCII &rarr; token lookup table from `data.token_map` |
| `yoran_subset` | Streams first 1000 reads of yoran BAM into a temp BAM and filters the real labels file to those reads. Returns `{bam_path, labels_path, label_map, tissues, tissue_counts, n_reads}`. |
| `output_dir` | Runs the script once against `yoran_subset` with `context=2048`, `shard_size=64`, `seed=0` &rarr; temp output directory |

#### Tests

| Test | Verifies |
|---|---|
| `test_specific_read_attribution` | A chosen real yoran read appears exactly once in the manifest; the shard data row equals the BAM-extracted uint8 array sliced at the recorded `crop_start`. This is the read-level fidelity guarantee. |
| `test_tissue_dataset_class_roundtrip` | `TissueMemmapDataset` returns `(x, tissue_id)` pairs that match the manifest+shards at the same logical index, and the polars `filter_expr` for held-out-cell splitting partitions the dataset cleanly into train + val. |
| `test_reverse_kinetics_alignment` | For the chosen read, the shard's `ri` column at output position `j` equals BAM `ri[L-1-(crop_start+j)]` byte-for-byte (and likewise for `rp`). Direct regression test for the v1 archived-script reverse-kinetics misalignment bug. |
| `test_real_labels_format_is_parsed` | Every manifest row's `tissue_str` matches the source label_map for the same read &mdash; confirms the parser handles the real yoran labels-file line format (including occasional trailing whitespace) without dropping or mislabeling rows. |
| `test_zmw_disambiguation` | Pure unit test of `parse_labels` (no BAM). Same ZMW integer in two distinct cells with different tissues produces two distinct `label_map` entries and two distinct `cell_to_id` entries. Regression for the ZMW-uniqueness concern. |
| `test_excluded_tissue_is_dropped` | Restricting `--tissues` to one of the discovered tissues excludes all others from the manifest. |
| `test_too_short_reads_are_dropped` | Passing a `context` larger than every read leaves the manifest empty and writes zero shard files. |
| `test_max_reads_per_tissue_respected` | Per-tissue `max_reads_per_tissue=3` yields manifest counts &le; 3 per tissue. |
| `test_seed_determinism` | Two runs with the same seed produce identical manifests and bit-identical shard contents. |
| `test_optional_tags_round_trip` | Passing `--optional_tags sm sx` extends the feature schema correctly and a sample row's optional-tag column matches the BAM bytes at the recorded `crop_start`. (Yoran BAM has `sm`/`sx`, so this path actually executes.) |

---

### `test_ssl_shared_train.py`

Static AST-based analysis of the LIVE SSL harness (`ssl_58_autoencoder_grid/_shared_train.py`). Verifies that every `linear_probe_eval()` call site runs on all ranks (no enclosing `if is_main_process`, checked via AST ancestry) and that `wait_for_everyone()` falls between each probe and the next `model.train()`. These guards prevent the NCCL hangs caused by rank desynchronization.

Ported 2026-08-25 from `test_ssl_21_train.py` (now in `archive/`), which asserted the same invariants on the frozen, archived ssl_21 script where they could no longer catch a regression. The port checks ALL probe call sites (the live harness has two: the step-0 baseline and the in-loop probe) and replaces the line-walking guard heuristic with an AST parent walk.

| Class | Verifies |
|---|---|
| `TestLinearProbeNotRankGated` | Probe calls exist (guards against a silent rename) and no call has an `is_main_process` ancestor `if` |
| `TestBarrierAfterProbe` | `wait_for_everyone()` between every probe call and the following `model.train()` |

Last run: 2026-08-25, 3 passed in <1s on GenomeDK (CPU, `.venv`).

---

### `test_autoencoder.py`

Unit tests for `SmrtAutoencoder`, `SmrtDecoder`, and `MaskedReconstructionLoss`. Uses synthetic inputs (no data files required).

#### Test classes

**`TestSmrtDecoder`** &mdash; Decoder output dimensions

| Test | Verifies |
|---|---|
| `test_output_shape` | Input `(B, T/4, d)` produces output `(B, T, 2)` |
| `test_different_lengths` | Correct shapes across context lengths (32, 64, 128, 256) |

**`TestSmrtAutoencoder`** &mdash; Forward pass, masking, gradients

| Test | Verifies |
|---|---|
| `test_forward_shapes` | Returns kin_recon `(B, T, 2)`, kin_target `(B, T, 2)`, mask `(B, T)` |
| `test_masking_zeros_kinetics` | `apply_input_mask()` zeros kinetics at masked positions |
| `test_masking_preserves_sequence` | Sequence tokens (col 0) and pad mask (col 3) unchanged after masking |
| `test_masking_produces_masked_positions` | Masking actually creates True values in the mask tensor |
| `test_gradient_flows` | Loss backward propagates gradients to both encoder and decoder |

**`TestMaskedReconstructionLoss`** &mdash; Loss function correctness

| Test | Verifies |
|---|---|
| `test_basic` | Produces scalar > 0 on random input |
| `test_perfect_reconstruction` | Loss < 1e-6 when recon equals target |
| `test_only_masked_positions` | Loss computed only at masked positions, not everywhere |

**`TestEncoderCompatibility`** &mdash; Weight transfer between models

| Test | Verifies |
|---|---|
| `test_encoder_weights_transfer` | Autoencoder encoder weights load into DirectClassifier via `load_state_dict()` (only positional encoding buffer size may differ) |

Last run: 2026-11-02, 11 passed in 3s on GenomeDK (CPU, `.venv`), after the model.py split and clarity pass (fifteen retired classes moved to archive/smrt_foundation/model_retired.py; archive/README.md). `test_autoencoder_mae.py`, the tests of `SmrtAutoencoderMAE` (ssl_59), moved to archive/tests/ with its class the same day and imports it from there (11 passed).

---

### `test_large_pretrain.py`

Tests for experiment 29 features: random cropping augmentation, cosine LR scheduling over 3000 epochs, and periodic probe/checkpoint logic. Uses synthetic data and scheduler objects (no cluster or GPU required).

#### Test classes

**`TestRandomCropping`** &mdash; Random crop augmentation

| Test | Verifies |
|---|---|
| `test_returns_correct_shape` | Cropping `(4096, 4)` with context=128 produces `(128, 4)` |
| `test_crops_differ_across_calls` | 10 crops from same sample have at least 2 different start positions |
| `test_crop_stays_in_bounds` | 100 crops never exceed input length |
| `test_short_input_fallback` | Input shorter than context falls back gracefully |

**`TestLRSchedulerLongTraining`** &mdash; Cosine schedule with low warmup

| Test | Verifies |
|---|---|
| `test_lr_starts_near_zero` | LR < 1e-6 at step 1 |
| `test_lr_peaks_after_warmup` | LR = max_lr at end of warmup phase (1% of total steps) |
| `test_lr_decays_at_midpoint` | LR between floor and max at midpoint |
| `test_lr_reaches_floor_at_end` | Final LR = max_lr * 0.05 |
| `test_lr_never_negative` | LR >= 0 at sampled checkpoints throughout training |

**`TestProbeFrequency`** &mdash; Periodic evaluation and checkpointing

| Test | Verifies |
|---|---|
| `test_probe_runs_at_correct_intervals` | Probe fires at correct epoch multiples |
| `test_checkpoint_runs_at_correct_intervals` | Checkpoint saves at correct epoch multiples |

---

### `test_kinetics_distributions.py`

Compares forward vs reverse kinetics distributions (fi vs ri, fp vs rp) at CpG sites using Kolmogorov-Smirnov tests. Identifies whether mixing forward and reverse kinetics in the same model input columns forces the embedding to handle two different distributions. Requires BAM files on disk; skips if not found.

Can also run standalone: `python tests/test_kinetics_distributions.py [max_reads]`

| Test | Verifies |
|---|---|
| `test_kinetics_distributions` | Runs distribution comparison for methylated and unmethylated BAMs, prints KS statistics and summary |

---

### `test_zarr_to_methyl_memmap_v2.py`

End-to-end integration tests for the v2 CpG memmap pipeline: Zarr &rarr; shards &rarr; `LabeledMemmapDataset` &rarr; `DataLoader`. Requires Zarr stores on disk; skips if not found.

Updated 2026-08-25 to the four-way split the builder has written since the split rework (the fixtures had still passed the removed `val_pct` argument, erroring the whole module): fixtures use the `val1/val2/val3_pct` signature, count/schema assertions run over all four splits, and the kinetics tests locate the first TRAIN-assigned read by mirroring the builder's permutation_v1 assignment (the old code assumed read 0 lands in train, which the permutation does not guarantee).

Zarr sourcing (also 2026-08-25): the fixture uses the small `cpg_*_subset.zarr` when present and otherwise builds a bounded temp zarr from the first 200 reads of the subset BAM. The full production zarrs are deliberately not candidates: the old fallback to `cpg_pos.zarr` (21 GB) put a whole-dataset conversion inside the session fixture (~40 min at 18 GB RSS on the login node before it was killed).

#### Session fixtures

| Fixture | What it does |
|---|---|
| `config` | Loads `configs/data.yaml` |
| `pos_zarr` / `neg_zarr` | Subset Zarr from disk, else a 200-read temp zarr built from the BAM |
| `pos_shards` / `neg_shards` | Runs `zarr_to_methyl_memmap_v2` (four-way split, seed 42) into temp directories |

#### Test classes

**`TestCpgExtraction`** &mdash; CpG window identification

| Test | Verifies |
|---|---|
| `test_all_windows_have_cg_at_center` | All windows have C at center, G at center+1 |
| `test_window_count_matches_zarr` | Total windows = 2x CpG sites in Zarr (forward + reverse) |
| `test_forward_and_reverse_alternate` | Windows written in fwd/rev pairs; both have CG at center |

**`TestKineticsAlignment`** &mdash; Kinetics values match Zarr source

| Test | Verifies |
|---|---|
| `test_forward_kinetics_match_zarr` | Forward window fi/fp match Zarr values at corresponding positions |
| `test_reverse_kinetics_match_zarr` | Reverse window ri/rp match Zarr with correct reverse indexing |
| `test_reverse_seq_is_rc_of_forward` | Reverse sequence is reverse complement of forward |

**`TestShardIntegrity`** &mdash; Shard format and metadata

| Test | Verifies |
|---|---|
| `test_shard_shape` | All shards are `(N, 32, 4)` |
| `test_mask_is_zero` | Mask channel is all 0.0 (no padding in CpG windows) |
| `test_no_nan_inf` | All values are finite |
| `test_seq_tokens_valid` | Sequence tokens in range [0, 4] |
| `test_schema_written` | `schema.json` in all four split dirs, recording scheme permutation_v1 and the seed |
| `test_splits_partition_all_windows` | The four split counts sum to 2x the CpG total and no split is empty |

**`TestDataLoaderIntegration`** &mdash; Dataset and DataLoader loading

| Test | Verifies |
|---|---|
| `test_dataset_loads` | `LabeledMemmapDataset` instantiates, len > 0 |
| `test_sample_shape` | Samples are `(32, 4)` float32; labels are scalar in {0.0, 1.0} |
| `test_model_input_channels` | Channel layout: col 0 = seq tokens, cols 1-2 = kinetics, col 3 = mask |
| `test_positive_label_is_one` | Positive samples have label 1.0 |
| `test_negative_label_is_zero` | Negative samples have label 0.0 |

---

### `test_zarr_to_memmap_fwdrev.py`

End-to-end tests for `scripts/zarr_to_memmap_fwdrev.py`, the 6-channel paired-kinetics SSL memmap creation script. Output channel layout `[seq, fi, fp, ri, rp, mask]` mirrors the tissue pipeline; one row per read segment, no RC duplication on disk.

The load-bearing detail under test is the v2 reverse-strand kinetics indexing: at every forward window `[start, end)` of a read of length `L`, output row channel 3 must equal source `ri[L-end:L-start][::-1]` (and likewise channel 4 for `rp`). The legacy SSL script (`zarr_to_memmap_instanceNorm.py`) uses `np.flip(read_rev[start:end])` instead, which is benign there because forward and reverse views are written as separate samples but is wrong for paired-channel output. A dedicated regression test fails if the new script silently regresses to the legacy indexing.

Uses the small `ob007_500k.zarr` (or any available `*.zarr` with seq/fi/fp/ri/rp) at `context=4096`, `shard_size=256`, `max_shards=1` for fast fixture turnaround.

| Test class | Test | Verifies |
|---|---|---|
| `TestSchema` | `test_schema_sidecar` | `schema.json` records `features=[seq,fi,fp,ri,rp,mask]`, `pad_idx=5`, and the `ri[L-end:L-start][::-1]` indexing convention |
|  | `test_shard_shape` | First shard is `(256, 4096, 6)` float16 |
|  | `test_seq_tokens_in_range` | Seq channel only contains values in `{0, 1, 2, 3, 4}` |
|  | `test_mask_is_binary` | Mask channel only contains values in `{0, 1}` |
| `TestKineticsFidelity` | `test_forward_kinetics_match` | Output `fi`/`fp` channels equal source zarr values at the same forward positions |
|  | `test_reverse_kinetics_use_v2_fix` | Output `ri`/`rp` channels equal `source_ri[L-end:L-start][::-1]` (the v2 fix) |
|  | `test_reverse_kinetics_do_NOT_match_legacy_indexing` | Discriminating regression test: output does NOT match the legacy `ri[start:end][::-1]` pattern. Catches a silent regression to the legacy bug. |
| `TestPadMask` | `test_pad_mask_layout` | For each row, mask is 0.0 over `[0, seg_len)` and 1.0 over `[seg_len, context)` with no interleaving |
| `TestNoRcDuplication` | `test_consecutive_rows_are_different_reads` | Row 0 and row 1 do not have identical seq channels (the legacy 4-channel pipeline wrote each read as fwd + RC reverse pairs; the fwdrev pipeline does not) |

Last run: 2026-05-06, 9 passed in ~50s on Gefion against `data/01_processed/ssl_sets/ob007_500k.zarr` (zarr v3 store, processed via the data_prep conda env).

---

### `test_zarr_to_methyl_memmap_fwdrev.py`

Sibling of the v2 test suite for the new 6-channel CpG val pipeline (`scripts/zarr_to_methyl_memmap_fwdrev.py`). Same v2 reverse-kinetics indexing fix, but applied to CpG-centered windows; one sample per CpG (vs. v2's two samples) since both fwd and rev kinetics now live in the same row.

Uses `cpg_pos_subset.zarr` if present, else `cpg_pos.zarr`, with `context=32`, `shard_size=4096`, `max_shards=1`.

| Test class | Test | Verifies |
|---|---|---|
| `TestSchema` | `test_schema_sidecar` | `schema.json` records `samples_per_cpg=1`, `pad_idx=5`, fwdrev source string |
|  | `test_shard_shape_and_dtype` | Train shard rows are `(32, 6)` float16 |
| `TestCpgExtraction` | `test_all_windows_have_cg_at_center` | Every row has C-token at index 15 and G-token at index 16 |
|  | `test_one_sample_per_cpg` | Total written rows are NOT ~2x the source CpG count (regression guard against the v2 two-samples-per-CpG behaviour leaking into the new pipeline) |
| `TestKineticsFidelity` | `test_forward_kinetics_match` | Output `fi`/`fp` for the first train CpG match the source zarr at `[win_start, win_end)` |
|  | `test_reverse_kinetics_use_v2_fix` | Output `ri`/`rp` equal source `ri[rev_start:rev_end][::-1]` where `rev_start = L-win_end, rev_end = L-win_start` |
|  | `test_reverse_kinetics_do_NOT_match_legacy_indexing` | Discriminating regression test: output does not match the legacy `ri[win_start:win_end][::-1]` indexing |
| `TestMask` | `test_mask_is_all_zero` | Every position of every CpG window has mask=0 (full window is real data) |
| `TestTrainValSplit` | `test_split_is_deterministic` | Two runs with `seed=42` produce identical row counts and bit-identical shard contents in both train and val splits |

Last run: 2026-05-06, 9 passed in ~7m30s on Gefion against `data/01_processed/ssl_sets/cpg_pos.zarr`. Wall time is dominated by the determinism test (which runs the script twice end-to-end on the full cpg_pos zarr); the fidelity tests themselves take ~1s each.

---

### `test_finetune_revamp.py`

Unit tests for the fine-tune stack: the F-series classifier variants (`SmrtEncoder.forward_to_layer`, `DirectClassifierMidLayer` / `WithDecoder` / `BigHead`), the LP-FT + LLDR optimizer wiring in `ds_grid_v3`, `select_best_ssl_checkpoint` against synthetic probe CSVs, and the `scripts/finetune.py` early-stopping and config-validation behaviour. Synthetic inputs only; no data files or GPU required.

The early-stopping tests drive `finetune.finetune()` directly on CPU with `evaluate` monkeypatched to return a scripted val-loss sequence, so each stopping rule is exercised deterministically.

| Test class | Test | Verifies |
|---|---|---|
| `TestEarlyStopping` | `test_stops_on_stale_val_loss` | Stops once no-new-best-val-loss evals reach `early_stop_patience` |
|  | `test_min_evals_guard` | `early_stop_min_evals` blocks stopping even when patience is long exceeded |
|  | `test_disabled_when_knobs_absent` | Absent knobs run the full schedule (backward compatible) |
|  | `test_patience_zero_disables` | `early_stop_patience: 0` disables stopping |
|  | `test_no_stop_while_improving` | A monotonically improving val loss never triggers a stop |
|  | `test_csv_header_unchanged` | The original 17 `results.csv` columns stay in place (analyze.py / ft_eval compatibility); the replicate provenance columns (`rep`, `seed`, `subset_offset`) are appended at the tail |
| `TestLoadConfigValidation` | `test_rejects_unknown_metric` | `load_config` asserts on a `select_metric` outside accuracy/auroc/auprc/f1/loss instead of silently scoring on accuracy |
|  | `test_accepts_known_metrics` | All five valid metrics load cleanly |
| `TestReplicateKnobs` | `test_offset_zero_is_identity` | `LabeledMemmapDataset(offset=0)` selects exactly the same rows as the pre-replicate constructor |
|  | `test_offset_chunks_are_disjoint` | `offset=limit` yields a chunk disjoint from offset 0, at the expected per-class rows, across a shard boundary |
|  | `test_offset_pool_exhaustion_raises` | A chunk that would run past the per-class pool raises instead of silently shrinking or overlapping |
|  | `test_offset_requires_limit` | `offset > 0` without a positive `limit` raises |
|  | `test_csv_rows_carry_provenance` | Every `results.csv` row carries `rep`/`seed`/`subset_offset` |
|  | `test_auroc_sibling_checkpoint_saved` | `best_ckpt_auroc.pt` is written with `select_metric: auroc` and the provenance fields, alongside the accuracy-selected `best_ckpt.pt` |

The earlier classes (`TestForwardToLayer`, `TestDirectClassifierMidLayer`, `TestDirectClassifierWithDecoder`, `TestDirectClassifierBigHead`, `TestLPFTOptimizer`, `TestSelectBestCheckpoint`) are documented in the module docstring.

Last run: 2026-11-02, 32 passed in 21s on GenomeDK (CPU, `.venv`), after the model.py split and clarity pass (the F-series classes stayed live; shared head helper, same keys). Before that 2026-09-01, 32 passed in 26s, after adding `TestReplicateKnobs` for the fine-tune replicate support (`--rep`: disjoint train chunk + derived seed).

---

### `test_predict_eval.py`

Covers the analysis step (Phase D): `scripts/predict.py`, `scripts/utils/load_classifier.py`, the `ft_eval.py` results walker, and `scripts/ft_collect.py`. The two checkpoint tests use real artifacts (the Phase C smoke checkpoint in `scratch/ft_smoke/` and a legacy supervised_53 d128 checkpoint) and skip when those are absent.

| Class | Test | Verifies |
|---|---|---|
| `TestIdentityRoundTrip` | `test_round_trip[0/20/7]` | `predict.identity_columns`'s vectorised (label, shard, row, shard_file) mapping returns exactly the tensor `LabeledMemmapDataset.__getitem__` yields at that index, across limit settings including an odd split |
|  | `test_balance_truncates_neg` | `balance=True` truncates the surplus negative shard before the limit arithmetic, as in training |
|  | `test_no_balance_dumps_every_row` | `predict --no-balance` (the m6A natural-prevalence path): no truncation, class counts equal the leaf totals, and the (label, shard, row) identity mapping still addresses the right tensor |
| `TestCollectResults` | `test_both_layouts_collected` | `_collect_results` walks 5-level legacy (`recipe/init/arch/n<size>`) and 4-level finetune.py (`recipe='flat'`) layouts in one pass; other depths ignored |
|  | `test_recipe_filter_only_hits_legacy_layout` | The recipes filter excludes legacy recipes but never the flat layout |
|  | `test_bare_leaf_is_rep_zero` | An unsuffixed `n<size>` leaf parses as rep 0 (pre-replicate rows keep their identity) |
|  | `test_replicate_leaf_parses` | `n<size>_r<rep>` parses into (size, rep) and coexists with the bare leaf of the same size |
|  | `test_malformed_leaf_skipped` | `n200_r`, `n_r1`, `nab`, `n200_s1` are all skipped, not misparsed |
| `TestLoadClassifierCkpt` | `test_finetune_arch_key` | `load_classifier_ckpt` rebuilds a finetune.py checkpoint (`arch` key): correct metadata, KineticsNorm restored, forward pass shape (B, 1) |
|  | `test_legacy_arch_cfg_key` | Same for a legacy ds_grid_v3 checkpoint (`arch_cfg` key) via the lazy import |
| `TestFtCollect` | `test_joins_and_fills_legacy` | Legacy (13-col) and replicate fteval CSVs join into one parquet; legacy rows get their factual provenance (rep 0, seed 42, offset 0), replicate rows keep theirs |
|  | `test_missing_csv_fails_loudly` | A missing input CSV exits with an error, never a partial parquet |
|  | `test_malformed_exp_flag_fails` | `--exp` without `NAME=CSV` form exits with usage guidance |

Last run: 2026-09-01, 15 passed in 15s on GenomeDK (CPU, `.venv`), after adding
the replicate-leaf walker tests and `TestFtCollect`.

---

### `test_legacy_leakage.py`

Checks whether the legacy parquet train/test split leaks windows from the same reads across splits. Read-level overlap would inflate evaluation metrics because CpG sites on the same read share kinetics context. Requires legacy parquet files on disk; skips if not found.

Can also run standalone: `python tests/test_legacy_leakage.py [train_path] [test_path]`

| Test | Verifies |
|---|---|
| `test_no_leakage` | Zero read_name overlap between train and test parquet files |

---

### `test_npy_to_m6a_memmap.py`

End-to-end tests for the fiberseq m6A conversion (`scripts/npy_to_m6a_memmap.py`), its reverse-translation audit (`scripts/audit_m6a_memmap.py`), and the reference scorer (`scripts/score_m6a_reference.py`): synthetic fibertools-format source dir (one-hot + /255 kinetics, fibers grouped, forced center T, ~13% positive) &rarr; shards &rarr; `LabeledMemmapDataset` &rarr; DataLoader, with the audit mapping every shard row back to its source row and re-checking the encoding. The real-file smokes convert a 20k-row prefix of the actual Revio train dir (audited against the source mmap as oracle) and jit-load the shipped fibertools 2.2 CNN against PS00109_2 rows; both skip when their data is absent.

| Class | Verifies |
|---|---|
| `TestExtraction` | Tokens == argmax over the source one-hot per routed row; center token T at offset 15; converter raises on two-hot and non-T-center malformations |
| `TestKinetics` | Shard kinetics == round(source * 255), float16-exact; /255 round-trips to the source domain exactly |
| `TestPaddingGeometry` | Offsets 0-7 and 23-31: seq 0, kin 0, mask 1; mask 0 inside the window |
| `TestPartitionAndShards` | partition.csv covers all fibers once and matches an independent re-derivation of fiber_permutation_v1; per-leaf row/label counts match the source; fiber assignments consistent across rows; schema.json fields in all leaves; shard shape/dtype/naming |
| `TestRoundTripAudit` | Audit passes on a clean conversion (full scan and sampled); flipping one token, one kinetics value, or one mask bit each fails it under the right counter |
| `TestDataLoaderIntegration` | `LabeledMemmapDataset` shapes and dir-derived labels; `KineticsNorm` fit leaves seq/mask untouched; DataLoader smoke |
| `TestEmptyDirRaises` | `LabeledMemmapDataset` raises `FileNotFoundError` on a missing pos/neg shard dir (the loud-error hardening from docs/status.md to-do #4) |
| `TestRealFileSmoke` | 20k-row prefix of `Revio.GM12878.244.ec.6_train_npy` converts and audits with zero mismatches |
| `TestReferenceMapping` | `build_score_frame` covers every source row once, gathers scores by source row, orders each leaf exactly as `leaf_source_indices` (the audit's write-order contract), and its (leaf, shard, shard_row) coordinates address shard data that matches the source row column for column; raises on a score-count mismatch |
| `TestReferenceScorerReal` | `torch.jit.load` of the shipped fibertools 2.2 CNN; 2k PS00109_2 rows score in [0, 1] with AUPR > 0.7 vs labels; t95 from their precision table is in (0, 1) with precision >= 0.95 at that score. Skips when the train-m6A-calling clone or PS00109_2 is absent |

Last run: 2026-08-27, 32 passed in 8s on GenomeDK (CPU, `.venv`).

---

### `test_strand_views.py`

Physical tests of the two strand views, written 2026-09-19 as Phase 1 of the reverse-strand fix (docs/indexing_bug_v3.md section 10; plan `~/.claude/plans/pasted-content-id-7305-make-a-graceful-shore.md`). The property under test is the chemistry, not a writer's slicing: IPD depends on the local sequence with the same offset profile on both strands, so in an aligned row the IPD at t is explained by the bases at t-4 .. t+1 and not by those at t+2 .. t+4. Each fixture is parametrized over the writer module under test and built through the writer's command line (the contract the gwf templates use), so a writer is tested by adding its module name to `ZARR_WRITERS`, `SSL_WRITERS` or `CPG_WRITERS`; the old writers stay listed as strict expected failures (`DEFECTIVE`, applied per test by `expect_defect`, so the layout test still passes on them) until they move to archive/ at fold-in.

Fixtures: `data/00_raw/labeled/unmethylated_subset.bam` (995 unaligned reads, no modification signal; 88,050 CpG windows per view over the four splits) and the first 1,000 records of `data/00_raw/unlabeled/da1_subset_10k.bam` (coordinate-sorted, 515 reverse-mapped, one supplementary record at 946). Built under pytest's tmp dir (node-local /tmp).

| Test | Defect | Verifies |
|---|---|---|
| `test_cpg_reverse_view_is_locally_aligned[cpg_writer]` | A | E[k, k'] = eta2 of IPD[k] by base[k'] over the windows of one parity; mean on the local band k' - k in [-4, 1] at least twice the mean on the mirror band k + k' in [27, 32], in the forward view AND the reverse view |
| `test_zarr_sequence_is_native[zarr_writer]` | B | the zarr read count equals the number of primary records with full-length kinetics tags, and every read equals the token-encoded `get_forward_sequence()` (positional replay of the BAM) |
| `test_ssl_views_by_mapping_strand[zarr_writer, ssl_writer]` | B, C | pooled eta2 of IPD[t] by base[t + d] over full 4096-base segments per (view, mapping strand): mean at d = -4 .. -2 at least three times the mean at d = +2 .. +4 in all four cells |
| `test_ssl_layout[zarr_writer, ssl_writer]` | (layout) | float16 (rows, 4096, 4); odd row = reverse complement of the even row before it over the real positions; same pad channel |
| `test_ssl_rows_equal_the_construction[zarr_writer, ssl_writer]` | C (exactness) | added 2026-09-22 once the construction had passed the physical tests: every even row equals `[seq, fi, fp][start:end]` and every odd row `[rc(seq[start:end])[::-1], ri[L-end:L-start], rp[L-end:L-start]]`, pad channel included, for first, middle and partial last segments; catches column swaps and off-by-one slips the pooled statistics cannot see |
| `test_cpg_v3_rows_pair_with_v2` | A (pairing) | the v2 and v3 CpG stores are identical except the odd rows' kinetics, which are each other's reverse |

Last run: 2026-09-19 (Phase 2, both writer generations listed), 8 passed / 5 xfailed in 92 s (`.venv`, cn-1055). The v3 writers pass: CpG local / mirror mass forward view 7.13, reverse view 5.96 (v2 reverse view 0.17); the v3 zarr holds 999 primary reads with every sequence equal to `get_forward_sequence()` (the old one 1,000 with 515 differing); segment cells with the v3 zarr and the v3 memmap writer forward-mapped even 10.54, odd 15.79, reverse-mapped even 9.63, odd 14.59. The old writers are strict expected failures whose assertion still runs (the first run of this file, before the v3 writers existed, was 3 failed / 1 passed in 36 s with CpG 7.13 / 0.17, 515 of 1,000 sequences differing, cells 10.4 / 1.05 / 1.00 / 0.064). The mixed combinations name the defect: v3 zarr with the old memmap writer fails the two odd cells (C: forward-mapped odd 1.04, reverse-mapped odd 0.9), the old zarr with the v3 memmap writer fails the two reverse-mapped cells (B: even 1.0, odd 1.09). 2026-09-22: `test_ssl_rows_equal_the_construction` passes for the v3 writer on either zarr and is a strict expected failure for the old writer (6 passed, 2 xfailed with the layout tests, 93 s); on the real yoran_raw_v3.memmap the same comparison over the first 300 reads (1,225 segments) has zero mismatches. `test_cpg_v3_rows_pair_with_v2` passes: the v2 and v3 CpG stores are identical except the odd rows' kinetics, which are each other's reverse. The argmax rule of the bug document ("IPD[k] is best explained by the base at k + 1") is not used because d = -4 and d = +1 compete (19 of 26 positions on the full fixture); see methodology 2026-09-19.

---

### `test_m6a_strand_views.py`

Physical tests of the strand views of the m6A store, written 2026-09-29 as the twin of `test_strand_views.py` (docs/indexing_bug_v3.md section 12 listed the store as not examined). The shards are a positional copy of the fibertools windows (`test_npy_to_m6a_memmap.py` covers the copy), so the frame under test is theirs: strand 0 rows come from a T in the read (sequence as read, `fi` / `fp`), strand 1 rows from an A (reverse complement, `ri` / `rp`). Same statistics and thresholds as the 5mC tests on the 15-base window (shard offsets 8 .. 22, centre T at window index 7, excluded as IPD position and as base position). There is no writer to parametrize and no BAM behind the windows, so the defective case is built from the same rows and listed as a strict expected failure: kinetics mirrored inside the window (defect A) and kinetics permuted over rows (sequence decoupled, what defect B leaves).

Rows: 4 `neg/train` shards of `m6a_2_2.memmap` evenly spaced over the leaf (52,288 negative windows), strand from the source's `strands.npy` through the sidecar's `source_row`. Skips when the store or the source is absent.

| Test | Defect | Verifies |
|---|---|---|
| `test_m6a_layout` | (layout) | centre token T in every row, tokens in 0 .. 3, both strands present in near-equal numbers |
| `test_m6a_strands_are_locally_aligned[kinetics]` | A | E[k, k'] = eta2 of IPD[k] by base[k'] per strand; mean on the local band k' - k in [-4, 1] at least twice the mean on the mirror band k + k' in [10, 15], on both strands |
| `test_m6a_offset_profile_is_upstream[kinetics]` | A, B | pooled eta2 of IPD[k] by base[k + d] per strand: mean at d = -4 .. -2 at least three times the mean at d = +2 .. +4 and at least ten times the sampling floor 3 / n (a ratio of two noise values cannot pass) |
| `test_fibertools_reverse_window_is_the_reverse_view` | (arithmetic) | the slicing of train-m6A-calling (`m6adata.py` lines 444 and 629 to 634) on a read with tags in PacBio order equals `comp(S[a:b])[::-1]` with `ri[L-b : L-a]` unflipped, the reverse view of indexing_bug_v3 section 2 |

Last run: 2026-09-29, 4 passed / 4 xfailed in 1 s (`.venv`, cn-1042). As stored: local / mirror mass strand 0 7.60, strand 1 9.20; upstream over downstream 12.8 and 35.8. Mirrored control 0.13 / 0.11 and 0.44 / 0.64; permuted control 0.77 / 0.94, with an upstream over downstream of 5.5 on strand 0 that is a ratio of two noise values (upstream 2e-5, below ten times the floor), which is why the floor condition is part of the test. The measurement on 25 shards with the per-fiber and downstream tests is analysis/m6a_strand_view_alignment (gwf target).

---

## Adding new tests

- Place new test modules in this directory, named `test_*.py`. They are automatically picked up by the gwf workflow &mdash; no changes to `workflow.py` needed.
- Reuse session fixtures from `conftest.py` if one is added, or define scoped fixtures in the module as done in `test_cpg_pipeline_fidelity.py`.
- Draw pipeline parameters from `configs/data.yaml` rather than hardcoding them, so tests stay correct when configuration changes.
- Prefer testing against the real sample BAMs rather than synthetic data where feasible &mdash; the point is to catch pipeline bugs that only surface with real PacBio data.

### `test_ssl_collect.py`

`scripts/ssl_collect.py`: the ssl_58 pretraining runs into `ssl_runs`, `ssl_probe_curves` and `ssl_attempts` parquets (report DAG phase 1, 2026-09-09). Fixtures are synthetic run dirs built in `tmp_path` by `_run_dir`: config.yaml, one `<job>.out` per attempt with the anchor lines and a CANCELLED line, a `reprobe_*.out` decoy, `checkpoints/step_*.pt` saved with torch and given hourly mtimes via `os.utime`, `probe_history_val1.csv`, and the TensorBoard event-file names under a logs root. 6 tests, no cluster data.

| Test | Verifies |
|------|----------|
| `test_single_run_facts` | Config, slurm-log (rows, parameters, steps per epoch, median it/s excluding the reprobe decoy), milestone, probe (first argmax on a top-1 tie, best AUROC, step 0), attempt (job, node, start from the event epoch, end and reason from the CANCELLED line) and encoder facts (numel sum without `pe.pe`, git hash) of one run |
| `test_completed_run_and_multiple_attempts` | Two attempts pair with two event files in time order; a log without a CANCELLED line ends at the last milestone's mtime; the surviving (last) attempt supplies the run's job start |
| `test_segments_selection_and_arch_order` | Segments of one arch keep command-line order, `arch_idx` follows first appearance, `selected` marks the segment holding the union's argmax, the continuation has null step-0 probe values |
| `test_selection_can_fall_in_the_base_segment` | The base run is `selected` when its probe holds the union maximum |
| `test_assertions` | Segments sharing a step, a probe csv missing a milestone, a log/event host mismatch and an event-count mismatch all raise |
| `test_no_runs_exits` | No `--run` exits |

### `test_ssl_curves_collect.py`

`scripts/ssl_curves_collect.py`: the pretraining loss of the ssl_58 and ssl_64 runs per 1,000-step bucket and per 10,000-step milestone, and the in-training probe of ssl_64, from the TensorBoard event files into `ssl_loss_curves`, `ssl_loss_milestones` and `ssl64_probe_curves` parquets (the loss-against-probe supplement figure, 2026-10-07). Fixtures are event files written by torch's `SummaryWriter` (the writer behind accelerate's tracker) into `tmp_path` and renamed to controlled start epochs, with a `learning_rate` scalar per step that the reader must skip. 6 tests, no cluster data, about two minutes (writing 100k records).

| Test | Verifies |
|------|----------|
| `test_reader_matches_the_writer` | The plain TFRecord reader returns every `train_loss` of a file the real writer produced, in step order, with the probe scalars |
| `test_resumed_attempt_keeps_the_later_value` | Two attempts in epoch order: the steps the resumed attempt re-logs keep its values, the duplicate count is reported |
| `test_keep_last_and_bucket_means` | `keep_last` on an unsorted step list with repeats; bucket ends, means and counts with a partial last bucket |
| `test_collect_tables` | Curves per bucket, milestones only for complete 10,000-step windows, the probe table of the named family only and its columns; no run of the probe family is an error |
| `test_probe_cadence_is_asserted` | A probe off the 10,000-step cadence is an assertion |
| `test_truncated_tail_and_corrupted_record` | Bytes of an incomplete record at the end of a file are skipped and reported; a flipped byte inside a record fails its checksum |

### `test_dataset_inventory.py`

`scripts/dataset_inventory.py`: BAM header (first read group and the whole header), memmap schema and shard-header, zarr, zarr-to-memmap tiling and partition facts in long format (dataset, item, JSON value, dtype, source). Fixtures: header-only BAMs written with pysam (one without LB / SM), memmap dirs in all three layouts (shards at the root, `<split>/`, `<class>/<split>/`) with small `shard_*.npy` files, a zarr v3 group, a partition.csv. 6 tests, no cluster data.

| Test | Verifies |
|------|----------|
| `test_encode_round_trip_and_flatten` | None, bools, numpy scalars, floats (repr round trip) and lists encode with the right dtype; nested dicts flatten to dotted keys |
| `test_bam_facts` | PM / PU / LB / SM and the DS kit fields of the first read group per BAM, nulls decode to None, the class from `NAME` lands in the item, sources are the BAM paths; over the whole header the read-group count, the sorted distinct instruments / movies / libraries / samples (a three-group multiplexed BAM) and @HD SO |
| `test_memmap_layouts_rows_and_schema` | Rows and shard counts per directory in each layout, the uniform fast path, every schema.json flattened under its directory path with list values intact |
| `test_uniform_fast_path_assertion` | Ragged shards fail the uniform check; a single shard cannot use it; the exact count without it |
| `test_zarr_and_partition` | reads = len(indptr) - 1, bases = data rows, fibers per split |
| `test_tiling` | The zarr tiled as its memmap: context from schema output_shape, views from reverse_complement, shard size from the first shard header; segments = views x ceil(length / context) summed; `reads_by_shard[s]` = reads completely written after s full shards (one straddling read stays out); the one-view case; `--tiling` without its zarr or memmap exits |
| `test_nothing_given_exits` | No inputs, or a memmap root without schema or shards, exits |

Last run: 2026-10-13, 7 passed (with test_report_registry, 13 in 1.3 s; conda env smrt-foundation, GenomeDK CPU), after the whole-header read-group facts and the `--tiling` section were added for ST3's read counts.

### `test_report_registry.py`


`scripts/utils/report_items.py` and `scripts/report_manifest.py` (report DAG phase 2, 2026-09-10). Static checks over every registered renderer script plus a synthetic manifest round trip; no cluster data beyond the declared inputs existing.

| Test | Verifies |
|------|----------|
| `test_scripts_inputs_and_outputs_exist` | Every registered script and declared input exists; outputs sit beside their script |
| `test_every_path_literal_is_declared` | Every quoted path literal in a renderer is a declared input or output (basenames resolve to an output beside the script or a declared input) |
| `test_declared_inputs_are_referenced_and_allowed` | Inputs are only `data/02_analysis/*.parquet`, `analysis/*/stats.json`, experiment configs or schema files, and each is referenced by the script |
| `test_outputs_written_and_unique` | Each output basename appears in its script; no output is claimed twice; MANIFEST.json is not an item output |
| `test_layer_rule` | No renderer mentions results.csv, checkpoints, dumps, probe histories, slurm logs or globs, imports the repo, or reads another renderer's output |
| `test_manifest_build_and_check` | Manifest hashes and sizes; `check` passes on a match and names the item for a changed input, a re-rendered output, a missing output, and registry / manifest mismatches |

- 2026-09-28: `tests/test_report_registry.py` after the switch of report/ to the corrected-store arms: 5 passed, 1 failed. The failure is `test_scripts_inputs_and_outputs_exist` on fig1c_5mc_ladder's declared input analysis/5mc_ipd_floor_v3/stats.json, which does not exist until the gwf target anchor_5mc_ipd_floor_v3 has run (the S3 curves parquets of the cpgv3 arms are in the same state). Passes once `gwf run report` has produced them; the code-path checks (path literals declared, inputs allowed, outputs written, layer rule) all pass.
- 2026-09-29: `tests/test_report_registry.py` after the chain rendered and with the new item `results_numbers` registered: 6 passed. The 09-28 failure is gone because the anchor and the cpgv3 curves now exist. The layer rule holds for the new script (inputs are the two collected parquets and three anchor stats files; it writes eight csv files beside itself).
- 2026-09-29: with the supplement item `s5_strand_views` registered: 5 passed, 1 failed. The failure is `test_scripts_inputs_and_outputs_exist` on its declared input analysis/5mc_strand_view_alignment/stats.json, absent until the gwf target analysis_5mc_strand_view_alignment has run; the code-path checks pass (the script reads two anchor stats files and writes svg and png beside itself, no stats.json of its own).
- 2026-09-29, after the 5mC anchor had run: 6 passed.
- 2026-10-14: with the supplement item `s2_frozen_random` registered (report/supplement/frozen_random/plot.py, one input ft_metrics.parquet, svg and png beside the script): 6 passed in 0.6 s (conda env smrt-foundation, GenomeDK CPU). `gwf run -d s2_frozen_random` would submit the item only.

### `test_pred_collect.py`

`scripts/pred_collect.py`: one row per prediction dump with provenance, AUPR and AUROC. Fixtures are synthetic dumps as `scripts/predict.py` writes them (float32 logit and its float32 sigmoid), built in `tmp_path`. 5 tests, no cluster data.

| Test | Verifies |
|------|----------|
| `test_metrics_match_sklearn_and_flag_prevalence` | row and positive counts, checkpoint step, AUPR and AUROC equal to scikit-learn on the logit, `ranked_by` = logit, `natural` true at 0.13 prevalence and false at 0.5 |
| `test_ranks_by_logit_when_prob_saturates` | a confident model (logits scaled by 12, more than half of the positives at prob = 1.0 exactly): the collected AUPR is the logit ranking and exceeds the prob ranking of the same dump by more than 0.01 |
| `test_dump_without_logit_raises` | a dump holding only `prob` raises; there is no fallback |
| `test_layouts_reps_and_experiment_merge` | both run-tree layouts, the `_r<rep>` suffix, a non-leaf directory skipped, experiments merged with the recipe column null where absent |
| `test_no_dumps_exits` | an empty tree exits |

Last run: 2026-09-29, 5 passed in 7 s (`.venv`, cn-1051), after the collector was changed to rank by logit (methodology 2026-09-29; the defect is measured in analysis/m6a_prob_saturation). On three real dumps the collector equals the diagnostic's logit ranking to 1e-12: from scratch d512 at 100k 0.950400 (prob ranking 0.910694), SSL fine-tuned d768 at 1k rep 0 0.907380 (0.830665), frozen random d256 at 5k rep 2 0.857782 (no tied row, 0.857782).

### `test_collect_index.py`

`scripts/collect_index.py` (the `collect_all` target's INDEX.md over the collected parquets, 2026-09-10). Synthetic parquets in `tmp_path`; 3 tests.

| Test | Verifies |
|------|----------|
| `test_purpose_patterns` | Fixed names and the `<exp>_runs` / `<exp>_curves` patterns resolve to their purpose text; an unknown name reads as unregistered |
| `test_describe_and_index` | Rows, columns and target per parquet; the markdown table and column list |
| `test_missing_parquet_exits` | A `--parquet` path that does not exist exits |

