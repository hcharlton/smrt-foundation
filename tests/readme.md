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

## Test data

Tests look for BAM files in `data/00_raw/labeled/`, trying subset files first for speed and falling back to full files:

| Positive (methylated) | Negative (unmethylated) |
|---|---|
| `methylated_subset.bam` | `unmethylated_subset.bam` |
| `methylated_hifi_reads.bam` | `unmethylated_hifi_reads.bam` |

The first file found (in the order above) is used. If neither exists the test session is skipped. Intermediate artifacts (Zarr stores, memmap shards) are created in temporary directories managed by pytest and cleaned up automatically.

## Configuration

All pipeline parameters are read from `configs/data.yaml` so that tests stay in sync with the production pipeline:

- **`data`** section: `token_map`, `rc_map`, `kinetics_features` (used by `bam_to_zarr` and the tests)
- **`cpg_pipeline`** section: `context`, `fwd_features`, `rev_features`, `shard_size` (used by `zarr_to_methyl_memmap_v3` and the tests)

If you change a pipeline parameter (e.g. window context, feature set), update `configs/data.yaml` and the tests will automatically use the new values.

---

## Test modules

Every module runs on a CPU. The modules of the fine-tuning layer and of the collectors build their own inputs in a temporary directory; the pipeline modules read the BAMs above or a store, and skip where it is absent.

### Data pipeline

| Module | What it checks | Reads |
|---|---|---|
| `test_cpg_pipeline_fidelity.py` | BAM to Zarr to CpG windows (`bam_to_zarr`, `zarr_to_methyl_memmap_v3`): every kinetics value around every CpG of the BAM is in the shards, in both strand views; the split routing; the shard structure and schema | the labelled BAMs |
| `test_strand_views.py` | The physics of the two strand views written by the v3 writers: the IPD at a position is explained by the bases upstream of it and not by those downstream, in the forward and in the reverse view; the segment writer refuses a zarr that does not declare native orientation | `da1_subset_10k.bam` and the labelled BAMs |
| `test_m6a_strand_views.py` | The same property on the m6A store, by the strand of the source window | `m6a_2_2.memmap` and its source arrays |
| `test_npy_to_m6a_memmap.py` | The fibertools arrays to labelled shards (`npy_to_m6a_memmap`), the fibre-level split, the dataset and loader on top, and the reverse-translation audit | generated arrays; one smoke on the source directory |
| `test_ssl_pair_val.py` | The pair validation set (`build_ssl_pair_val`): directory structure, the exact gap between the two views, the per-gap budget, the dataset that loads it | generated shards |
| `test_kinetics_norm.py` | `KineticsNorm` with four kinetics channels, the channels it leaves untouched, the save and load of its statistics | generated windows |

### Model and pretraining

| Module | What it checks |
|---|---|
| `test_model.py` | The encoder's layer read-out, the two classifier classes (one logit from the centre latent through the shallow readout), and that a pretraining encoder loads into the classifier key for key |
| `test_autoencoder.py` | `SmrtAutoencoder`, `SmrtDecoder` and the masked reconstruction loss |
| `test_large_pretrain.py` | Random cropping, periodic checkpointing and the learning-rate schedule of the pretraining loop |
| `test_ssl_shared_train.py` | Static analysis of the pretraining trainer: the probe runs on every rank and a barrier follows it |
| `test_resume_compatible.py` | `check_resume_compatible`: a resume refuses a different architecture and warns on a different git hash |

### Fine-tuning

| Module | What it checks |
|---|---|
| `test_config.py` | The registry: the frozen dataclasses, the candidate milestones, the run census (18,408), names, paths and partition keys, the resources by rung; the module imports with the standard library alone |
| `test_chunks.py` | The label blocks: the arithmetic of the halves, the stride per rung on the real pool sizes, disjoint replicates, nested budgets, strided reads across shards, the two persisted tables |
| `test_training.py` | Step budgets and the evaluation schedule, the norm, head initialisation by seed, cached features equal to the whole model, the milestone probe, the step loop |
| `test_selection.py` | First maxima over steps, milestones and recipes; the logistic-regression probe |
| `test_scoring.py` | The ranking and threshold metrics on float64 logits; both checkpoint formats |
| `test_tables.py` | The one writer and the schemas of the run tables; one scan over run folders |
| `test_run.py` | `training.run_one` from the seed to the files for every kind of run; the result rows equal a reloaded checkpoint; a wrong or missing table stops the run before a shard is read |
| `test_scripts_smoke.py` | The six scripts as subprocesses in DAG order on a small registry; the shape and the size ceiling of each script |
| `test_workflow_registry.py` | `workflow.py` under a stand-in for gwf: the target census (18,476), the frozen data and pretraining targets against `fixtures/frozen_targets.json`, no code among the inputs of a run, the gates and the four single targets |

### Collectors and the tree

| Module | What it checks |
|---|---|
| `test_ssl_collect.py` | `ssl_collect`: the facts of a run, its milestones and its job attempts from a generated run tree; how an attempt's end is read; the assertions |
| `test_ssl_curves_collect.py` | `ssl_curves_collect`: the event-file reader against files written by the TensorBoard writer, a resumed attempt, the bucket and milestone means, a truncated tail and a corrupted record |
| `test_dataset_inventory.py` | `dataset_inventory`: BAM header, schema, shard, zarr, tiling, staged-subset and partition facts from generated artifacts |
| `test_collect_index.py` | `collect_index`: the index of the collected parquets and the purpose of each |
| `test_no_legacy_references.py` | No file of the tree names a store, an encoder, an experiment or a script of the retired generation |

## Adding new tests

1. Create a new file `tests/test_<name>.py`.
2. Read pipeline parameters from `configs/data.yaml`, never hardcode them.
3. Build inputs in `tmp_path` where possible; a test that needs a store or a BAM skips when it is absent.
4. Add a row to the table above.
