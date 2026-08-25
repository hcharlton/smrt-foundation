# Research Status

*Last updated: 2026-08-25 (afternoon)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Compute phase over;
what remains: run the fine-tune grid, its analysis, and the report figures.

Headline result to defend: fine-tuning an ssl_58 autoencoder encoder buys
~+0.1 AUROC at n=10k labelled samples over pure supervision, decaying to ~0
at n=8M.

The repo consolidation plan
(`~/.claude/plans/analyze-workflow-py-in-the-distributed-sedgewick.md`) is
complete; per-phase outcomes live there. Everything below is run-and-record.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` 7-day cap but deep-queued; `gpu-short` = L40S on gn-1001,
schedules immediately, 2h walltime cap, takes 2+ concurrent jobs). Gefion
grant expired 2026-05-14. SSL runs stage data to `$TMPDIR` (utilization
reclaim policy). SSL jobs default to a single H200: memory is rarely the
constraint, one GPU schedules fastest, and num_processes=1 skips NCCL/DDP
entirely; keep global batch = num_processes x batch_size when scaling up
(needs a per-sample loss, see methodology 2026-08-25).

## Workflow: 87-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring (CONFIG datasets, FINETUNE_EXPERIMENTS,
  SSL_EXPERIMENTS, register_* functions, shared `combo_out_dir` join,
  `resources_by_train_size` shallow-merge). `templates.py` = one template per
  job kind (`ANALYSIS_WALLTIME` = 2h, the gpu-short cap).
- finetune_example is the full 3x4 grid: archs d128_L4 {128,4,2} /
  d256_L8 {256,8,4} / d512_L8 {512,8,8} / d768_L8 {768,8,12} x inits
  {random, ssl_58_best auto_best} x n {10k, 100k, 8M} = 24 ft + 24 pred +
  1 fteval + 4 reprobe (reprobes all completed). d128_L4 n_head stays 2 to
  match its pretraining; a wrong head count loads silently and just computes
  worse attention (comment in the config).
- Queue routing: n=10k/100k combos on gpu-short/2h, n=8M on gpu-h200/12h
  (`resources_by_train_size`).
- `scripts/predict.py` dumps preds_{val3,train}.parquet per run dir
  (deterministic row identity; `--split-name train` reproduces the training
  subset exactly). `scripts/ft_eval.py evaluate` writes
  `<exp_dir>/inter_ssl_eval.csv` (val3).
- Gate snapshots in `scratch/gwf_gate/00-04` (name<TAB>state, sorted); 04 is
  the current baseline. Grid submission precondition passed.
- 2026-08-25: Gefion-era TB logs (32G) moved to `archive/training_logs/`;
  `training_logs/` is active-only (currently just the gdk run, which writes
  live). auto_best reads exp-dir probe CSVs so it is unaffected (verified
  post-move on d128_L4). TB viewing recipe: docs/tensorboard_genomedk.md.

## In flight (2026-08-25 afternoon)

| Job | What | Notes |
|---|---|---|
| 59496809 | ssl_size_d768_L8_long_gdk | RUNNING on gn-1003. Single-H200 shape validated by the failed 59481529 (staging, build, launch fine; died only on the stale two-way probe val path, fixed to val1 in 73a6c61). gn-1003 is safe now: no NCCL at num_processes=1. 4h plumbing test; success = checkpoints/latest + probe rows. Utilization diagnosed mid-run: training steady at 4.78 it/s (staging works, no IO tails), but the 1000-step eval block costs ~110-135s at ~0% GPU (~35-40% of wall at test cadence): dataloader-bound probe (3x re-read + re-forward) + 1.2 GB ckpt writes. Probe rewritten to cached embeddings, eval timings now logged (methodology 2026-08-25); lands next launch. Real cadence 10000 puts overhead at ~5% either way |
| 59496762 | d768 probe tail | resubmission running from 458/571; resubmit `sbatch scratch/reprobe_d768_tail.sh` until the startup line says "0 to process". Blocks the ssl_58_best d768 ft submissions (auto_best resolves at run time) |
| 59404325 done | ft_..._ssl_58_best_d128_L4_n10000 | COMPLETED, 4m54s on gpu-short. Validates the new arch entry, n_head=2 encoder load, auto_best, routing; early stopping fired (26/40 evals, 5.8/20 epochs); best val_auroc 0.766. Note: s53's d128 showed ~no lift; the random d128_L4 combo will say whether that was the head-count mismatch |

## To do

1. Tail to "0 to process", then `gwf run -g finetune` (23 combos left).
   Everything except the three ssl_58_best d768 targets can go earlier if
   impatient.
2. `gwf run -g analysis` once combos land (24 pred + fteval).
3. Fill the two [pending] experiment_log rows (3x4 grid; gdk run) and re-run
   the plot folders on real outputs.
4. Optional: one full `python -m pytest tests/` in .venv for a clean
   single-env record; add a loud error to LabeledMemmapDataset on a missing
   shard dir (a nonexistent path currently yields a silently empty dataset,
   which is how the gdk bug hid until metric compute).

## Plots (report/<name>/, self-contained, plain python; convention in adding_experiments.md)

- `report/auroc_scaling/plot.py`: the headline figure. Best val2 AUROC per
  combo, x = n (log), color = init, facet by arch; `--s53-overlay` for the
  legacy grid; val3 points appear once inter_ssl_eval.csv exists. Outputs svg/png.
- `report/model_size_scaling/plot.py`: AUROC vs d_model at fixed n (default
  10k), one line per init.
- `report/confidence_histogram/plot.py`: logit histograms by class from the
  pred parquets, init x split facets per arch, one file per train size.
- All three verified on pre-grid data; re-run after the grid + analysis land.
- Legacy EDA plots (report/eda/*, via plot.sh) point at
  `archive/configs/supervised.yaml`; plot.sh is legacy-EDA-only.

## Tests

.venv is the single test environment (pysam + scipy installed 2026-08-25;
the old torch-vs-pysam split is gone). The smrt-foundation conda env is for
gwf only and cannot run the suite. State after the 2026-08-25 repair
(details in tests/readme.md):

- test_zarr_to_methyl_memmap_v2: four-way fixtures, permutation-aware
  kinetics checks, zarr sourcing bounded to subset zarrs or a 200-read temp
  build (the old fallback ran a 21 GB conversion inside the fixture). 17 pass.
- test_cpg_pipeline_fidelity: ported to the v2 API, BAM-anchored oracle;
  offline-normalization tests dropped (raw-on-disk by design). 18 pass.
- test_ssl_shared_train (new): DDP probe invariants on the live
  _shared_train.py, AST-based. 3 pass. The ssl_21 and legacy-vs-new modules
  are archived.

## Partition facts (recorded in methodology.md 2026-08-24/25)

- s53/54 trained on the FOUR-way split; val3 is disjoint from their training
  pool by construction (zarr-identity assumption recorded). fteval on legacy
  ckpts and the s53 overlay stand.
- Never score two-way-trained models (e.g. supervised_20) on val3: the
  two-way val was a permutation prefix, so old-train contains val3 entirely.
- Trust-the-probe-CSVs basis + partition_reprobe_test_1 evidence recorded.
- d768 tail decision (patch, not prefix ArgMax) recorded.

## Established CpG results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | DirectClassifier d=128/L=4, full ds; never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24/25/29/30/58 | contrastive variants (ssl_50-57) failed or collapsed |
| ssl_58 autoencoder grid, best probe ~0.71 at d768 | ssl_58_*_long | small-RF masked autoencoder; auto_best picks best-probe milestone |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl_58 init ~= random at full data |
| First grid point: 0.766 AUROC at n=10k | finetune_example d128_L4 ssl_58_best | early stopping + decoupled LR recipe, gpu-short |

F-series findings shaping the recipe (detail in experiment_log /
negative_results 2026-07-07): uniform LR 3e-4 + short schedule beats 3e-3 at
d768; methods do not differentiate at n=8M; SSL lift is low-n only (+7pp
AUROC at 10k); best-val checkpoint selection is load-bearing (late accuracy
collapse, AUROC holds). The genuinely-decoupled recipe (head 3e-3 /
enc 3e-4) is the finetune_example default, now in its first real test.
