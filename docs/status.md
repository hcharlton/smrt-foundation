# Research Status

*Last updated: 2026-08-25 (session end)*

## Active objective

**Part A report.** Hand-in **2026-10-09**, defense **2026-10-22**. The compute phase
is over; remaining work is the fine-tune grid, its analysis, and the report figures.

Headline result to defend: **fine-tuning an ssl_58 autoencoder encoder buys ~+0.1
AUROC at n=10k labelled samples over pure supervision**, decaying to ~0 at n=8M.

The phased consolidation plan
(`~/.claude/plans/analyze-workflow-py-in-the-distributed-sedgewick.md`) is COMPLETE
on the file-editing side: phases A, A2, B, C, D, E (+ short-queue routing addendum),
F, G (edit half), H (annotation half), I all done as of 2026-08-25. Outstanding
items are the user's: the F/G/docs commit blocks, the Phase G deletions and
git rm/mv set, job submissions, and reporting results into the [pending] log rows.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` 7-day cap but deep-queued; `gpu-short` = L40S on gn-1001, schedules
immediately, **2h walltime cap**, runs 2+ jobs concurrently). Gefion grant expired
2026-05-14. SSL runs must stage data to `$TMPDIR`.

## Workflow: 87-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring (CONFIG datasets, FINETUNE_EXPERIMENTS,
  SSL_EXPERIMENTS, register_* functions, shared `combo_out_dir` join,
  `resources_by_train_size` shallow-merge). `templates.py` = one template per job
  kind (`ANALYSIS_WALLTIME` = 2h, the gpu-short cap).
- finetune_example is the full 3x4 grid: archs d128_L4 {128,4,2} / d256_L8 {256,8,4}
  / d512_L8 {512,8,8} / d768_L8 {768,8,12} x inits {random, ssl_58_best auto_best} x
  n {10k, 100k, 8M} = 24 ft + 24 pred + 1 fteval + 4 reprobe (reprobes all
  completed). d128_L4 n_head MUST stay 2 (matches pretraining; a wrong head count
  loads silently and computes worse attention; comment in the config).
- Short-queue routing: n=10k/100k combos on gpu-short/2h, n=8M on gpu-h200/12h
  (`resources_by_train_size`; methodology 2026-08-25).
- `scripts/predict.py` dumps preds_{val3,train}.parquet per run dir (deterministic
  row identity; `--split-name train` reproduces the training subset exactly).
  `scripts/ft_eval.py evaluate` writes `<exp_dir>/inter_ssl_eval.csv` (val3).
- Gate snapshots `scratch/gwf_gate/00-04` (name<TAB>state): 03 vs 02 = exactly the
  26 grid targets, 04 identical to 03 (routing changes no states). The submission
  precondition (the A2-deferred status re-check) has PASSED.

## In flight (2026-08-25 midday)

| Job | What | State |
|---|---|---|
| 59404325 | ft_..._ssl_58_best_d128_L4_n10000 (gpu-short) | **COMPLETED, 4m54s**. Wiring validated end to end: new arch entry, n_head=2 encoder load, auto_best, gpu-short routing. Early stopping fired (26/40 evals, 5.8/20 epochs). Best val_auroc 0.766. Huge headroom under the 2h cap; grid submission unblocked |
| 59392175 (+resubmits) | d768 probe tail patch | 449/571 rows at the 2h kill; resubmit `sbatch scratch/reprobe_d768_tail.sh` until the log says "0 to process" (~122 left, 1-2 more runs); must FINISH before ssl_58_best d768 ft jobs start |
| 59481529 FAILED, fixed | ssl_size_d768_L8_long_gdk | Single-H200 shape works (staging, build, launch all fine) but the step-0 probe died on an EMPTY val set: probe_pos/neg_val still pointed at the two-way /val, gone since the four-way rebuild. Config repointed to val1. Resubmit: `gwf run ssl_size_d768_L8_long_gdk` |

## Plots (report/<name>/, self-contained, plain python; convention in adding_experiments.md)

- `report/auroc_scaling/plot.py`: the headline figure. Best val2 AUROC per combo,
  x = n (log), color = init, facet by arch; `--s53-overlay` for the legacy grid
  (verified pre-grid: 30 s53 combos); val3 points appear once inter_ssl_eval.csv
  exists. Robust to half-written results.csv from running jobs.
- `report/confidence_histogram/plot.py`: logit histograms by class from the pred
  parquets, init x split facets per arch, one file per train size; verified on the
  Phase D smoke fixture (`scratch/plot_smoke/`). Re-run both after the grid lands.
- Legacy EDA plots (report/eda/*, via plot.sh) repointed to
  `archive/configs/supervised.yaml`; plot.sh is marked legacy-EDA-only.

## Test suite (cleanup 2026-08-25)

**.venv is now the single test environment** (pysam + scipy installed there;
the torch-vs-pysam env split is over). Never run the suite in the
smrt-foundation conda env: gwf orchestration only, lacks
tensorboard/torchmetrics/scipy. Cleanup landed:
- `test_zarr_to_methyl_memmap_v2.py`: fixtures ported to the four-way builder
  signature (val_pct died at fa60a3a); split-aware count/schema assertions;
  kinetics tests locate the first TRAIN-assigned read by mirroring
  permutation_v1 (read 0 landing in train was never guaranteed). Fixture zarr
  sourcing bounded: subset zarr or a 200-read temp build from the BAM, never
  the full production zarrs (the old fallback ran a 21 GB conversion inside
  the fixture). 17 tests pass in ~2.5 min.
- `test_cpg_pipeline_fidelity.py`: ported from the deleted v1 API to v2 with a
  BAM-anchored oracle via extract_cpg_windows; the offline-normalization tests
  were dropped (no v2 subject: raw-on-disk by design). 18/18 pass, 15s.
- `test_ssl_shared_train.py` (new): the ssl_21 DDP invariants (probe on all
  ranks, barrier before training resumes) ported to the LIVE harness
  _shared_train.py, AST-based, covering both call sites. 3/3 pass.
- `test_ssl_21_train.py` and `test_legacy_vs_new_pipeline.py` retire to
  archive/ (their subjects are frozen or deleted; user git mv).

## Partition facts (recorded in methodology.md 2026-08-24/25)

- s53/54 trained on the FOUR-way split; val3 is disjoint from their training pool
  by construction (zarr-identity assumption recorded). fteval on legacy ckpts and
  the s53 overlay stand.
- **Never score two-way-trained models (e.g. supervised_20) on val3**: the two-way
  val was a permutation prefix, so old-train contains val3 entirely.
- Trust-the-probe-CSVs basis + the partition_reprobe_test_1 evidence recorded.
- d768 tail decision (patch, not prefix ArgMax) recorded.

## Established CpG results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | DirectClassifier d=128/L=4, full ds; never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24/25/29/30/58 | contrastive variants (ssl_50-57) failed or collapsed |
| ssl_58 autoencoder grid, best probe ~0.71 at d768 | ssl_58_*_long | small-RF masked autoencoder; auto_best picks best-probe milestone |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl_58 init ~= random at full data |

F-series findings shaping the recipe (detail in experiment_log / negative_results
2026-07-07): uniform LR 3e-4 + short schedule beats 3e-3 at d768; methods do not
differentiate at n=8M; SSL lift is low-n only (+7pp AUROC at 10k); best-val
checkpoint selection is load-bearing (late accuracy collapse, AUROC holds). The
genuinely-decoupled recipe (head 3e-3 / enc 3e-4) is the finetune_example default,
now first testable, with early stopping (patience 8 on val loss, min 10 evals).

## Next steps (user)

1. Run the handover blocks from the session log: Phase G deletions + git rm/mv,
   then the F, G, and docs commits.
2. Babysit the d768 tail to "0 to process". Then `gwf run -g finetune` (the d128
   test target is already in), `-g analysis` when combos land, and
   `gwf run ssl_size_d768_L8_long_gdk`.
3. Report back: d128_L4_n10000 elapsed + metrics (decides whether d768 n=100k
   stays on gpu-short), grid results into the [pending] experiment_log rows, then
   re-run both plot folders on the real outputs.
4. Open decision parked for later: fix or retire the val_pct-era v2 pipeline tests
   and the two v1-importing test modules.
