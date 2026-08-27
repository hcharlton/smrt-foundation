# Research Status

*Last updated: 2026-08-27*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline result to
defend: fine-tuning an ssl_58 autoencoder encoder buys ~+0.1 AUROC at n=10k
labelled samples over pure supervision, decaying to ~0 at n=8M.

Two workstreams: (1) run the CpG fine-tune grid, its analysis, and the report
figures; (2) add the fiberseq m6A downstream benchmark (plan:
`~/.claude/plans/i-d-like-to-engineer-quizzical-duckling.md`, phase-gated,
Phases 1+2 DONE, next 2b).

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` deep-queued; `gpu-short` = L40S on gn-1001, 2h cap, schedules
immediately). SSL runs stage data to `$TMPDIR`. SSL jobs default to a single
H200: num_processes=1 skips NCCL; keep global batch = num_processes x
batch_size. Note: faststorage compresses transparently, so jobinfo
disk-write counters undercount ~2-3x on zero-padded float16 shards; verify
outputs by content, never by counters.

## Workflow: 93-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = one template per job
  kind. Gate snapshots in `scratch/gwf_gate/` (name<TAB>state, sorted);
  `05_post_m6a.tsv` is the current baseline.
- CAUTION: 13 stale Gefion-era data targets (`ob007_*`/`yoran_*` variants,
  subset memmaps) are shouldrun, so bare `gwf run` and `-g data`
  over-submit. Submit by name. `-g finetune` currently contains exactly the
  23 CpG grid combos (m6A Phase 3 not yet registered) and is safe.

## m6A benchmark (fiberseq, train-m6A-calling / Zenodo 7809229)

Reference doc: `docs/fiberseq_m6a_dataset.md` (sources, provenance, frame
convention, commands, expected totals). Sources: `data/00_raw/labeled/m6a/`.

- Phase 1 DONE (committed): `scripts/npy_to_m6a_memmap.py` (fiber-level
  split, partition.csv sentinel), `scripts/audit_m6a_memmap.py`
  (reverse-translation full-scan gate), `tests/test_npy_to_m6a_memmap.py`
  (25 pass), `LabeledMemmapDataset` now raises on an empty shard glob.
- Phase 2 DONE (committed): gwf targets `m6a_{2_2,2_2_cell2,revio}` +
  `*_audit`. Conversions COMPLETED 2026-08-26 (row/pos/fiber totals exact).
  Audits: m6a_2_2_cell2 and m6a_revio PASSED (full scans, 0 mismatches);
  m6a_2_2 (91M rows) still running 2026-08-27 -- confirm `ok` in its
  audit_report.json before Phase 3.
- Labels verified single-provenance: initial ipdSummary-GMM MM/ML tags only;
  nothing shipped is semi-supervised-refined. The semi files are redundant
  re-draws; Revio val files leak 100% of fibers vs train. ip/pw_means are
  per-fiber per-base medians, unused anywhere, dropped.
- Task probes (`report/m6a_*`, logged in experiment_log 2026-08-26):
  center-IPD floor 0.9843 AUROC / 0.8632 AUPR on PS00109_2, cross-cell
  0.8584 (their supervised CNN cross-cell AP 0.859 = the floor); Revio
  0.9058. Sequence-only shortcut 0.746 / 0.263 (chance 0.129). Linear
  kinetics ladder tops at 0.887 AUPR. Benchmark window ~0.86 -> ~0.96 AUPR;
  draw the floor line in every m6A figure. Their production CNN is 2,737
  params vs d128_L4's 1.23M (449x).
- Next: Phase 2b (score all windows with their shipped CNN via
  `torch.jit.load`; sidecar parquet = reference line + label-noise
  sensitivity), then Phase 3 (`m6a_baseline_2_2` config, d128_L4 random,
  n {100k, 8M}). Both fully specified in the plan file.

## SSL / grid state

- d768 reprobe tail DONE 2026-08-26: `probe_history_val1.csv` 571/571
  milestones, steps 0-5.7M. auto_best (argmax probe_top1, unsmoothed) =
  step 3.52M, top1 0.7133; best auroc 0.7917 at 5.29M; the tail was flat so
  the pick is legitimate. Figure: `report/d768_reprobe_curve/`.
- `ssl_size_d768_L8_long_gdk` plumbing test PASSED (job 59496809): full 4h
  walltime, TIME LIMIT kill is the designed exit (gwf shows `failed`).
  checkpoints/latest complete, probe rows to step 41k, steady 4.78 it/s.
  `gwf run -g ssl` (or by name) relaunches resuming from latest and picks up
  the cached-embedding probe + cadence 10000 = the real long run; bump the
  config walltime from 4h first.
- CpG grid SUBMITTED 2026-08-27 (`gwf run -g finetune`, all 23 remaining
  combos in flight). Pre-submission audit passed: data inputs present
  (four-way splits), auto_best resolves for all four archs with the argmax
  checkpoint on disk (d128 0.6547@2.28M, d256 0.6816@0.14M, d512
  0.7030@3.36M, d768 0.7133@3.52M), n_head parity ft==ssl everywhere, no
  partial out dirs, upstream data + reprobe targets all completed.
  Observation: d256's auto_best is a step-140k checkpoint (small models
  peak early); remember when reading its SSL arm. finetune.py preloads
  train+val to GPU (~4.6 GB at n=8M), no dataloader in the loop, so no
  utilization-reclaim risk beyond the startup read.

## To do

1. Audits: m6a_2_2's audit_report.json must show `ok` (other two passed).
2. Grid in flight (23 combos): `gwf run -g analysis` once they land.
3. m6A Phase 2b, then Phase 3 (FINETUNE_EXPERIMENTS append; after that,
   `-g finetune` sweeps include the m6A targets too).
4. Relaunch the gdk SSL long run when ready (raise walltime in its config).
5. Fill the [pending] 3x4-grid row in experiment_log.md when results land;
   re-run the report plot folders (auroc_scaling, model_size_scaling,
   confidence_histogram) on real outputs.
6. Optional cleanup: `data/tmp/fibertoolsMLTrain.tar.gz` + npz dir +
   `Revio_train_npy` duplicate (~45 GB, all re-derivable; wait for audits);
   retire or deliberately build the 13 stale data targets so group sweeps
   are safe again. One full `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. test_zarr_to_methyl_memmap_v2 17 pass,
test_cpg_pipeline_fidelity 18 pass, test_ssl_shared_train 3 pass,
test_npy_to_m6a_memmap 25 pass (2026-08-26, incl. real-file smoke and audit
round-trip). The dataset.py empty-glob raise passed its regression gate
(v2 + predict_eval modules, 25 pass, 2026-08-26). Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 (complete val1 curve) | ssl_58 d768_L8_long | auto_best = step 3.52M |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl init ~= random at full data |
| First grid point: 0.766 AUROC at n=10k | finetune_example d128_L4 ssl_58_best | early stop, gpu-short |
| m6A center-IPD floor 0.984 AUROC / 0.863 AUPR (2.2) | report/m6a_ipd_floor_crosscell | labels IPD-derived, partly circular |

Partition facts (four-way split, val3 discipline) and the trust-the-probe-CSV
basis: methodology.md 2026-08-24/25. F-series recipe findings: experiment_log
2026-07-07.
