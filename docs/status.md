# Research Status

*Last updated: 2026-08-27*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline result to
defend: fine-tuning an ssl_58 autoencoder encoder buys ~+0.1 AUROC at n=10k
labelled samples over pure supervision, decaying to ~0 at n=8M.

Two workstreams: (1) run the CpG fine-tune grid, its analysis, and the report
figures; (2) add the fiberseq m6A downstream benchmark (plan:
`~/.claude/plans/i-d-like-to-engineer-quizzical-duckling.md`, phase-gated,
Phases 1+2+2b DONE, next 3).

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` deep-queued; `gpu-short` = L40S on gn-1001, 2h cap, schedules
immediately). SSL runs stage data to `$TMPDIR`. SSL jobs default to a single
H200: num_processes=1 skips NCCL; keep global batch = num_processes x
batch_size. Note: faststorage compresses transparently, so jobinfo
disk-write counters undercount ~2-3x on zero-padded float16 shards; verify
outputs by content, never by counters.

## Workflow: 95-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = one template per job
  kind. Gate snapshots in `scratch/gwf_gate/` (name<TAB>state, sorted);
  `06_post_refscores.tsv` is the current baseline. Snapshot command:
  `gwf status | awk '{print $2"\t"$3}' | sort` (field 1 is a state glyph).
- CAUTION: 13 stale Gefion-era data targets (`ob007_*`/`yoran_*` variants,
  subset memmaps) are shouldrun, so bare `gwf run` and `-g data`
  over-submit. Submit by name. `-g finetune` currently contains exactly the
  23 CpG grid combos (m6A Phase 3 not yet registered) and is safe.

## m6A benchmark (fiberseq, train-m6A-calling / Zenodo 7809229)

Reference doc: `docs/fiberseq_m6a_dataset.md` (sources, provenance, frame
convention, commands, expected totals, Phase 2b machinery + decision rule).

- Phase 1 DONE (committed): converter (fiber-level split, partition.csv
  sentinel), reverse-translation audit, tests; `LabeledMemmapDataset` raises
  on an empty shard glob.
- Phase 2 DONE (committed): gwf targets `m6a_{2_2,2_2_cell2,revio}` +
  `*_audit`. Conversions COMPLETED (row/pos/fiber totals exact). Audits:
  cell2 and revio PASSED (full scans, 0 mismatches); m6a_2_2 (91M rows)
  still RUNNING 2026-08-27 (job 60337961) -- confirm `ok` in its
  audit_report.json before Phase 3.
- Phase 2b DONE 2026-08-27 (code landed, jobs NOT yet submitted):
  `scripts/score_m6a_reference.py` jit-loads their final 2.2 CNN (2,737
  params, softmax col 0 = m6A prob), scores every source window, writes
  `<root>/reference_scores.parquet` (routing via the converter's own
  helpers; joins predict.py dumps on (split,label,shard,row); t95 = 0.6274
  in parquet metadata). Targets `m6a_2_2_refscores` /
  `m6a_2_2_cell2_refscores` (group data, CPU, data_prep env -- torch 2.9.1
  verified there). Gate: 95-target DAG, 06 vs 05 diff = exactly the 2 new
  targets. Smoke on the 50k scratch root: 16-20% suspect positives,
  <=0.05% suspect negatives (cross-platform mechanics check, in-band).
  Analysis probes ready, one figure per folder, run after refscores land:
  `report/m6a_label_noise`, `report/m6a_reference_scores_dist`,
  `report/m6a_reference_line` (all render clean; smoke-tested on scratch).
- Labels verified single-provenance: initial ipdSummary-GMM MM/ML tags only.
  Task probes (2026-08-26): center-IPD floor 0.9843/0.8632 AUROC/AUPR on
  PS00109_2, cross-cell 0.8584; benchmark window ~0.86 -> ~0.96 AUPR; draw
  the floor line in every m6A figure.
- Next: user submits `gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`
  (non-blocking), then Phase 3 (`m6a_baseline_2_2` config, d128_L4 random,
  n {100k, 8M}; FINETUNE_EXPERIMENTS append). Fully specified in the plan.

## SSL / grid state

- d768 reprobe tail DONE 2026-08-26: `probe_history_val1.csv` 571/571
  milestones. auto_best = step 3.52M, top1 0.7133. Figure:
  `report/d768_reprobe_curve/`.
- `ssl_size_d768_L8_long_gdk` plumbing test PASSED (job 59496809): TIME
  LIMIT kill is the designed exit (gwf shows `failed`). Relaunch resumes
  from latest with cached-embedding probe; bump the config walltime from 4h
  first.
- CpG grid SUBMITTED 2026-08-27 (all 23 remaining combos). As of the 06
  snapshot: 10 combos completed, 6 running, 7 (the n=8M tier) queued.
  auto_best checkpoints verified on disk for all four archs pre-submission
  (d128 0.6547@2.28M, d256 0.6816@0.14M, d512 0.7030@3.36M, d768
  0.7133@3.52M). d256's auto_best is a step-140k checkpoint (small models
  peak early); remember when reading its SSL arm.

## To do

1. m6a_2_2_audit must show `ok` (running, job 60337961; other two passed).
2. Grid in flight: `gwf run -g analysis` once the 23 combos land.
3. Submit refscores: `gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores`;
   then run the three report/m6a_* probe folders on the real sidecars.
4. m6A Phase 3 (FINETUNE_EXPERIMENTS append; after that, `-g finetune`
   sweeps include the m6A targets too).
5. Relaunch the gdk SSL long run when ready (raise walltime in its config).
6. Fill the [pending] rows in experiment_log.md (3x4 grid, refscores) when
   results land; re-run auroc_scaling / model_size_scaling /
   confidence_histogram on real outputs.
7. Optional cleanup: `data/tmp/fibertoolsMLTrain.tar.gz` + npz dir +
   `Revio_train_npy` duplicate (~45 GB, all re-derivable; wait for audits);
   retire or deliberately build the 13 stale data targets so group sweeps
   are safe again. One full `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. test_zarr_to_methyl_memmap_v2 17 pass,
test_cpg_pipeline_fidelity 18 pass, test_ssl_shared_train 3 pass,
test_npy_to_m6a_memmap 32 pass (2026-08-27, incl. real-file smoke, audit
round-trip, reference-scorer mapping + jit-load). Details: tests/readme.md.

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
