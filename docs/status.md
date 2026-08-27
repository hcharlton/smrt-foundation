# Research Status

*Last updated: 2026-08-27*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline result to
defend: fine-tuning an ssl_58 autoencoder encoder buys ~+0.1 AUROC at n=10k
labelled samples over pure supervision, decaying to ~0 at n=8M.

Two workstreams: (1) run the CpG fine-tune grid, its analysis, and the report
figures; (2) the fiberseq m6A downstream benchmark (plan:
`~/.claude/plans/i-d-like-to-engineer-quizzical-duckling.md`, phase-gated,
Phases 1+2+2b DONE and verified; Phase 3 code EXECUTED, awaiting git +
named submissions).

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` deep-queued; `gpu-short` = L40S on gn-1001, 2h cap, schedules
immediately). SSL runs stage data to `$TMPDIR`. faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.

## Workflow: 108-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = one template per job
  kind. Gate snapshots in `scratch/gwf_gate/`; `07_post_pilot.tsv` is the
  current baseline (`gwf status | awk '{print $2"\t"$3}' | sort`).
- CAUTION: submit BY NAME. 13 stale Gefion-era data targets are shouldrun,
  and `-g finetune`/`-g analysis` now also include the unrun m6A pilot
  targets (incl. its 8M tier).

## m6A benchmark (fiberseq, train-m6A-calling / Zenodo 7809229)

Reference doc: `docs/fiberseq_m6a_dataset.md`. Metric pre-registration:
methodology.md 2026-08-27. Primary metric = AUPR at natural 12.9% prevalence
on FULL val3; AUROC secondary (saturated); one table = one row set and
prevalence; combos count only above the per-split floor.

- Data DONE + verified: conversions and full-scan audits all PASSED,
  including m6a_2_2 (91,157,133 rows, 0 mismatches, 2026-08-27).
- Reference scoring DONE (real numbers, report/m6a_* figures rendered):
  t95 = 0.6274. Their final 2.2 CNN on OUR honest splits: val2 0.9946
  AUROC / 0.9659 AUPR, val3 0.9946 / 0.9654, cell2 test 0.9944 / 0.9643.
  Exact per-split floor: val3 0.9843 / 0.8643, cell2 0.9838 / 0.8589.
  Benchmark window on val3: 0.864 -> 0.965 AUPR (~10pp). Label noise:
  suspect positives ~21.0% on every 2.2 split (split-invariant; 22.5%
  cell2), suspect negatives ~0.5%; above their implied 10-18% band but
  audits are byte-exact -> property of the GMM labels; 79% confirmable
  positives = practical ceiling.
- Phase 3 EXECUTED 2026-08-27 (uncommitted): `m6a_pilot_2_2` = d768_L8
  (h12) x {random, ssl_58_best auto_best frozen on CpG val1 probe} x
  n {10k, 100k, 8M}; 13 new targets (6 ft + 6 pred + 1 fteval), gate 07 vs
  06 clean, CpG pred specs byte-identical, no new reprobe (d768 dedups).
  predict.py `--no-balance` (test-pinned) + predict_combo natural_val3
  param -> pilot pred targets dump full val3 at natural prevalence.
  Figures: report/m6a_pilot_vs_floor (discovery-driven, floor + reference
  rules, balanced dumps auto-excluded), report/m6a_reference_line now
  exact-per-split. CPU smokes: random d768 combo trained + checkpointed on
  m6a train (eval 1 val_auroc 0.99 on 4k-row val sample); ssl_58_best
  auto_best smoke ran same way. Caveat pre-registered: windows are 17/32
  padding, unseen in pretraining.
- Extension model: config-only (all four ssl_exp_dirs declared; add an
  arch = one line). Multi-arch m6A grid = next plan, gated on pilot delta.

## SSL / grid state

- CpG grid (24 combos incl. the pre-existing d128 n10k): 17 completed,
  3 running, 4 queued (the 8M tail) as of snapshot 07. `-g analysis` (24
  pred + fteval) once all land - but note the m6A caution above: run the
  CpG analysis targets BY NAME or submit analysis only after deciding on
  the pilot targets too.
- d768 reprobe tail DONE: auto_best = step 3.52M, top1 0.7133.
- `ssl_size_d768_L8_long_gdk`: plumbing test passed; relaunch resumes from
  latest (bump config walltime from 4h first).

## To do

1. Commit Phase 3 (files listed in the walkthrough / git block).
2. Submit pilot cheap tier BY NAME: ft_m6a_pilot_2_2_{random,ssl_58_best}_
   d768_L8_n{10000,100000} (gpu-short; d768@10k = the CpG-headline delta
   point). 8M pair when gpu-h200 clears the CpG tail.
3. pred_m6a_pilot_2_2_* by name as combos land, then
   `python report/m6a_pilot_vs_floor/plot.py`; fill the pilot [pending]
   experiment_log row; Analysis B (confirmed-subset robustness join) after.
4. CpG grid: analysis targets once the 8M tail lands (by name).
5. Relaunch the gdk SSL long run when ready (raise walltime in its config).
6. Optional cleanup: data/tmp tarball + npz + Revio_train_npy duplicate
   (~45 GB; audits all passed so safe now); retire or build the 13 stale
   data targets; one full `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. test_zarr_to_methyl_memmap_v2 17,
test_cpg_pipeline_fidelity 18, test_ssl_shared_train 3,
test_npy_to_m6a_memmap 32, test_predict_eval 9 (2026-08-27: incl. the
--no-balance natural-prevalence case). Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 (complete val1 curve) | ssl_58 d768_L8_long | auto_best = step 3.52M |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl init ~= random at full data |
| First grid point: 0.766 AUROC at n=10k | finetune_example d128_L4 ssl_58_best | early stop, gpu-short |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | exact per split; their leaky-split 0.9996 does not survive de-leaking |
| m6A label noise: ~21% suspect positives at t95, split-invariant | report/m6a_label_noise | 79% confirmable = ceiling; suspect negatives ~0.5% |

Partition facts (four-way split, val3 discipline) and the trust-the-probe-CSV
basis: methodology.md 2026-08-24/25. m6A conversion contract + metric
pre-registration: methodology.md 2026-08-27.
