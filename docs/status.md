# Research Status

*Last updated: 2026-09-01 (replicate/error-bar infrastructure COMPLETE end to end, submission pending; m6A grid expansion in flight: 30 ft completed, preds + fteval running)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce on
BOTH benchmarks; the lift decays as labels grow. Shared five-size ladder
{1k, 5k, 10k, 100k, 8M}. Error bars on the low-n cells are wired and
awaiting one submission. Report writing.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`), L40S (`gpu-short` = gn-1001, 2h
cap, schedules immediately; `gpu-l40s` deep-queued). faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.

## Workflow: gwf DAG (419 targets post-replicates), data/ssl/finetune/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`);
  14/15 bracket the replicate wiring: 161 new targets, 0 removed, no
  completed target regressed.
- Submit BY NAME, terminal targets only (gwf chains the closure): 13 stale
  Gefion-era data targets are shouldrun and group sweeps pull them.
- m6a_pilot_2_2 RENAMED m6a_grid_2_2 2026-09-01 (verified: all 20 pilot
  targets completed under new names, nothing rerun). fteval balanced
  metrics stay barred from m6A tables; 10-row CSV backed up at
  scratch/inter_ssl_eval_m6a_pilot_10row_backup.csv.
- fteval targets now gpu-h200 / 8h (outgrew gpu-short's 2h cap with
  replicates); new `ft_collect` target (CPU) joins every experiment's
  fteval CSV into `data/02_analysis/ft_metrics.parquet` = the single
  by-hand analysis file, one row per (experiment, init, arch, size, rep).

## Replicates / error bars - code COMPLETE 2026-09-01, submission pending

Design (methodology 2026-09-01): replicate index r drives BOTH noise
sources: disjoint train chunk (per-class offset r*n, sorted shard order, no
RNG, auditable) + seed 42+r. Rep 0 is byte-identical to every existing run
(nothing re-ran; gate snapshots prove it). Both inits at rep r share the
chunk, so the ssl-minus-random lift is PAIRED per replicate.
`replicates_by_train_size: {1k: 5, 5k: 5, 10k: 3, 100k: 1 explicit}` in
finetune_example + m6a_grid_2_2; 8M unlisted = single-run. ~80 gpu-short
jobs per benchmark, zero H200 hours.

- finetune.py `--rep` (explicit --seed/--subset-offset overrides kept for a
  later decomposition arm); rep/seed/subset_offset in results.csv tail
  columns + ckpt meta; saves an auroc-selected sibling best_ckpt_auroc.pt
  (accuracy selection costs 1-3pp AUROC at n=1k - the bars must not be its
  artifact). Legacy combos lack the sibling -> aurocsel nulls, by design.
- LabeledMemmapDataset `offset` hook: loud pool-exhaustion errors,
  offset=0 bit-identical; norm stats come from the replicate's own chunk.
- ft_eval: leaf regex n<size>[_r<rep>] (leaf SUFFIX, never a subdir - the
  depth dispatch), group_by (init, arch, size, rep) - without rep the
  replicates would collapse into a best-of-N oracle. One val3 row per rep
  + *_aurocsel columns + provenance from ckpt meta.
- Figures: 5mc_model_size_scaling + 5mc_grid_gap draw mean + min-max
  whiskers + faint per-rep points where n_reps > 1 (gap paired per rep,
  sign consistency n_pos/n_reps in stats; no CIs at n<=5). Regression:
  legacy CSVs render values identical to the committed stats (12 cells).
  m6A endpoint figures stay single-run (preds are rep-0 only); the m6A
  replicate spread is read from the fteval collection instead.
- Verified: test_finetune_revamp 32/32, test_predict_eval 15/15, CPU
  smokes end to end (rep 1: seed 43, offset 1000, norm stats moved; 2
  per-rep fteval rows with aurocsel columns; 42-row collect parquet
  joining a legacy CSV).

Submission (after committing Phase 4): BACK UP both inter_ssl_eval.csv
(wholesale rewrite; rep-0 rows must reproduce the backup exactly = the
0-drift acceptance test), then `gwf run ft_collect` chains the closure:
160 rep fts -> fteval_finetune_example + fteval_m6a_grid_2_2 -> parquet.

## CpG (5mC) benchmark - grid COMPLETE at 40 combos (single-run tier)

2 inits x 4 archs x 5 sizes. Held-out val3 (fteval, 40 rows):
- n=1k lifts are capacity-ORDERED: d128 -0.023, d256 +0.076, d512 +0.098,
  d768 +0.098. n=5k: d128 -0.022, d256/d512 +0.061/+0.063, d768 +0.073.
  Random-init AUROC is arch-invariant at 1k (0.577-0.592). d768@1k is the
  largest SSL lift on either benchmark; 10k/100k/8M: +0.079..+0.102 /
  +0.022..+0.046 / +0.002..+0.004.
- d128_L4 NEGATIVE transfer at 1k/5k: recipe-induced feature destruction,
  NOT feature quality - CLOSED 2026-08-31 (frozen probe, scramble
  diagnostics, trajectories; negative_results written).
- FROZEN anchor (finetune_lown_frozen): at n=1k freezing matches-or-beats
  joint FT for 3 of 4 capacities (d512 0.7111 = best n=1k number); UNIFORM
  3e-4 does NOT rescue d128 (negative_results 2026-08-31). Report framing:
  fixed-recipe grid primary; frozen anchor = the low-n reference line;
  d256-d768 recipe-robust.
- IPD floor 0.5708 AUROC (idx 18, +3 from the C; the C itself 0.5449;
  report/5mc_ipd_floor, methodology 2026-09-01). ssl-d128@1k joint FT
  (0.5595) sits BELOW the floor. m6A floor = center T, 0.8643 AUPR.

Figures (5mc_ prefix, outputs untracked; conventions in
docs/adding_experiments.md): auroc_scaling, model_size_scaling (HEADLINE,
replicate-aware 2026-09-01), grid_gap (replicate-aware, paired lifts),
ipd_floor, confidence_histogram, lown_frozen_probe, lown_trajectories,
finetune_feature_drift, lown_recipe_trajectories.

## m6A benchmark - grid expansion in flight

Data: fiber-split conversions, full-scan audits 0 mismatches; refscores
t95 = 0.6274; ~21% suspect positives, ~0.5% suspect negatives. Exact val3
anchors: floor 0.8643 AUPR / 0.9843 AUROC; reference CNN 0.9654 / 0.9946.
Pre-registration (methodology 2026-08-27/28): AUPR at natural prevalence
on FULL val3; one table = one row set and one prevalence.

m6a_grid_2_2 expansion: 30 new ft combos COMPLETED 2026-09-01 10:14-11:14
(sacct, all COMPLETED); 30 preds + fteval running/queued on gpu-short at
last check - landing not yet confirmed, log row [pending]. One combo
(ssl d512 n5000) ran on post-replicate code: rep-0 semantics identical,
richer artifacts (20-col results.csv + aurocsel ckpt), fteval handles the
mix. Pilot val3 AUPR random -> ssl: 1k 0.8486 -> 0.9059 (+0.0573; random
BELOW floor), 5k +0.0146, 10k +0.0069, 100k +0.0015, 8M 0.9735 -> 0.9780
(random MATCHES the fibertools CNN on both brackets; ssl EXCEEDS it).
Bracket robustness committed (log 2026-08-28). Correction 2026-08-31:
n=1000 had 24 eval points; checkpoint selection operates at every size.

Figures: m6a_pilot_vs_floor, m6a_pilot_gap (single-run by design, docstring
note), m6a_confirmed_bracket, m6a_reference_trainsets, m6a_reference_line,
m6a_label_noise, m6a_reference_scores_dist, m6a_center_class_density,
m6a_model_size_scaling (fills when the grid preds land; single-run note in
stats), m6a_ipd_floor. Phrasing: "shipped-label benchmark", never m6A
ground truth.

## To do (next session)

1. Verify m6A preds + fteval landed (`gwf status | grep m6a_grid_2_2`),
   fill that [pending] log row, re-render the discovery-driven m6A figures,
   consider a per-arch m6a_grid_gap (5mc_grid_gap twin).
2. Replicates: commit Phase 4 (figures + docs), back up BOTH
   inter_ssl_eval.csv, submit `gwf run ft_collect` (chains 160 rep fts +
   both ftevals + parquet). After landing: 0-drift check of rep-0 rows vs
   backups, fill the two [pending] replicate log rows, re-render
   5mc_model_size_scaling + 5mc_grid_gap (bars appear), add the
   quantified-instability cross-reference to negative_results.md. Headline
   statistic: sign consistency of the paired per-rep lifts.
3. Report writing. Ready to cite: both five-size scaling stories,
   floor/reference framing, bracket robustness, AUPR metric defense,
   frozen-anchor methodology, replicate methodology (2026-09-01).
4. Optional extras still open: fp32/no-autocast arm (the --seed knob now
   exists; seed repeats are covered by the replicate design); cross-cell
   m6A eval.
5. Relaunch the gdk SSL long run when ready (raise walltime in its config
   first; resumes from checkpoints/latest). Target currently `failed`.
6. Cleanup: data/tmp fibertools tar/npz + Revio_train_npy duplicate (~45
   GB, re-derivable); retire or build the 13 stale data targets; one full
   `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. 91 tests; 2026-09-01 additions:
TestReplicateKnobs (offset identity/disjointness/loud errors, CSV
provenance, aurocsel sibling), replicate-leaf walker tests, TestFtCollect.
Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift capacity-ordered at n=1k (+0.076..+0.098, d128 NEGATIVE); +0.05-0.10 at 10k; ~+0.003 at 8M | finetune_example 40-combo grid | val3-confirmed (fteval); single-run, replicates pending |
| CpG low n: frozen readout matches-or-beats joint FT at n=1k for 3 of 4 archs; d128 deficit = recipe-induced feature destruction | finetune_lown_frozen (4 archs) + finetune_lown_sane_lr | frozen @1k 0.625/0.645/0.711/0.701 (d512 best, non-monotone; d256 = marginal exception, early auto_best ckpt); uniform 3e-4 does NOT rescue d128 (negative_results 2026-08-31) |
| m6A: SSL lift +0.057 AUPR at n=1k (random below floor), decaying; robust to label cleaning | m6a_grid_2_2 pilot tier (d768) | natural prevalence, full val3 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | ssl@8M exceeds their CNN on both brackets |
| m6A label noise: ~21% suspect positives at t95; both inits FIT them | report/m6a_label_noise + bracket | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: 2026-08-27; AUPR
conditionality: 2026-08-28; frozen-anchor attribution: 2026-08-31;
endpoint discipline: 2026-08-31; replicate design: 2026-09-01.
