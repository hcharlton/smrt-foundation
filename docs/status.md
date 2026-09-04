# Research Status

*Last updated: 2026-09-01 (replicates LANDED and analyzed: 39/39 non-d128 5mC lifts positive, 52/52 m6A paired gaps positive, m6A d128@10k negative cell = draw noise; bar figures rendered)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce on
BOTH benchmarks; the lift decays as labels grow. Shared five-size ladder
{1k, 5k, 10k, 100k, 8M}. Error bars are in: the headline is now a
sign-consistency statement, not a single-run one. Report writing.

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
- m6a_pilot_2_2 RENAMED m6a_grid_2_2 2026-09-01 (verified, nothing rerun);
  fteval balanced metrics stay barred from m6A tables.
- fteval targets on gpu-h200 / 8h; `ft_collect` joins every experiment's
  fteval CSV into `data/02_analysis/ft_metrics.parquet` = the single
  by-hand analysis file (264 rows: 120 + 120 + 8 frozen + 16 sane_lr).

## Replicates / error bars - LANDED 2026-09-01

Design (methodology 2026-09-01): rep r = disjoint train chunk (per-class
offset r*n) + seed 42+r; inits PAIRED per chunk; 5/5/3 reps at 1k/5k/10k,
100k + 8M single-run. Verification on landing: rep-0 0-drift vs committed
stats max 2.9e-06 (5mC, 40 cells) and 2.4e-07 vs the m6A pilot backup -
residual = fteval's L40S -> H200 move, pure device arithmetic. All 80
replicate rows per benchmark carry aurocsel columns.

Results (per-rep fteval val3, paired lifts):
- 5mC: n=1k d256 +0.062 +- 0.027, d512 +0.106 +- 0.025, d768 +0.112 +-
  0.014 (worst rep +0.098) - ALL 5/5 positive; 5k similar; 10k 3/3
  positive (+0.063..+0.087). 39/39 non-d128 pairs positive; single-run
  values sit inside the spreads; capacity ordering of the mean holds.
- 5mC d128: -0.018 +- 0.031 at 1k, -0.020 +- 0.036 at 5k - negative in
  4/5 draws (one flips +0.031); at 10k mixed (+0.011 +- 0.064, ssl-d128
  AUROC sd 0.091, range 0.18: the instability extends to 10k). Report
  language: "negative in 4 of 5 draws", not a certainty.
- m6A (balanced fteval = stability measure; pre-registered natural-AUPR
  endpoint stays rep-0/preds): 52/52 paired gaps positive across ALL
  archs (1k +0.005..+0.006, 5k +0.002, 10k +0.001); the gap is the same
  order as the per-cell sd - only the pairing resolves it. d128@10k, the
  grid's ONLY negative endpoint cell: rep 0's draw is the negative one,
  reps 1/2 flip positive -> draw noise, NOT negative transfer.
- Selection check: aurocsel-minus-accsel val3 AUROC mean +0.009 (random) /
  +0.003 (ssl), max +0.034 - real but small vs the lifts, larger for
  random, so the bars are not an accuracy-selection artifact.

Logs updated: both replicate log rows filled; negative_results 2026-09-01
addendum (what replicated, what did not); bars rendered in
5mc_model_size_scaling + 5mc_grid_gap. One-line dtype fix in the scaling
plot (Int64 rep cast for legacy-CSV concat) pending commit.

## CpG (5mC) benchmark - grid COMPLETE, replicated at low n

2 inits x 4 archs x 5 sizes; 1k/5k x5 reps, 10k x3.
- n=1k lift capacity-ordered in the mean: d128 -0.018, d256 +0.062, d512
  +0.106, d768 +0.112 (d768 edges d512 once averaged). Random-init AUROC
  arch-invariant at 1k. 100k/8M single-run: +0.022..+0.046 / +0.002..+0.004.
- d128_L4 negative transfer at 1k/5k: recipe-induced feature destruction
  (CLOSED 2026-08-31), now "4 of 5 draws" with quantified spread.
- FROZEN anchor (finetune_lown_frozen, single-run): at n=1k freezing
  matches-or-beats joint FT for 3 of 4 capacities (d512 0.7111); UNIFORM
  3e-4 no rescue. Report framing: fixed-recipe grid primary; frozen anchor
  = the low-n reference line; d256-d768 recipe-robust.
- IPD floor 0.5708 AUROC (idx 18; report/5mc_ipd_floor). ssl-d128@1k joint
  FT mean sits at the floor's level; m6A floor = center T, 0.8643 AUPR.

Figures (5mc_ prefix, outputs untracked): auroc_scaling, model_size_scaling
(HEADLINE, bars rendered: mean + min-max whiskers + per-rep points),
grid_gap (paired lifts, bars rendered), ipd_floor, confidence_histogram,
lown_frozen_probe, lown_trajectories, finetune_feature_drift,
lown_recipe_trajectories.

## m6A benchmark - grid COMPLETE at 40 combos, replicated at low n

Data: fiber-split conversions, audits 0 mismatches; refscores t95 =
0.6274; ~21% suspect positives. Exact val3 anchors: floor 0.8643 AUPR /
0.9843 AUROC; reference CNN 0.9654 / 0.9946. Pre-registration: AUPR at
natural prevalence on FULL val3; one table = one row set and one prevalence.

Grid (landed 2026-09-01, log row filled): val3 AUPR gaps at n=1k d128
+0.074, d256 +0.053, d512 +0.059, d768 +0.057 - all four random cells
BELOW the 0.8643 floor, all four ssl cells above; levels capacity-ordered,
the gap is not. Decay: 5k +0.014..+0.029; 10k others +0.006..+0.008 with
d128 -0.0065 the only negative cell - ADJUDICATED by the replicates as
draw noise (rep 0's draw negative, reps 1/2 positive). 100k <= +0.003; 8M
+0.000..+0.004, every cell above the reference CNN. NO CpG-style d128
negative transfer: the recipe pathology is task-dependent. Replicate
spread on the balanced metric: 52/52 paired gaps positive. Bracket
robustness committed (log 2026-08-28).

Figures: m6a_pilot_vs_floor (4-arch panels), m6a_pilot_gap (d768-only by
design), m6a_grid_gap (per-arch AUPR gap, single-run rep-0 preds),
m6a_model_size_scaling (all five sizes), m6a_ipd_floor,
m6a_confirmed_bracket, m6a_reference_trainsets, m6a_reference_line,
m6a_label_noise, m6a_reference_scores_dist, m6a_center_class_density.
Phrasing: "shipped-label benchmark", never m6A ground truth.

## To do (next session)

1. Commit the replicate landing: docs (status, experiment_log,
   negative_results), re-rendered figure stats, the one-line dtype fix in
   report/5mc_model_size_scaling/plot.py.
2. Report writing - the error-bar narrative is ready: sign consistency of
   paired per-rep lifts (39/39 5mC non-d128, 52/52 m6A balanced), d128 "4
   of 5 draws", the m6A d128@10k adjudication, worst-rep lifts as the
   conservative headline (d768@1k worst rep +0.098). All numbers in
   ft_metrics.parquet + the two figure stats sets.
3. Optional extras still open: fp32/no-autocast arm (--seed knob exists);
   cross-cell m6A eval; 100k replicates are one config line if a reviewer
   asks for bars there.
4. Relaunch the gdk SSL long run when ready (raise walltime in its config
   first; resumes from checkpoints/latest). Target currently `failed`.
5. Cleanup: data/tmp fibertools tar/npz + Revio_train_npy duplicate (~45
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
| CpG: SSL lift capacity-ordered at n=1k, REPLICATED (d256 +0.062..d768 +0.112 mean, 39/39 non-d128 pairs positive; d128 negative in 4/5 draws); ~+0.003 at 8M | finetune_example 120-row replicate grid | val3 fteval, paired disjoint chunks (methodology 2026-09-01) |
| CpG low n: frozen readout matches-or-beats joint FT at n=1k for 3 of 4 archs; d128 deficit = recipe-induced feature destruction | finetune_lown_frozen (4 archs) + finetune_lown_sane_lr | frozen @1k 0.625/0.645/0.711/0.701 (d512 best, non-monotone; d256 = marginal exception, early auto_best ckpt); uniform 3e-4 does NOT rescue d128 (negative_results 2026-08-31); single-run |
| m6A: SSL lift at n=1k +0.053..+0.074 AUPR at ALL 4 capacities (every random cell below floor, every ssl cell above); no d128 negative transfer; decays to ~0 by 100k | m6a_grid_2_2 full grid | natural prevalence, full val3; replicate stability 52/52 positive paired gaps (balanced metric); d128@10k negative cell = draw noise; robust to label cleaning (d768 bracket) |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | ssl@8M exceeds their CNN on both brackets |
| m6A label noise: ~21% suspect positives at t95; both inits FIT them | report/m6a_label_noise + bracket | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: 2026-08-27; AUPR
conditionality: 2026-08-28; frozen-anchor attribution: 2026-08-31;
endpoint discipline: 2026-08-31; replicate design: 2026-09-01.
