# Research Status

*Last updated: 2026-08-31 (session end; freeze-anchor jobs awaiting submission)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce, on
BOTH downstream benchmarks; the lift decays as labels grow. Both benchmarks
now share the five-size ladder {1k, 5k, 10k, 100k, 8M}. One open thread: the
d128 negative transfer at low n (mechanism identified, in-pipeline
confirmation pending). Otherwise report writing.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`), L40S (`gpu-short` = gn-1001, 2h
cap, schedules immediately; `gpu-l40s` deep-queued). faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.

## Workflow: 157-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`11_post_frozen_anchor.tsv` = baseline;
  `gwf status | awk '{print $2"\t"$3}' | sort`).
- Submit BY NAME, terminal targets only (gwf chains the closure): 13 stale
  Gefion-era data targets are shouldrun and group sweeps pull them.
- fteval_m6a_pilot_2_2 ran 2026-08-28 (contra the previous status note);
  its balanced metrics stay barred from m6A tables per pre-registration.

## CpG (5mC) benchmark - grid COMPLETE at 40 combos

2 inits x 4 archs x {1k, 5k, 10k, 100k, 8M}. Low-n extension 2026-08-31
(config-only, mirrors the m6A one). Held-out val3 (fteval, 40 rows; the 24
pre-extension rows reproduce the backup exactly):
- n=1k lifts are capacity-ORDERED: d128 -0.023, d256 +0.076, d512 +0.098,
  d768 +0.098. n=5k: d128 -0.022, d256/d512 +0.061/+0.063, d768 +0.073.
  Random-init AUROC is arch-invariant at 1k (0.577-0.592).
- d768@1k is the largest SSL lift on either benchmark; 10k/100k/8M rows
  unchanged (+0.079..+0.102 / +0.022..+0.046 / +0.002..+0.004).
- d128_L4 NEGATIVE transfer at 1k/5k: NOT feature quality. Frozen-feature
  probe on identical subsets (report/5mc_lown_frozen_probe): frozen-ssl
  0.614/0.682 beats random-features 0.578/0.636 AND unfrozen-ssl
  0.560/0.643. Mechanism nailed by scramble diagnostics
  (report/5mc_finetune_feature_drift): pre->post probe at n=1k is
  capacity-ordered, d128 0.619->0.566 (DAMAGED at 0.5% weight drift),
  d256/d512 flat, d768 +0.021; at 10k all archs improve. Functional
  feature distortion from random-head gradients at peak LR (LP-FT
  phenomenon), plus an undertrained head (classifier < own-features
  probe). Dynamics view: report/5mc_lown_trajectories - every n=1k run
  dies at step 13-16 of 100 (dense geomspace evals make patience ~8
  STEPS; cosine phase never runs). Methodology entry 2026-08-31.
  negative_results.md entry DEFERRED until finetune_lown_frozen confirms
  in-pipeline. Single seed (finetune.py pins 42) - signs over magnitudes.
  Recipe fixes (patience in steps, LP-FT arm) would be NEW arms; the grid
  stays the fixed-recipe comparison. Expected recipe headroom: large at
  low n for small archs, ~1-2pp for d768 at 1k-5k, none at 8M.
- LR diagnosis (CPU scratch runs, log row 2026-08-31): head_lr is the
  destabilizer - 3e-3 and 1e-3 both thrash d128-ssl@1k; UNIFORM 3e-4 is
  stable and recovers the frozen-feature level (0.623 vs baseline 0.591).
  Provenance: the decoupled head-3e-3 default was never ablated (the
  supervised_54 "decoupled" arms were uniform-LR via the compile bug; the
  validated result was uniform 3e-4 > 3e-3). Candidate arm: uniform-3e-4
  low-n experiment, config-only.

Figures renamed 2026-08-31 with explicit 5mc_ prefix (m6a_ symmetry):
report/5mc_auroc_scaling (40 val2 curves + 40 val3 diamonds),
report/5mc_model_size_scaling (size-suffixed cross-sections, n10000 +
n1000), report/5mc_confidence_histogram (logits_n* incl. 1k/5k),
report/5mc_lown_frozen_probe (frozen-anchor dumbbells),
report/5mc_lown_trajectories (low-n dynamics, text-free),
report/5mc_finetune_feature_drift (pre/post probe + weight drift).
Outputs untracked; naming convention in docs/adding_experiments.md.

## m6A benchmark - COMPLETE

Data: fiber-split conversions, full-scan audits 0 mismatches; refscores
sidecars; t95 = 0.6274; ~21% suspect positives, ~0.5% suspect negatives.
Exact val3 anchors: floor 0.8643 AUPR / 0.9843 AUROC; reference CNN 0.9654
/ 0.9946. Pre-registration (methodology.md 2026-08-27/28): AUPR at natural
prevalence on FULL val3; one table = one row set and one prevalence.

Pilot m6a_pilot_2_2 (d768_L8, both inits, five sizes). Val3 AUPR random ->
ssl: 1k 0.8486 -> 0.9059 (+0.0573; random BELOW floor), 5k +0.0146, 10k
+0.0069, 100k +0.0015, 8M 0.9735 -> 0.9780. At 8M random MATCHES the
fibertools CNN on both label brackets; ssl EXCEEDS it. Robustness all
committed (log rows 2026-08-28): confirmed-subset bracket holds sign and
ordering at every n; disputed labels are common-mode in the gap; the 1k
draw was slightly HARD for the reference CNN (not a fluky easy subset).
Correction 2026-08-31: the m6A n=1000 run had 24 eval points, not the
"single eval point" previously claimed (config comments fixed); checkpoint
selection operates at every size on both benchmarks.

Figures: report/m6a_pilot_vs_floor, m6a_pilot_gap, m6a_confirmed_bracket,
m6a_reference_trainsets, m6a_reference_line, m6a_label_noise,
m6a_reference_scores_dist, m6a_center_class_density. Phrasing rule:
"shipped-label benchmark", never m6A ground truth.

## To do (next session)

1. Freeze anchor SUBMITTED (fteval_finetune_lown_frozen in flight). On
   results: fill the pending log row; if frozen-d128@1k lands ~0.61 >
   0.583, write the negative_results.md entry (recipe failure at small
   capacity) and add the anchor line to figures where useful.
2. SUBMIT the uniform-3e-4 arm (one block, terminal targets):
   `gwf run pred_finetune_lown_sane_lr_{random,ssl_58_best}_{d128_L4,d256_L8,d512_L8,d768_L8}_n{1000,5000} fteval_finetune_lown_sane_lr`
   (33 jobs incl. pulled ft closure, all gpu-short). On results: fill the
   pending row; decision rule - if d128 lift turns positive and the other
   archs hold, the report gets a "recipe sensitivity at low n" subsection
   with the fixed-recipe grid as primary and this arm as the fix.
3. Report writing. Ready to cite: both five-size scaling stories (CpG log
   rows 2026-08-25/31, m6A 2026-08-27/28), floor/reference framing, bracket
   robustness, AUPR metric defense, frozen-anchor methodology, figures above.
4. Optional extras: seed repeats at n=1k (needs a --seed flag in
   finetune.py - hardcoded 42 today); cross-cell m6A eval; multi-arch m6A
   grid (config-only).
5. Relaunch the gdk SSL long run when ready (raise walltime in its config
   first; resumes from checkpoints/latest).
6. Cleanup: data/tmp fibertools tar/npz + Revio_train_npy duplicate (~45
   GB, re-derivable); retire or build the 13 stale data targets; one full
   `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. test_zarr_to_methyl_memmap_v2 17,
test_cpg_pipeline_fidelity 18, test_ssl_shared_train 3,
test_npy_to_m6a_memmap 32, test_predict_eval 9. Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift capacity-ordered at n=1k (+0.076..+0.098, d128 NEGATIVE); +0.05-0.10 at 10k; ~+0.003 at 8M | finetune_example 40-combo grid | val3-confirmed (fteval) |
| CpG d128 low-n deficit = recipe failure, not features | report/5mc_lown_frozen_probe | frozen-ssl 0.614 > random-ft 0.583 @1k; in-pipeline confirmation pending |
| m6A: SSL lift +0.057 AUPR at n=1k (random below floor), decaying; robust to label cleaning | m6a_pilot_2_2 | natural prevalence, full val3 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | ssl@8M exceeds their CNN on both brackets |
| m6A label noise: ~21% suspect positives at t95; both inits FIT them | report/m6a_label_noise + bracket | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: 2026-08-27; AUPR
conditionality: 2026-08-28; frozen-anchor attribution: 2026-08-31.
