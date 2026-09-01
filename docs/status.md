# Research Status

*Last updated: 2026-09-01 (session end; m6A grid expansion SUBMITTED and running, results land async)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce on
BOTH benchmarks; the lift decays as labels grow. Shared five-size ladder
{1k, 5k, 10k, 100k, 8M}; m6A grid expansion in flight. Report writing.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`), L40S (`gpu-short` = gn-1001, 2h
cap, schedules immediately; `gpu-l40s` deep-queued). faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.

## Workflow: gwf DAG (217 targets post-expansion), data/ssl/finetune/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`).
- Submit BY NAME, terminal targets only (gwf chains the closure): 13 stale
  Gefion-era data targets are shouldrun and group sweeps pull them.
- m6a_pilot_2_2 RENAMED m6a_grid_2_2 2026-09-01 (dir basename drives names
  and paths; mv preserved mtimes - VERIFIED: all 20 pilot targets completed
  under new names, nothing rerun). fteval balanced metrics stay barred;
  10-row CSV backed up at scratch/inter_ssl_eval_m6a_pilot_10row_backup.csv.

## CpG (5mC) benchmark - grid COMPLETE at 40 combos

2 inits x 4 archs x 5 sizes. Held-out val3 (fteval, 40 rows; the 24
pre-extension rows reproduce the backup exactly):
- n=1k lifts are capacity-ORDERED: d128 -0.023, d256 +0.076, d512 +0.098,
  d768 +0.098. n=5k: d128 -0.022, d256/d512 +0.061/+0.063, d768 +0.073.
  Random-init AUROC is arch-invariant at 1k (0.577-0.592).
- d768@1k is the largest SSL lift on either benchmark; 10k/100k/8M rows
  unchanged (+0.079..+0.102 / +0.022..+0.046 / +0.002..+0.004).
- d128_L4 NEGATIVE transfer at 1k/5k: recipe-induced feature destruction,
  NOT feature quality - CLOSED 2026-08-31, negative_results written.
  Evidence: frozen-feature probe (5mc_lown_frozen_probe), scramble
  diagnostics (5mc_finetune_feature_drift: d128 probe 0.619->0.566 at
  0.5% weight drift), dynamics (5mc_lown_trajectories: n=1k runs die at
  step 13-16, patience ~8 STEPS under dense geomspace evals).
- Recipe arms, both landed 2026-08-31 (fteval val3):
  FROZEN (finetune_lown_frozen): d128 0.6245 (1k) / 0.6810 (5k), d768
  0.7013 / 0.7348. At n=1k freezing BEATS joint FT for both archs; joint
  FT overtakes at 5k for d768 only. Frozen restores d128's positive lift
  (+0.042 over random-ft at 1k). Pipeline anchors supersede probe
  numbers (MLP head > logistic).
  UNIFORM 3e-4 (finetune_lown_sane_lr): NEGATIVE - d128@1k lift -0.051
  (still oscillates on GPU, dies step 14; the CPU diagnostic's smooth
  0.623 did not transfer - device-bound RNG, bf16 vs fp32), non-d128
  lifts within +-0.016 (recipe-robust). Accuracy-selection costs 1-3pp
  AUROC at n=1k. Report framing: fixed-recipe grid primary; frozen
  anchor = the low-n reference line; d256-d768 recipe-robust.

IPD floors 2026-09-01 (report/5mc_ipd_floor + m6a_ipd_floor: the same
per-position scan on both benchmarks, full val3, exact histogram
metrics; methodology entry same date): FLOOR = best single position.
CpG 0.5708 AUROC at idx 18, +3 from the C (the C, index 15 NOT 16,
gives 0.5449; rev rows carry the signal). m6A best = the center T,
0.8643 AUPR / 0.9843 AUROC = the pre-registered floor. Dashed rules in
the cross-sections; ssl-d128@1k joint FT (0.5595) sits BELOW the floor.

Figures renamed 2026-08-31 with explicit 5mc_ prefix (m6a_ symmetry):
report/5mc_auroc_scaling (40 val2 curves + 40 val3 diamonds),
report/5mc_model_size_scaling (HEADLINE; fteval val3 endpoints only +
frozen-anchor series, methodology 2026-08-31; 2026-09-01: all five sizes
by default + IPD floor rule; size-suffixed outputs + stats_n*.json),
report/5mc_ipd_floor (per-position IPD scan + best-position floor),
report/5mc_grid_gap (SSL lift per arch vs n, m6a_pilot_gap counterpart,
fteval val3 endpoints, no glob),
report/5mc_confidence_histogram (logits_n* incl. 1k/5k),
report/5mc_lown_frozen_probe (frozen-anchor dumbbells),
report/5mc_lown_trajectories (low-n dynamics, text-free),
report/5mc_finetune_feature_drift (pre/post probe + weight drift),
report/5mc_lown_recipe_trajectories (3 recipes overlaid, text-free).
Outputs untracked; naming convention in docs/adding_experiments.md.

## m6A benchmark - COMPLETE

Data: fiber-split conversions, full-scan audits 0 mismatches; refscores
sidecars; t95 = 0.6274; ~21% suspect positives, ~0.5% suspect negatives.
Exact val3 anchors: floor 0.8643 AUPR / 0.9843 AUROC; reference CNN 0.9654
/ 0.9946. Pre-registration (methodology.md 2026-08-27/28): AUPR at natural
prevalence on FULL val3; one table = one row set and one prevalence.

m6a_grid_2_2 (renamed from m6a_pilot_2_2 2026-09-01; pilot = d768_L8 only,
expanded config-only to 4 archs; 30 ft + 30 pred + fteval SUBMITTED, log
row [pending], 8M tier running at session end). Pilot val3 AUPR random ->
ssl: 1k 0.8486 -> 0.9059 (+0.0573; random BELOW floor), 5k +0.0146, 10k
+0.0069, 100k +0.0015, 8M 0.9735 -> 0.9780. At 8M random MATCHES the
fibertools CNN on both label brackets; ssl EXCEEDS it. Robustness committed
(log 2026-08-28): confirmed-subset bracket holds sign/ordering at every n;
disputed labels common-mode; the 1k draw was slightly HARD for the
reference CNN. Correction 2026-08-31: n=1000 had 24 eval points (not
"single eval point"); checkpoint selection operates at every size.

Figures: report/m6a_pilot_vs_floor, m6a_pilot_gap, m6a_confirmed_bracket,
m6a_reference_trainsets, m6a_reference_line, m6a_label_noise,
m6a_reference_scores_dist, m6a_center_class_density,
m6a_model_size_scaling (2026-09-01: per-size AUPR cross-section from
preds_val3 dumps NOT fteval, floor + reference rules; discovery-driven,
fills when the grid lands), m6a_ipd_floor (per-position IPD scan, 5mc
twin; best = center T). Phrasing: "shipped-label benchmark", never m6A
ground truth.

## To do (next session)

1. m6A grid landing (submitted 2026-09-01, 8M tier <= 12h): check
   `gwf status | grep m6a_grid_2_2` all completed, fill the [pending]
   log row, re-render the discovery-driven m6A figures, build the
   per-arch m6a_grid_gap (5mc_grid_gap twin).
2. Low-n recipe investigation FULLY CLOSED 2026-08-31 (all arms landed;
   frozen matches-or-beats joint FT at n=1k for 3 of 4 capacities, d256
   the marginal exception; d512 frozen 0.7111 = best n=1k number).
3. Report writing. Ready to cite: both five-size scaling stories (CpG log
   rows 2026-08-25/31, m6A 2026-08-27/28), floor/reference framing, bracket
   robustness, AUPR metric defense, frozen-anchor methodology, figures above.
4. Optional extras: seed repeats at n=1k + fp32/no-autocast arm (both
   need a --seed flag in finetune.py - hardcoded 42, RNG device-bound);
   cross-cell m6A eval.
5. Relaunch the gdk SSL long run when ready (raise walltime in its config
   first; resumes from checkpoints/latest).
6. Cleanup: data/tmp fibertools tar/npz + Revio_train_npy duplicate (~45
   GB, re-derivable); retire or build the 13 stale data targets; one full
   `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. 79 tests across 5 modules
(zarr_to_methyl_memmap_v2, cpg_pipeline_fidelity, ssl_shared_train,
npy_to_m6a_memmap, predict_eval). Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift capacity-ordered at n=1k (+0.076..+0.098, d128 NEGATIVE); +0.05-0.10 at 10k; ~+0.003 at 8M | finetune_example 40-combo grid | val3-confirmed (fteval) |
| CpG low n: frozen readout matches-or-beats joint FT at n=1k for 3 of 4 archs; d128 deficit = recipe-induced feature destruction | finetune_lown_frozen (4 archs) + finetune_lown_sane_lr | frozen @1k 0.625/0.645/0.711/0.701 (d512 best, non-monotone; d256 = marginal exception, early auto_best ckpt); uniform 3e-4 does NOT rescue d128 (negative_results 2026-08-31) |
| m6A: SSL lift +0.057 AUPR at n=1k (random below floor), decaying; robust to label cleaning | m6a_grid_2_2 pilot tier (d768) | natural prevalence, full val3 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | ssl@8M exceeds their CNN on both brackets |
| m6A label noise: ~21% suspect positives at t95; both inits FIT them | report/m6a_label_noise + bracket | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: 2026-08-27; AUPR
conditionality: 2026-08-28; frozen-anchor attribution: 2026-08-31.
