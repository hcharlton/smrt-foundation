# Research Status

*Last updated: 2026-09-04 (full-budget frozen arms on both benchmarks SUBMITTED, in flight; m6A replicate preds retrofit and the 1600-run joint-recipe grid at n=5k wired, verified, CPU-smoked, not yet submitted; the full-budget joint arms were dropped)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce on
BOTH benchmarks; the lift decays as labels grow. Shared ladder {1k, 5k,
10k, 100k, 8M}, replicated 5/5/3 at low n (39/39 5mC non-d128 and 52/52
m6A paired lifts positive). The landed joint recipe is an early-stopping
lottery AND oscillates: frozen readout at full budget now, joint from a grid.

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (gn-1001, 2h cap,
immediate), `gpu-l40s` deep-queued. faststorage compresses transparently:
verify outputs by content, never by jobinfo write counters.

## Workflow: gwf DAG (2501 targets), data/ssl/finetune/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`);
  17 (pre) / 19 (post) bracket this batch: 2082 added, 0 removed, the 419
  pre-existing byte-identical except ft_collect (18 = superseded; diff in python).
- `bash status.sh [group]` = short view (gwf has no default-format setting);
  the grid sits in its own group `recipe_grid`. Submit BY NAME, terminal
  targets only (13 stale data targets are shouldrun). `gwf run --dry-run`.
- `analysis:` knobs: `natural_val3`, `replicate_preds`, `preds: false`,
  `fteval: false`, `collect: true`. `recipe_axes:` (NEW) = recipe grids via the
  torch-free `scripts/utils/recipe_grid.py` (targets `ft_<exp>_<recipe>_...`,
  runs at `<exp>/<recipe>/<init>/<arch>/n<size>`, axis values in the spec
  as `--override`); `train_top_blocks: k` = partial fine-tune knob.
- `ft_collect` -> `data/02_analysis/ft_metrics.parquet` (264 rows; +240 in flight).

## Diagnosis behind the batch (log 2026-09-01 + 2026-09-04)

Patience 8 eval points ~= 18 steps at n=5k; survival-time r = +0.86 with
val3; every landed 5mC joint run below 8M was cut at 12-14% of its budget
with the LR at 87-99% of peak. AND the joint recipe zigzags (|dAUROC|
0.013-0.020 per eval, flips 40-54%, single drops to 0.13) while the frozen
readout is mostly monotone (flips 0.14-0.20). Patience 0 alone would
measure the same zigzag more cleanly, so the joint arms were dropped.

## Weekend batch - WIRED 2026-09-04, NOT SUBMITTED

| dir | what | targets |
|---|---|---|
| finetune_frozen_full | frozen readout, both inits, full ladder, reps 5/5/3/1, patience 0 | 120 ft + 40 pred + fteval |
| m6a_frozen_full | same on m6A, replicate_preds | 120 ft + 120 pred + fteval |
| m6a_grid_2_2 (retrofit) | replicate_preds only | 80 pred (rep 1-4) |
| finetune_recipe_grid | joint recipe grid at n=5k | 1600 ft + collect (no pred, no fteval) |

Frozen arms: ONE change vs finetune_lown_frozen, patience 0; reps pair
rep-for-rep with the landed grids. 8M = 16 x gpu-h200 12h; rest gpu-short.

Recipe grid (5mC, n=5k rep-0 chunk, single run, 60 epochs = 600 steps,
patience 0, val_limit 200k): head LR {3e-3, 1e-3, 3e-4, 1e-4, 3e-5} x
encoder LR {same} x pct_start {0.1, 0.3} x train_top_blocks {all, 1, 2, 3}
x 2 inits x 4 archs; names `h3em4_e3em5_w0.3_top2`; frozen-full 5k cells =
the frozen anchor. PRE-REGISTERED selection on val2 only (flip fraction and
max drop at or below the frozen-full 5k cells, then highest mean paired
val2 lift); NEVER on val3. Winner -> joint arm, both benchmarks, next
batch. ~5 min per run on L40S (d768 ~8), ~130 L40S-hours; flip the
config's partition to gpu-h200 if gpu-short backs up.

Verified: gate 17 -> 19; spec spot checks (frozen rep-1 `--rep`, 8M on
h200 12h, grid `--recipe` + four `--override`s, rep-0 m6A preds
byte-identical); dry runs (`ft_collect` = 240 ft + 2 fteval + itself);
CPU smokes (val_limit 20000 copies): frozen d128 random rep 1 n=1k 31/31
evals to step 100; grid cell d128 random top2 h3em4/e3em5 w0.3 40/40 evals
to step 600, top 2 of 4 blocks + head trainable, provenance in CSV + ckpt.

Submission (user):
```bash
conda activate smrt-foundation
gwf run ft_collect                                   # DONE 2026-09-04: 240 frozen ft + 2 fteval + parquet
gwf status | awk '$2 ~ /^pred_(finetune_frozen_full|m6a_frozen_full|m6a_grid_2_2)_/ && $3 == "shouldrun" {print $2}' | xargs gwf run
gwf run collect_finetune_recipe_grid                 # 1600 grid runs + runs/curves parquets
```

Post-landing: frozen sanity (120 fteval rows per arm; last_step == planned
everywhere; frozen-full vs truncated at 1k/5k); grid: the collect target
writes data/02_analysis/finetune_recipe_grid_{runs,curves}.parquet, a
report/ folder picks by the rule above, then wire the joint arm; 5mc figures
gain the frozen arm; fill pending rows; negative_results if no cell is
smooth AND competitive.
WARNING: the five m6A preds-globbing scripts parse `int(leaf[1:])` and
CRASH on `n<size>_r<rep>` dirs; make them rep-aware before the m6A preds land.

## CpG (5mC) benchmark - grid COMPLETE, replicated at low n (landed recipe)

- n=1k lift capacity-ordered in the mean: d128 -0.018 +- 0.031 (neg in 4/5
  draws), d256 +0.062 +- 0.027, d512 +0.106 +- 0.025, d768 +0.112 +- 0.014
  (worst rep +0.098); 39/39 non-d128 pairs positive; 10k d128 mixed.
  100k/8M single-run +0.022..+0.046 / +0.002..+0.004.
- d128_L4 negative transfer = recipe-induced feature destruction (CLOSED
  2026-08-31); uniform 3e-4 no rescue; FROZEN anchor (truncated, ssl only)
  matches-or-beats joint at 1k for 3 of 4 archs (d512 0.7111 best n=1k).
- IPD floor 0.5708 AUROC; val3 tracks best val2 r +0.96; aurocsel +0.009/+0.003.

Figures (report/5mc_*): model_size_scaling (HEADLINE, bars), grid_gap
(bars), val2_val3_tracking (the lottery figure), plus 7 supporting folders.

## m6A benchmark - grid COMPLETE at 40 combos, replicated at low n

Anchors (full val3, natural prevalence): floor 0.8643 AUPR / 0.9843 AUROC;
reference CNN 0.9654 / 0.9946; ~21% suspect positives at t95.
- n=1k AUPR gaps d128 +0.074, d256 +0.053, d512 +0.059, d768 +0.057: all
  random cells BELOW the floor, all ssl cells above; gap capacity-flat.
  5k +0.014..+0.029; 10k +0.006..+0.008 (d128 -0.0065 = draw noise, reps
  flip); 100k <= +0.003; 8M +0.000..+0.004, all above the reference CNN.
- Balanced replicates 52/52 positive; endpoint bars pending (retrofit). NO
  d128 negative transfer; trajectories barely oscillate (grid is 5mC only).

Figures (report/m6a_*): model_size_scaling, grid_gap, pilot_vs_floor,
pilot_gap (d768-only), plus 7 supporting. Phrasing: "shipped-label benchmark".

## To do (next session)

1. Commit (wiring, recipe_grid module, finetune.py knobs, 3 configs, the
   retrofit, tests, docs; `rm -r` the two dropped joint dirs); submit the
   block above; watch with `gwf status -f grouped` / squeue.
2. On landing: the post-landing list (m6A figure scripts rep-aware FIRST);
   then the joint arm (winning recipe, both benchmarks, full ladder + reps);
   writing from ~09-10 on the frozen arm.
3. Still open: fwdrev data builds (pending log row 2026-09-01); gdk SSL
   long run relaunch; data/tmp cleanup (~45 GB); 13 stale data targets.

## Tests

.venv is the single test environment. New tests/test_recipe_grid.py (axes,
overrides, partial freeze, provenance, grid_collect); CSV header 23 columns. Full suite 2026-09-04: 326 passed, 12 skipped, 0 failed.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift capacity-ordered at n=1k, REPLICATED (39/39 non-d128 pairs positive; d128 negative in 4/5 draws); ~+0.003 at 8M | finetune_example 120-row grid | val3 fteval, paired disjoint chunks; early-stopped, oscillating recipe |
| CpG within-cell spread = early-stopping lottery (survival r +0.86); joint recipe zigzags (flips 40-54%) | 5mc_val2_val3_tracking + log 2026-09-04 | motivates frozen-full + the recipe grid |
| CpG low n: frozen readout matches-or-beats joint FT at 1k for 3 of 4 archs | finetune_lown_frozen (truncated) | full-budget rerun pending |
| m6A: SSL lift +0.053..+0.074 AUPR at n=1k at ALL capacities; no d128 negative transfer; ~0 by 100k | m6a_grid_2_2 | 52/52 positive paired gaps (balanced); d128@10k = draw noise |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | report/m6a_reference_line | ssl@8M exceeds their CNN |
| m6A label noise: ~21% suspect positives; both inits FIT them | report/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: partitions 08-24/25; m6A contract 08-27; AUPR 08-28;
frozen attribution + endpoints 08-31; replicates 09-01; frozen + grid 09-04.
