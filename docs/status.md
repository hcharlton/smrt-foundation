# Research Status

*Last updated: 2026-09-07 (frozen arms LANDED and analysed: 5mC figures re-rendered, single-recipe hypothesis rejected above 10k; m6A endpoint + 164 pred dumps and the recipe grid still in flight)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce on
BOTH benchmarks; the lift decays as labels grow. Shared ladder {1k, 5k,
10k, 100k, 8M}, replicated 5/5/3 at low n (39/39 5mC non-d128 and 52/52
m6A paired lifts positive). The joint recipe is an early-stopping lottery
AND oscillates; the frozen readout (landed 09-04) is the clean low-n anchor
but loses above 10k, so the ladder-wide recipe comes from the recipe grid.

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (gn-1001, 2h cap,
immediate), `gpu-l40s` deep-queued. faststorage compresses transparently:
verify outputs by content, never by jobinfo write counters.

## Workflow: gwf DAG (2501 targets), data/ssl/finetune/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`);
  17 -> 22 bracket the 09-04 batch (2082 added, 0 removed, 419 pre-existing
  byte-identical except ft_collect; diff in python, not comm).
- `bash status.sh [group]` = short view (gwf has no default-format setting);
  the grid sits in its own group `recipe_grid`. Submit BY NAME, terminal
  targets only (13 stale data targets are shouldrun). `gwf run --dry-run`.
  Slurm cap: no job may declare > 1000 dependencies (MAX_SLURM_DEPS), so
  big grids get per-arch collect shards + a merge target.
- `analysis:` knobs: `natural_val3`, `replicate_preds`, `preds: false`,
  `fteval: false`, `collect: true`. `recipe_axes:` (NEW) = recipe grids via the
  torch-free `scripts/utils/recipe_grid.py` (targets `ft_<exp>_<recipe>_...`,
  runs at `<exp>/<recipe>/<init>/<arch>/n<size>`, axis values in the spec
  as `--override`); `train_top_blocks: k` = partial fine-tune knob.
- Collections under data/02_analysis (figures read these, never run-dir
  globs): `ft_collect` -> ft_metrics.parquet (504 rows), `pred_collect` (NEW
  09-07, 344 dump inputs) -> pred_metrics.parquet (AUPR / AUROC per dump,
  `natural` flag, rep column), `collect_finetune_recipe_grid` -> the grid's
  runs / curves parquets.

## Diagnosis behind the batch (log 2026-09-01 + 2026-09-04)

Patience 8 eval points ~= 18 steps at n=5k (survival-time r = +0.86 with
val3; joint runs below 8M cut at 12-14% of budget, LR at 87-99% of peak),
AND the joint recipe zigzags (|dAUROC| 0.013-0.020 per eval, flips 40-54%,
single drops to 0.13) while the frozen readout is near-monotone. Patience 0
alone would measure the same zigzag, so the joint arms were dropped.

## Weekend batch (submitted 2026-09-04)

| dir | what | targets |
|---|---|---|
| finetune_frozen_full | frozen readout, both inits, full ladder, reps 5/5/3/1, patience 0 | 120 ft + 40 pred + fteval |
| m6a_frozen_full | same on m6A, replicate_preds | 120 ft + 120 pred + fteval |
| m6a_grid_2_2 (retrofit) | replicate_preds only | 80 pred (rep 1-4) |
| finetune_recipe_grid | joint recipe grid at n=5k | 1600 ft + collect (no pred, no fteval) |

Frozen arms LANDED 09-04 (240/240 to full budget, 120 fteval rows each,
parquet 504 rows). 5mC (log row filled, negative_results 09-07): early
stop had cost the frozen readout <= 0.016; within-cell sd halves; d128
negative transfer VANISHES (paired lift +0.036 / +0.056 at 1k / 5k), 59/60
lifts positive, persisting at 8M (+0.035..+0.061 = feature quality, not
label efficiency); frozen beats joint only at <= 5k (d128 +0.04, d768
+0.005), trails by 0.03-0.12 at 100k / 8M. m6A balanced (interim): frozen
below joint 120/120, paired lift 60/60 positive; AUPR endpoint awaits dumps.

Recipe grid (5mC, n=5k rep-0 chunk, single run, 60 epochs = 600 steps,
patience 0, val_limit 200k): head LR {3e-3, 1e-3, 3e-4, 1e-4, 3e-5} x
encoder LR {same} x pct_start {0.1, 0.3} x train_top_blocks {all, 1, 2, 3}
x 2 inits x 4 archs; names `h3em4_e3em5_w0.3_top2`; frozen-full 5k cells =
the frozen anchor. PRE-REGISTERED selection on val2 only (flip fraction and
max drop at or below the frozen-full 5k cells, then highest mean paired
val2 lift); NEVER on val3. Winner -> joint arm, both benchmarks, next batch.

In flight 09-07: recipe grid 598/1600 done (collect shards submitted),
preds 116/280 (m6A frozen 0/120, m6a_grid_2_2 reps 72/80, 5mC frozen 4/40).
`bash status.sh recipe_grid` / `bash status.sh analysis`.

Still to do on landing: grid parquets -> report/ folder picks the recipe
by the rule above -> wire the joint arm; `gwf run pred_collect` once the
164 queued dumps land, then re-render the m6A endpoint figures (already
rewired to pred_metrics.parquet, rep-aware, frozen series) and fill the
m6A frozen endpoint; negative_results if no grid cell is smooth AND
competitive.

## CpG (5mC) benchmark - grid COMPLETE, replicated at low n (landed recipe)

- n=1k lift capacity-ordered in the mean: d128 -0.018 +- 0.031 (neg in 4/5
  draws), d256 +0.062 +- 0.027, d512 +0.106 +- 0.025, d768 +0.112 +- 0.014
  (worst rep +0.098); 39/39 non-d128 pairs positive; 10k d128 mixed.
  100k/8M single-run +0.022..+0.046 / +0.002..+0.004.
- d128_L4 negative transfer = recipe-induced (CLOSED 08-31, CONFIRMED 09-07:
  under the frozen readout d128's paired lift is +0.036..+0.061 at every
  size); uniform 3e-4 no rescue; frozen-full ssl @1k 0.618 / 0.652 / 0.692
  / 0.707 (d128..d768), joint 0.575 / 0.655 / 0.690 / 0.701. IPD floor
  0.5708 AUROC; val3 tracks best val2 r +0.96; aurocsel +0.009 / +0.003.

Figures (report/5mc_*, re-rendered 09-07): model_size_scaling (HEADLINE:
joint + frozen-full series, both inits, bars), grid_gap (two panels: joint
| frozen readout), lown_recipe_trajectories (+ full-budget frozen curves),
val2_val3_tracking (the lottery figure), plus 6 supporting folders.

## m6A benchmark - grid COMPLETE at 40 combos, replicated at low n

Anchors (full val3, natural prevalence): floor 0.8643 AUPR / 0.9843 AUROC;
reference CNN 0.9654 / 0.9946; ~21% suspect positives at t95.
- n=1k AUPR gaps d128 +0.074, d256 +0.053, d512 +0.059, d768 +0.057: all
  random cells BELOW the floor, all ssl cells above; gap capacity-flat.
  5k +0.014..+0.029; 10k +0.006..+0.008 (d128 -0.0065 = draw noise, reps
  flip); 100k <= +0.003; 8M +0.000..+0.004, all above the reference CNN.
- Balanced replicates 52/52 positive; endpoint bars pending (retrofit). NO
  d128 negative transfer; trajectories barely oscillate (grid is 5mC only).

Figures (report/m6a_*): model_size_scaling, grid_gap, pilot_gap
(d768-only), pilot_vs_floor read pred_metrics.parquet (09-07: rep-aware,
frozen series when its dumps land); plus 7 supporting. "shipped-label benchmark".

## To do (next session)

1. Commit the three re-rendered 5mC figure scripts + docs (09-07).
2. m6A figure scripts rep-aware + frozen series (before the preds land);
   grid landing per the list above; then the joint arm (winning recipe,
   both benchmarks, full ladder + reps); writing from ~09-10 on the
   frozen anchor + the lottery/oscillation story.
3. Still open: fwdrev data builds (pending log row 2026-09-01); gdk SSL
   long run relaunch; data/tmp cleanup (~45 GB); 13 stale data targets.

## Tests

.venv is the single test environment; tests/test_recipe_grid.py covers axes,
overrides, partial freeze, provenance, grid_collect. 2026-09-04: 327 passed, 12 skipped, 0 failed.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift capacity-ordered at n=1k, REPLICATED (39/39 non-d128 pairs positive; d128 negative in 4/5 draws); ~+0.003 at 8M | finetune_example 120-row grid | val3 fteval, paired disjoint chunks; early-stopped, oscillating recipe |
| CpG within-cell spread = early-stopping lottery (survival r +0.86); joint recipe zigzags (flips 40-54%) | 5mc_val2_val3_tracking + log 2026-09-04 | motivates frozen-full + the recipe grid |
| CpG: frozen readout at full budget = low-n anchor, not the ladder recipe: d128 lift +0.04..+0.06 (no negative transfer), spread halved, beats joint only at <= 5k, trails 0.03-0.12 at 100k / 8M | finetune_frozen_full | 59/60 paired lifts positive; negative_results 09-07 |
| m6A: SSL lift +0.053..+0.074 AUPR at n=1k at ALL capacities; no d128 negative transfer; ~0 by 100k | m6a_grid_2_2 | 52/52 positive paired gaps (balanced); d128@10k = draw noise |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | report/m6a_reference_line | ssl@8M exceeds their CNN |
| m6A label noise: ~21% suspect positives; both inits FIT them | report/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: partitions 08-24/25; m6A contract 08-27; AUPR 08-28;
frozen attribution + endpoints 08-31; replicates 09-01; frozen + grid 09-04.
