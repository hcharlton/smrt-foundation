# Research Status
*Last updated: 2026-09-08 (m6A frozen endpoint + recipe grid analysed; stable end-to-end arm implemented, committed and SUBMITTED; Fig 4 decision waits for it)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) = a TARGETED MANUSCRIPT. Headline: a frozen kinetics foundation model
(ssl_58 autoencoder) plus a small readout matches or beats end-to-end
supervised training of the same architecture up to ~10^4 labelled windows,
with the lift growing with model width the fewer the labels (SimCLRv2's
principle, reproduced in a new modality), on two benchmarks. Plan file:
`~/.claude/plans/it-s-time-to-write-partitioned-wilkes.md` (claims ledger,
figure set, writing order, calendar; figure freeze Fri 09-26).

Decisions 09-07: no linear-head arm (frozen head = Linear(d, d/2) -> GELU ->
Linear(d/2, 1); say "shallow readout", never "one linear layer"); random-init
end-to-end = from-scratch baseline; ssl-init joint FT to the supplement (under
review, see the m6A decision); m6A in the main text.

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (2h cap). faststorage compresses: verify outputs by content.

## Directory split (09-07, committed e71617d / a600831; path fallout fixed)

`analysis/` = the former report/ (diagnostics); `report/` = manuscript
figures only, one bare `plot.py` per folder (constants at top, no argparse,
png 300 ppi + svg + stats.json beside it): 5mc_label_efficiency (Fig 2),
capacity_scaling (Fig 3), m6a_label_efficiency (Fig 4, twin of Fig 2),
readout_stability (Fig 5), endpoints (ST1), pretraining_runs (ST2),
datasets (ST3), evaluation_contract (ST4), recipes (ST5); every table value is
read from configs, schema files, BAM headers, stats files or the collected
parquets, never typed (09-09). Folder names stay descriptive; manuscript numbers live in the plan map.
BAM headers (ST3): pretraining = library 2025_63_sperm_pool2, Revio m84108,
one cell, aligned; 5mC = Sequel II m64168 cells, 101-series kits; species is
in no artifact. Palette (CVD-checked): frozen
SSL #eb6834, frozen random #8a8984, from scratch #4a3aa7, SSL fine-tuned
#2a78d6, archs = blue ramp.

## Workflow: gwf DAG (2909 targets), data/ssl/finetune/stable_joint/recipe_grid/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`).
- `bash status.sh [group]`; groups `recipe_grid`, `stable_joint`. Submit BY NAME,
  terminal targets only (`gwf run ft_collect pred_collect` chains a new arm). MAX_SLURM_DEPS = 1000.
- `analysis:` knobs `natural_val3`, `replicate_preds`, `preds`, `fteval`,
  `collect`; `recipe_axes:` grids via `scripts/utils/recipe_grid.py`;
  `train_top_blocks: k`.
- `ft_collect` -> `data/02_analysis/ft_metrics.parquet` (504 rows).
  `pred_collect` (`scripts/pred_collect.py`) -> `pred_metrics.parquet`,
  rebuilt by the target 09-07 18:16: 344 dumps, m6a_grid_2_2 + m6a_frozen_full
  120 natural each (reps 0-4), CpG dumps natural=false.
  `collect_finetune_recipe_grid` -> finetune_recipe_grid_{runs,curves}.parquet
  (1600 runs, 200 recipes, all to full budget; analysed 09-08, see below).

## Numbers the manuscript rests on (val3 endpoints, replicated)

5mC (report/*/stats.json; ledger in the plan): frozen SSL vs from scratch d768
0.707 / 0.590 (1k), 0.746 / 0.639 (5k), 0.754 / 0.675 (10k), overtaken at 100k;
label-efficiency 2.0x / 3.9x / 14.5x / 17.5x (d128..d768, stats only); frozen
lift 59/60 positive, +0.036..+0.111 at 1k, +0.035..+0.061 at 8M (feature
quality, never label efficiency). Probe AUROC 0.718 / 0.750 / 0.780 / 0.791 /
0.784. Floors 0.5708 AUROC (5mC), 0.8643 AUPR (m6A); reference CNN 0.9654.

Chunk order (09-08): rows are in ZMW (chip) order of one SMRT cell, not
shuffled; "first n" = lowest-numbered train ZMWs, replicates = adjacent
blocks (same on m6A). Molecules per class per replicate (5mC): 1k 2-4, 5k
12-17, 10k 26-31, 100k ~290; m6A 1k: 13 pos / 2 neg fibers. Block check:
floor AUROC 0.570 / 0.579 / 0.583 (start / middle / end); val3 random 10%.

Pretraining compute: ST2 (report/pretraining_runs). Each `_long` run = one
96 h job on a Gefion 8 x H100 node (05-07 15:50 to 05-11 15:48, time limit).
d768: 5.70M steps, ~21.5 it/s in the loop (16.6 with eval ticks), global
batch 512, cosine done at 16.8 h; auto_best 3.52M at 59.2 h = 474 GPU-h =
16.7 epochs. TB events: archive/training_logs/ssl/58_autoencoder_grid_*.

m6A endpoint LANDED (log rows filled 09-08): joint paired lift at 1k
+0.027 / +0.034 / +0.038 / +0.042 (d128..d768), 58/60 positive over the
ladder; rep 0 is the only draw below the floor (both inits, every arch).
FROZEN readout on m6A (m6a_frozen_full): below joint FT in 120/120 cells
(ssl -0.049 AUPR at 1k, -0.016 at 8M). Fig 4 series at 1k, frozen SSL vs
from scratch: d128 0.775 vs 0.883 (frozen BELOW the 0.864 floor, all 5
reps), d256 0.906 vs 0.891, d512 0.918 vs 0.895, d768 0.906 vs 0.891;
label-efficiency multiplier 1.8x / 2.5x / 1.7x (d256..d768), d128 censored.
Frozen paired lift +0.155 / +0.158 / +0.112 / +0.079 at 1k, 60/60 positive.
Frozen SSL vs from scratch on m6A: +0.015..+0.023 at 1k for d256-d768
(14/15), ties at 5-10k (within 0.006), trails 0.003-0.011 at 100k / 8M.
DECISION OPEN (plan section 1): (A) keep Fig 4 as the frozen twin with the
per-arch / 1k-only caveat; (B) add "SSL fine-tuned" as a fourth series to
Fig 2 and Fig 4 symmetrically (headline: pretraining helps under scarcity
under both readouts; the better readout depends on task difficulty); (C)
m6A panel from the end-to-end grid only (breaks the twin).

## Landed 09-07/08

Nothing in flight. Re-rendered 09-08 from the rebuilt parquets: Fig 4
(report/m6a_label_efficiency), ST1 (report/endpoints), analysis/m6a_{model_size_
scaling,grid_gap,pilot_gap,pilot_vs_floor} (rep-aware, frozen series). Figs
2, 3, 5 read ft_metrics only (unchanged since 09-04). Still crashing on
replicate leaves: analysis/m6a_confirmed_bracket/plot.py:37,
analysis/m6a_reference_trainsets/plot.py:49 (regex fix per plan 3b).

Recipe grid ANALYSED 09-08 (analysis/5mc_recipe_grid_selection; log row
filled; methodology 09-08): the pre-registered flip gate is degenerate at a
plateau; by amplitude, full fine-tuning with head 3e-3 / encoder 3e-5..1e-4
matches the frozen amplitude and beats the frozen level by ~0.02 in all archs
(h3em3_e3em5_w0.3_topall: 0.732 vs frozen 0.714 vs landed 0.727; amp 0.0055
vs 0.0086). Encoder LR drives instability. Best from-scratch recipe 0.680 vs
landed 0.6725.
SUBMITTED 09-08 (committed; singleton validated, then `gwf run ft_collect
pred_collect` = the 404 non-completed targets of both arms and nothing else):
finetune_stable_joint + m6a_stable_joint
(group `stable_joint`) = landed configs with encoder 3e-5 / pct_start 0.3 /
patience 0 / max_epochs 60 / max_steps 312,500 / 100k on gpu-h200 4h; full
ladder, reps 5/5/3/1/1, both inits. Gate 24 -> 25: 2507 -> 2909 targets
(+402, 0 removed; only ft_collect / pred_collect inputs changed). CPU smoke
passed (34 eval points, last step 120, rep 1 / seed 43 / offset 1000). Eval
scaffolds: analysis/{5mc,m6a}_stable_joint_eval (grid_collect the new dirs
first for the amplitude panel). `bash status.sh stable_joint` / `bash
status.sh analysis`. Watch enc 3e-5 at 100k / 8M from scratch, 100k H200 4h fit.

## To do (next session)

1. Commit today's delta (docs, report/ st-prefixed outputs, design doc).
2. Week 1 of the calendar: captions + claims ledger reconciled against the
   report/*/stats.json; Results 1-3 and 6 drafted; Methods skeleton from
   analysis/report_v1.md. Reads-per-chunk count (plan 3c: ~176 rows per
   read -> ~3 molecules per class at n=1k) as a small bare script.
3. Fig 4 decision (above), then captions against report/*/stats.json.
4. NEXT (new session): plan + implement ~/.claude/plans/report-dag.md (one
   `report` target rebuilding stale figures/tables; collectors; anchors) BEFORE
   the stable-arm landing; then landing = `gwf run report`, eval figures, log
   rows, Fig 2 / Fig 4 decision (B/D).

Tests: .venv only; 2026-09-04: 327 passed, 12 skipped; no code under test changed since.
## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: SSL lift capacity-ordered at n=1k, replicated (39/39 non-d128 positive; d128 negative 4/5) | finetune_example | early-stopped, oscillating joint recipe |
| CpG: within-cell spread = early-stopping lottery (survival r +0.86) | 5mc_val2_val3_tracking | motivates frozen-full + the recipe grid |
| CpG: frozen readout = low-n anchor: d128 lift +0.04..+0.06, spread halved, beats from scratch up to 10k, trails at 100k / 8M | finetune_frozen_full | 59/60 paired lifts positive |
| m6A: SSL lift 58/60 positive on the endpoint, +0.03..+0.04 AUPR at 1k; rep-0 below-floor cells were one hard draw | m6a_grid_2_2 + replicate dumps | endpoint bars from pred_metrics.parquet |
| m6A: frozen readout below joint FT in 120/120 cells; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen paired lift +0.08..+0.16, 60/60; negative_results 09-07 addendum |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-08 (grid gate).
