# Research Status
*Last updated: 2026-09-10 (stable arms ANALYSED, log rows filled; Fig 2 / Fig 4 series decision OPEN, recommendation below; report/ untouched)*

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
end-to-end = from-scratch baseline; m6A in the main text. Series vocabulary:
frozen SSL / frozen random / from scratch / SSL fine-tuned, qualified
"(early-stopped)" or "(stable)" wherever both end-to-end recipes appear.

Arm names (fixed 09-10; "landed" in log rows before 09-10 = early-stopped):
early-stopped = finetune_example / m6a_grid_2_2 (end-to-end, head 3e-3,
encoder 3e-4, warmup 0.1, patience 8, 20 epochs); frozen = finetune_frozen_full
/ m6a_frozen_full (encoder fixed, MLP head, patience 0, full budget); stable =
finetune_stable_joint / m6a_stable_joint (end-to-end, head 3e-3, encoder 3e-5,
warmup 0.3, patience 0, 60 epochs; gwf group stable_joint). "Landed" is a
status word only (an arm has finished).

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (2h cap). faststorage compresses: verify outputs by content.

## Directory split (09-07) and report DAG (09-09/10)

`analysis/` = diagnostics; `report/` = manuscript figures and tables only,
one bare script per folder (png 300 ppi + svg + stats.json; folder per
figure / table in the plan's section 2). No script under report/ reads a run
dir, checkpoint, BAM or shard: inputs are the parquets under
data/02_analysis/, the analysis/ anchor stats.json files, configs and schema
files. Palette (CVD-checked): frozen SSL #eb6834, frozen random #8a8984, from
scratch #4a3aa7, SSL fine-tuned #2a78d6, archs = blue ramp.

DAG (plan `~/.claude/plans/report-dag.md`): collectors (group `analysis`:
ft_collect, pred_collect, collect_<exp> on the six manuscript arms,
ssl_collect, dataset_inventory, collect_all -> INDEX.md) -> anchors ->
renderers (group `report`, registry `scripts/utils/report_items.py`) ->
terminal `report` writing report/MANIFEST.json (`--check`). Committed 09-10
(83f8edd); standing pair `gwf run report collect_all`. Phase 3 (anchors as
targets) not started. Gate 27: 2927 targets.

## Workflow: gwf DAG, data/ssl/finetune/stable_joint/recipe_grid/analysis/report

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/`. `bash status.sh [group]`. Submit BY NAME,
  terminal targets only. MAX_SLURM_DEPS = 1000.
- Parquets under `data/02_analysis/` (ft_metrics 744 rows, pred_metrics 504
  dumps, <exp>_{runs,curves}, ssl_*, datasets): see INDEX.md.

## Numbers the manuscript rests on (val3 endpoints, replicated)

5mC (report/*/stats.json; ledger in the plan): frozen SSL vs early-stopped from
scratch d768 0.707 / 0.590 (1k), 0.746 / 0.639 (5k), 0.754 / 0.675 (10k),
overtaken at 100k; label-efficiency 2.0x / 3.9x / 14.5x / 17.5x (d128..d768,
stats only); frozen lift 59/60 positive. Probe AUROC 0.718 / 0.750 / 0.780 /
0.791 / 0.784. Floors 0.5708 AUROC (5mC), 0.8643 AUPR (m6A); reference CNN
0.9654. Molecules per class per replicate (5mC): 1k 2-4, 5k 12-17, 10k 26-31,
100k ~290; m6A 1k: 13 pos / 2 neg fibers. Pretraining compute: ST2.

m6A (landed 09-07/08): early-stopped joint lift at 1k +0.027 / +0.034 / +0.038 /
+0.042, 58/60; frozen lift +0.08..+0.16, 60/60; frozen below joint FT
120/120; frozen SSL at 1k vs from scratch: d128 0.775 (below floor), d256
0.906 / 0.891, d512 0.918 / 0.895, d768 0.906 / 0.891.

## Stable arms (finetune_stable_joint, m6a_stable_joint): ANALYSED 09-10

Log rows 09-08 filled; negative_results 09-10 (two entries); figures + stats.json in analysis/{5mc,m6a}_stable_joint_eval.

5mC, hypothesis MET: 120/120 to budget; amplitude of the SSL runs 0.0065 /
0.0049 / 0.0046 at 1k / 5k / 10k = frozen (0.0080 / 0.0053 / 0.0056), a
third of the early-stopped recipe's; spread = frozen; d128 negative transfer gone (+0.007 at
1k, +0.049 at 5k); paired lift 59/60, capacity-ordered at 1k (+0.007 / +0.048
/ +0.092 / +0.104). Stable SSL vs frozen SSL: ties at 1k (within 0.01),
ahead 20/20 at 5k (+0.009..+0.028), 12/12 at 10k, +0.03..+0.12 at 100k / 8M.
Stable SSL vs early-stopped SSL: +0.01..+0.02 (8-layer) and +0.04..+0.07 (d128) at
<= 10k, equal at 100k / 8M. Stable from scratch vs early-stopped from scratch:
+0.013..+0.025 at 1k, equal at 5k / 10k, -0.02..-0.025 at 100k (encoder 3e-5
under-trains a random encoder, as pre-registered), -0.003 at 8M. Frozen SSL
beats from scratch at <= 10k against BOTH baselines (51/52 each); the
crossover rung is 10k-100k against the early-stopped baseline and 100k-8M against
the stable one (artifact). SSL checkpoint at 1k = early peak (12-39% of
budget) with a slow drawdown, not a zigzag.

m6A, PARTIAL: stable SSL within 0.01 of the early-stopped SSL fine-tuned in every
cell except d768@1k (-0.022, rep 0 below the floor); 15/40 runs at 1k still
rising at step 120 (11 random), so the stable from scratch is 0.028 below
the early-stopped series at d128@1k and the stable lift at 1k (+0.053 .. +0.013, 20/20) has
the capacity order REVERSED (baseline under-training; never quote it as
ordered). Lift 56/60. Stable SSL below the floor in 2/20 cells at 1k (early-stopped
0/20). d512@100k from scratch (0.911) = accuracy-selection artifact of the
patience-0 budget (memorised model; AUROC-selected checkpoint at step 1,302
scores 0.9945 balanced AUROC vs 0.9910; no natural dump for it).

## DECISION OPEN: Fig 2 / Fig 4 series (plan section 1, options A-D)

Recommendation (Claude, 09-10, for the user's call): option B populated by
the stable arm's SSL series. Fig 2a / 4a: frozen SSL, frozen random, from
scratch (EARLY-STOPPED random init: stronger baseline at >= 100k, within 0.01 of the
best of 200 recipes at 5k), SSL fine-tuned (STABLE ssl init). Panel b:
within-arm paired lifts, frozen and stable (59/60 and 59/60 on 5mC; 60/60 and
56/60 on m6A). Panel c: frozen SSL and SSL fine-tuned each minus from scratch
(cross-recipe pairing, said in the caption). Supplement S3: stable from
scratch vs early-stopped from scratch (early-stop cost 0.01-0.025 at 1k, 0 at 5k /
10k, under-training at 100k), the early-stopped SSL fine-tuned lottery, amplitudes.
Fig 5 to the supplement with the stable series added (its point becomes
"encoder LR, not the readout, sets the stability"). Headline stays a 5mC
statement for the frozen readout (<= 10^4 vs from scratch); second clause:
end-to-end fine-tuning of the pretrained encoder recovers the frozen level at
1k and exceeds it from 5k, on both benchmarks. m6A floor sentence becomes
per arch and per readout; the m6A lift is quoted per arch, not as ordered.

## To do (next session)

1. User: Fig 2 / Fig 4 decision (above). Then: SERIES dicts in
   report/{5mc,m6a}_label_efficiency, ARMS in report/endpoints, CURVES +
   SERIES in report/readout_stability, REPORT_ITEMS inputs, `gwf run report`,
   methodology entry for the series / baseline choice.
2. Report-DAG phase 3 (anchors as targets).
3. Week 1 of the calendar: captions + claims ledger against
   report/*/stats.json (C1-C10 rewritten for the four-series figures);
   Results 1-3 and 6; Methods skeleton from analysis/report_v1.md.

Tests (.venv): 09-04 327 passed / 12 skipped; +12 (09-09), +9 (09-10); test_report_registry 6 passed after the rename.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: SSL lift capacity-ordered at n=1k, replicated (39/39 non-d128 positive; d128 negative 4/5) | finetune_example | early-stopped, oscillating joint recipe |
| CpG: within-cell spread = early-stopping lottery (survival r +0.86) | 5mc_val2_val3_tracking | motivates frozen-full + the recipe grid |
| CpG: frozen readout = low-n anchor: d128 lift +0.04..+0.06, spread halved, beats from scratch up to 10k, trails at 100k / 8M | finetune_frozen_full | 59/60 paired lifts positive |
| CpG: stable joint recipe (head 3e-3 / enc 3e-5 / warmup 0.3, patience 0) = frozen amplitude, ties frozen at 1k, beats it from 5k (20/20), lift 59/60, no d128 negative transfer | finetune_stable_joint | random init under-trains at 100k (-0.02); log 09-08 filled 09-10 |
| m6A: SSL lift 58/60 positive on the endpoint, +0.03..+0.04 AUPR at 1k | m6a_grid_2_2 + replicate dumps | endpoint bars from pred_metrics.parquet |
| m6A: frozen readout below joint FT in 120/120 cells; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen paired lift +0.08..+0.16, 60/60 |
| m6A: stable recipe within 0.01 of the early-stopped SSL series except d768@1k (-0.022); lift 56/60; 1k budget short (15/40 still rising) | m6a_stable_joint | negative_results 09-10 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN under every recipe |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-07, 09-08 (grid gate, stable arm), 09-10 (report DAG).
