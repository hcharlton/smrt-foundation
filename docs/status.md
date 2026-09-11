# Research Status
*Last updated: 2026-09-11 (Figs 2-4 + ST1 on the full-budget arms; Fig 3b = lift vs width; probe -> S4, Fig 5 -> S3; d1024 excluded, plateau claim withdrawn; from-scratch rerun PARKED)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) = a TARGETED MANUSCRIPT. Headline: a frozen kinetics foundation model
(ssl_58 autoencoder) plus a small readout matches or beats end-to-end
supervised training of the same architecture up to ~10^4 labelled windows,
with the lift growing with model width the fewer the labels (SimCLRv2's
principle, reproduced in a new modality), on two benchmarks. Plan file:
`~/.claude/plans/it-s-time-to-write-partitioned-wilkes.md` (claims ledger,
figure set, writing order, calendar; figure freeze Fri 09-26).

Decisions 09-07: no linear-head arm (frozen head = Linear(d, d/2) -> GELU ->
Linear(d/2, 1); say "shallow readout", never "one linear layer"); m6A in the
main text. Decision 09-10: main figures draw FULL-BUDGET arms only; series =
frozen SSL / SSL fine-tuned (stable, ssl init) / from scratch (stable, random
init); frozen random (control) and the early-stopped grid go to the supplement.
Decision 09-11: no plateau claim; d1024 excluded (schedule not comparable, ST2
column kept as excluded); Fig 3b = paired lift vs width; probe = S4.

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
figure / table in the plan's section 2); supplement figures in
`report/supplement/<folder>/` under the same rules (S3 = the former Fig 5, S4 = probe). No script under report/ reads a run
dir, checkpoint, BAM or shard: inputs are the parquets under
data/02_analysis/, the analysis/ anchor stats.json files, configs and schema
files. Palette (CVD-checked): frozen SSL #eb6834, frozen random #8a8984, from
scratch #4a3aa7, SSL fine-tuned #2a78d6, archs = blue ramp (d512 shares
#2a78d6 with SSL fine-tuned; separate legends, revisit before the freeze).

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

## Numbers the manuscript rests on (val3 endpoints, replicated; Fig 2 / 4 stats.json)

5mC, frozen SSL vs from scratch (stable random init) d768: 0.707 / 0.609 (1k),
0.746 / 0.666 (5k), 0.754 / 0.681 (10k); 51/52 paired cells positive at
<= 10k (same count against the early-stopped baseline); figure crossover for
the 8-layer archs between 100k and 8M because that baseline under-trains at
100k (0.02 low, known); text quotes the crossover as 10k-100k from the
early-stopped 100k / 8M runs (S3: 0.806 vs 0.798 at 100k). SSL fine-tuned vs
from scratch 59/60, 1k +0.007 / +0.048 / +0.092 / +0.104; ties frozen at 1k,
ahead from 5k (20/20). Label efficiency vs from scratch: frozen 1.6x / 4.1x /
14.2x / 17.7x, fine-tuned 1.3x / 4.5x / 17.9x / 20.6x (d512 / d768 bracketed
by 10k and 100k). Frozen SSL minus frozen random 59/60 (supplement). Fig 3b
rise over width (d768 minus d128) at 1k / 5k / 10k: frozen +0.084 / +0.059 /
+0.046, fine-tuned +0.098 / +0.040 / +0.019. Probe AUROC (S4, d128..d768)
0.718 / 0.750 / 0.780 / 0.791 vs random encoder 0.659..0.716. Floors 0.5708 AUROC (5mC),
0.8643 AUPR (m6A); reference CNN 0.9654. Molecules per class per replicate
(5mC): 1k 2-4, 5k 12-17, 10k 26-31, 100k ~290; m6A 1k: 13 pos / 2 neg fibers.

m6A (Fig 4, stable from scratch): 1k levels frozen SSL 0.775 / 0.906 / 0.918 /
0.906, SSL fine-tuned 0.908 / 0.926 / 0.926 / 0.910, from scratch 0.856 /
0.890 / 0.902 / 0.897. Frozen SSL minus from scratch +0.017 / +0.016 / +0.009
at 1k for d256-d768 (14/15), d128 negative at every n; SSL fine-tuned minus
from scratch 56/60, 1k +0.053 .. +0.013 (20/20; order reversed by baseline
under-training at 120 steps, quote per arch). Frozen minus frozen random
60/60 (supplement). d512@100k from scratch 0.911 = accuracy-selection
artifact (memorised model; AUROC-selected ckpt 0.9945 vs 0.9910 balanced
AUROC, no natural dump): footnote or dump it before the freeze.

## Stable arms (finetune_stable_joint, m6a_stable_joint): ANALYSED 09-10

Log rows 09-08 filled; negative_results 09-10 (two); analysis/{5mc,m6a}_stable_joint_eval.
5mC MET: 120/120 to budget; SSL-run amplitude 0.0065 / 0.0049 / 0.0046 at
1k / 5k / 10k = frozen, a third of the early-stopped; spread = frozen; d128
negative transfer gone; lift 59/60, capacity-ordered at 1k. Stable vs
early-stopped from scratch: +0.013..+0.025 at 1k, equal at 5k / 10k, -0.02
at 100k (encoder 3e-5 under-trains a random encoder), -0.003 at 8M. m6A
PARTIAL: within 0.01 of the early-stopped SSL series except d768@1k
(-0.022); 15/40 runs at 1k still rising at step 120 (11 random).

## PARKED (after this manuscript version): from-scratch arm with its own encoder LR

From-scratch only, rungs 1k-100k, the early-stopped config minus the stop
(encoder 3e-4, patience 0, 60 epochs, 100k on gpu-h200 4h): 52 gpu-short +
4 x 4h H200 per benchmark, ~32 H200-hours total. 8M cells NOT needed: the
early-stopped arm's from-scratch 8M runs reached the 312,500 cap at 3e-4
(5mC 4/4, m6A 3/4; d768 m6A stopped at 90,610 after a collapse that
post-dates its selected checkpoint). Buys one rung: the 100k from-scratch
level (+0.02) and a measured crossover; <= 10k and 8M unchanged.
Also parked: empirical site-level aggregation on 5mC (PacBio public set,
human): pbmm2 on the val3 reads, full-val3 inference for 2-3 models (~43M
windows, 1-2 H200-h each), group by site (val3 alone: millions of CpGs with a
read from each library). The aggregation theory (S7 for one day) is a
diagnostic in analysis/5mc_aggregation_theory since 09-11: band at the
measured rho (ceiling 0.955 for the d768 frozen 1k readout, 0.84 for d128;
0.99 needs per-read AUROC 0.769), fraction-estimation coverage multiplier
7.8x vs a perfect caller (2.3x at 8M). Dropped from the manuscript because
the one-state-per-site model does not describe Fiber-seq or heterogeneous
CpGs (methodology 09-11); the Discussion answers "is 0.71 useful" in two
sentences.

## To do (next session)

1. After commit: `gwf run report` (MANIFEST.json; targets fig5 -> s3, + s4;
   gate snapshot +2 / -1; figure outputs are fresh). Main text = Figs 1-4 + tables,
   all on full-budget arms (done 09-10). Next: supplement figure for frozen SSL
   vs frozen random (S2 from analysis/5mc_model_size_scaling, into
   report/supplement/); decide the d512@100k m6A artifact cell; Fig 1 schematic.
2. Report-DAG phase 3 (anchors as targets).
3. Week 1 of the calendar: captions + claims ledger (C1-C11, plan section 1)
   against report/*/stats.json; Results 1-3 and 6; Methods skeleton from
   analysis/report_v1.md.

Tests (.venv): 09-04 327 passed / 12 skipped; +12 (09-09), +9 (09-10); test_report_registry 6 passed after the 09-11 edits (Fig 3, S4, ST2).

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: SSL lift capacity-ordered at n=1k, replicated (39/39 non-d128 positive; d128 negative 4/5) | finetune_example | early-stopped, oscillating joint recipe; supplement only |
| CpG: within-cell spread = early-stopping lottery (survival r +0.86) | 5mc_val2_val3_tracking | motivates frozen-full + the recipe grid |
| CpG: frozen readout = low-n anchor: beats from scratch up to 10k (51/52 against either baseline), trails at 8M | finetune_frozen_full | frozen minus frozen random 59/60 |
| CpG: stable recipe (head 3e-3 / enc 3e-5 / warmup 0.3, patience 0) = frozen amplitude, ties frozen at 1k, beats it from 5k (20/20), lift 59/60, no d128 negative transfer | finetune_stable_joint | random init under-trains at 100k (-0.02); Fig 2 series since 09-10 |
| m6A: SSL lift 58/60 positive on the endpoint, +0.03..+0.04 AUPR at 1k | m6a_grid_2_2 + replicate dumps | early-stopped; supplement only |
| m6A: frozen readout below end-to-end FT in every cell; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen minus frozen random +0.08..+0.16, 60/60 |
| m6A: stable recipe within 0.01 of the early-stopped SSL series except d768@1k (-0.022); lift 56/60; 1k budget short (15/40 still rising) | m6a_stable_joint | Fig 4 series since 09-10; negative_results 09-10 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN under every recipe |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-07, 09-08 (grid gate, stable arm), 09-10 (report DAG, arm names, main-figure series).
