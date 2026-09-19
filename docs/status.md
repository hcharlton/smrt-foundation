# Research Status
*Last updated: 2026-09-17 (NEW, read first: strand-view defects in BOTH data stores, see 'Strand views' below; linear baseline: from scratch = logistic regression at <= 10k; report/slides 14 talk figures; otherwise as 09-11: full-budget arms, probe -> S4, Fig 5 -> S3, d1024 excluded)*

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
column kept as excluded); paired lift vs width = Fig 2c; probe = S4.
Decision 09-14: three main figures. Fig 1 = draw.io schematic (a pretraining,
b downstream) + c the 5mC ladder (report/5mc_ladder, drop-in SVG); Fig 2 =
anatomy of the lift (report/5mc_lift: lifts vs n, lift vs width, levels vs
width); Fig 3 = m6A (report/m6a_label_efficiency). The old
5mc_label_efficiency and capacity_scaling folders are removed.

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

`report/slides/<n>_<slug>/` (09-17) = 14 talk figures, one idea each, 5mC only, bare plot.py, NOT
registered; stats.json anchors under analysis/{ssl_input_example,5mc_raw_logistic,5mc_window_pca,5mc_latent_pca}.

DAG (plan `~/.claude/plans/report-dag.md`): collectors (group `analysis`:
ft_collect, pred_collect, collect_<exp>, ssl_collect, dataset_inventory,
collect_all -> INDEX.md) -> anchors -> renderers (group `report`, registry
`scripts/utils/report_items.py`) -> `report` writing report/MANIFEST.json
(`--check`). Standing pair `gwf run report collect_all`. Anchors as targets
not started. Gate 27: 2927 targets. `workflow.py` = registry + wiring,
`templates.py` = templates; `bash status.sh [group]`; submit BY NAME, terminal
targets only; MAX_SLURM_DEPS = 1000. Parquets under `data/02_analysis/`
(ft_metrics 744 rows, pred_metrics 504 dumps): see INDEX.md.

## Numbers the manuscript rests on (val3 endpoints, replicated; Fig 1c, 2 / 3 stats.json)

5mC, frozen SSL vs from scratch (stable random init) d768: 0.707 / 0.609 (1k),
0.746 / 0.666 (5k), 0.754 / 0.681 (10k); 51/52 paired cells positive at
<= 10k (same count against the early-stopped baseline); figure crossover for
the 8-layer archs between 100k and 8M because that baseline under-trains at
100k (0.02 low, known); text quotes the crossover as 10k-100k from the
early-stopped 100k / 8M runs (S3: 0.806 vs 0.798 at 100k). SSL fine-tuned vs
from scratch 59/60, 1k +0.007 / +0.048 / +0.092 / +0.104; ties frozen at 1k,
ahead from 5k (20/20). Label efficiency vs from scratch: frozen 1.6x / 4.1x /
14.2x / 17.7x, fine-tuned 1.3x / 4.5x / 17.9x / 20.6x (d512 / d768 bracketed
by 10k and 100k). Frozen SSL minus frozen random 59/60 (supplement). Fig 2c
rise over width (d768 minus d128) at 1k / 5k / 10k: frozen +0.084 / +0.059 /
+0.046, fine-tuned +0.098 / +0.040 / +0.019. Probe AUROC (S4, d128..d768)
0.718 / 0.750 / 0.780 / 0.791 vs random encoder 0.659..0.716. Floors 0.5708 AUROC (5mC),
0.8643 AUPR (m6A); reference CNN 0.9654. Molecules per class per replicate
(5mC): 1k 2-4, 5k 12-17, 10k 26-31, 100k ~290; m6A 1k: 13 pos / 2 neg fibers.

Strand views (09-17; READ docs/indexing_bug_v3.md: every code location to the
line, evidence, required changes, acceptance test; todo defects 8 to 10).
Three defects: (A) CpG v2 writer flips ri / rp a second time, odd rows have
the kinetics mirrored inside the window; (B) bam_to_zarr ignores the mapping
strand of the aligned unlabelled BAMs; (C) the SSL writer still has v1's
same-index flip. B + C: each pretraining read has correspondence in one view
only (verified against is_reverse, 0.93 / 0.97). Pretrained arms transfer on
forward-view rows only: d768 1k val3 forward / reverse frozen 0.784 / 0.599,
fine-tuned 0.792 / 0.591, from scratch 0.613 / 0.612; 8M 0.905 / 0.874 vs
0.893 / 0.873. Readout PCA, zero labels: best PC 0.699 (forward view 0.795).
Nothing fixed or rebuilt; decision open.

Linear baseline (09-17, analysis/5mc_raw_logistic; same chunks, val3 rows and
val2 selection as the arms): one model for both views 0.609 / 0.663 / 0.674 /
0.703 / 0.707 at 1k .. 8M (from scratch within 0.011 of it at <= 10k); one
model per view, forward rows 0.656 / 0.740 / 0.753 / 0.784 / 0.788 (the mirror
costs a linear model 0.05 to 0.08). NOT MOOT: same forward rows, same logistic
classifier, pretrained readout minus raw window +0.151 / +0.086 / +0.080 /
+0.077 at 1k .. 100k (analysis/5mc_forward_view_probe; control rerun in todo).

m6A (Fig 3, stable from scratch): 1k levels frozen SSL 0.775 / 0.906 / 0.918 /
0.906, SSL fine-tuned 0.908 / 0.926 / 0.926 / 0.910, from scratch 0.856 /
0.890 / 0.902 / 0.897. Frozen SSL minus from scratch +0.017 / +0.016 / +0.009
at 1k for d256-d768 (14/15), d128 negative at every n; SSL fine-tuned minus
from scratch 56/60, 1k +0.053 .. +0.013 (20/20; order reversed by baseline
under-training at 120 steps, quote per arch). Frozen minus frozen random
60/60 (supplement). d512@100k from scratch 0.911 = accuracy-selection
artifact (memorised model; AUROC-selected ckpt 0.9945 vs 0.9910 balanced
AUROC, no natural dump): footnote or dump it before the freeze.

## Stable arms (finetune_stable_joint, m6a_stable_joint): ANALYSED 09-10

Log rows 09-08; negative_results 09-10 (two); analysis/{5mc,m6a}_stable_joint_eval.
5mC MET: 120/120 to budget, amplitude and spread = frozen (a third of the
early-stopped), no d128 negative transfer, lift 59/60; from scratch -0.02 at
100k (encoder 3e-5 under-trains a random encoder). m6A PARTIAL: within 0.01 of
the early-stopped SSL series except d768@1k (-0.022); 15/40 runs at 1k still
rising at step 120.

## Open items

All uncompleted tasks, the pipeline defects found 09-14/15 and the parked
experiments are in docs/todo.md (only open items; completed ones are
deleted there and recorded in the log or methodology). The manuscript
work packages are in ~/.claude/plans/read-the-plan-at-zippy-frog.md.

Tests (.venv): 09-04 327 passed / 12 skipped; +12 (09-09), +9 (09-10);
test_report_registry 6 passed after the 09-14 figure set.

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
| Reverse-strand view misbuilt in both stores; pretrained encoder transfers on the forward view only (0.78 vs 0.60 at 1k), from scratch symmetric | analysis/strand_view_alignment, 5mc_latent_pca | negative_results 09-17; every endpoint averages both views |
| CpG: from scratch = logistic regression on the raw window up to 10k labels (26/52 paired cells, within 0.011); networks lead only from 100k; pretrained readouts clear the linear model 48/52 and 50/52 | analysis/5mc_raw_logistic | negative_results 09-17; methodology 09-17 |
| m6A: SSL lift 58/60 positive on the endpoint, +0.03..+0.04 AUPR at 1k | m6a_grid_2_2 + replicate dumps | early-stopped; supplement only |
| m6A: frozen readout below end-to-end FT in every cell; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen minus frozen random +0.08..+0.16, 60/60 |
| m6A: stable recipe within 0.01 of the early-stopped SSL series except d768@1k (-0.022); lift 56/60; 1k budget short (15/40 still rising) | m6a_stable_joint | Fig 4 series since 09-10; negative_results 09-10 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN under every recipe |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-07, 09-08 (grid gate, stable arm), 09-10 (report DAG, arm names, main-figure series), 09-17 (matched linear baseline).
