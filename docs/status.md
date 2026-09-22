# Research Status
*Last updated: 2026-09-21 (NEW: docs/ssl_lineage.md, the pretraining families tried and their probe numbers, for the Results setup paragraph; 09-19: the strand-view bug is verified independently and its fix plan is approved; Phases 1 and 2 (code) done, the v3 writers pass the physical tests, three rebuilds and the cheap arm await submission; otherwise as 09-17: linear baseline, report/slides, full-budget arms, d1024 excluded)*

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
anatomy of the lift (report/5mc_lift); Fig 3 = m6A (report/m6a_label_efficiency).

Arm names (fixed 09-10): early-stopped = finetune_example / m6a_grid_2_2;
frozen = finetune_frozen_full / m6a_frozen_full (encoder fixed, MLP head,
patience 0); stable = finetune_stable_joint / m6a_stable_joint (end-to-end,
head 3e-3, encoder 3e-5, warmup 0.3, patience 0, 60 epochs; group stable_joint).

## Compute
GenomeDK: 2 x 4 H200 (`gpu-h200`, MaxTime 7 days, node-local NVMe about 5.9 TB,
unadvertised and shared between jobs: one full 4.4 TB pretraining store per
node at a time); L40S `gpu-short` (2h cap). faststorage compresses: verify
outputs by content. Single-H200 throughput at d768, global batch 512: 4.78 it/s.

## Directory split (09-07) and report DAG (09-09/10)
`analysis/` = diagnostics; `report/` = manuscript figures and tables only,
one bare script per folder (png + svg + stats.json), reading only parquets
under data/02_analysis/, anchor stats and configs. Palette: frozen SSL
#eb6834, frozen random #8a8984, from scratch #4a3aa7, SSL fine-tuned #2a78d6.
`report/slides/` (09-17) = 14 talk figures, NOT registered. DAG (plan
`~/.claude/plans/report-dag.md`): collectors (group `analysis`) -> anchors ->
renderers (group `report`, registry `scripts/utils/report_items.py`) ->
`report` (MANIFEST.json). Standing pair `gwf run report collect_all`. Submit BY
NAME, terminal targets only; MAX_SLURM_DEPS = 1000.

## Numbers the manuscript rests on (val3 endpoints, replicated; Fig 1c, 2 / 3 stats.json)

5mC, frozen SSL vs from scratch (stable random init) d768: 0.707 / 0.609 (1k),
0.746 / 0.666 (5k), 0.754 / 0.681 (10k); 51/52 paired cells positive at
<= 10k. SSL fine-tuned vs from scratch 59/60, 1k +0.007 / +0.048 / +0.092 /
+0.104; ties frozen at 1k, ahead from 5k (20/20). Label efficiency vs from
scratch: frozen 1.6x / 4.1x / 14.2x / 17.7x, fine-tuned 1.3x / 4.5x / 17.9x /
20.6x. Frozen SSL minus frozen random 59/60 (supplement). Fig 2c rise over
width (d768 minus d128) at 1k / 5k / 10k: frozen +0.084 / +0.059 / +0.046,
fine-tuned +0.098 / +0.040 / +0.019. Probe AUROC (S4, d128..d768) 0.718 /
0.750 / 0.780 / 0.791 vs random encoder 0.659..0.716. Floors 0.5708 AUROC
(5mC), 0.8643 AUPR (m6A); reference CNN 0.9654.

Linear baseline (09-17, analysis/5mc_raw_logistic): one model for both views
0.609 / 0.663 / 0.674 / 0.703 / 0.707 at 1k .. 8M (from scratch within 0.011
of it at <= 10k); one model per view, forward rows 0.656 / 0.740 / 0.753 /
0.784 / 0.788. Same forward rows, same logistic classifier: pretrained readout
minus raw window +0.151 / +0.086 / +0.080 / +0.077 at 1k .. 100k
(analysis/5mc_forward_view_probe; control rerun in todo).

m6A (Fig 3): 1k levels frozen SSL 0.775 / 0.906 / 0.918 / 0.906, SSL
fine-tuned 0.908 / 0.926 / 0.926 / 0.910, from scratch 0.856 / 0.890 / 0.902 /
0.897; frozen minus from scratch 14/15 positive for d256-d768 at 1k, d128
negative; SSL fine-tuned minus from scratch 56/60; frozen minus frozen random
60/60. d512@100k from scratch 0.911 = accuracy-selection artifact (footnote).

## ## Strand views (docs/indexing_bug_v3.md; fix plan, five gated phases; GATE PASSED 09-22)

Three defects: (A) CpG v2 writer mirrors ri / rp inside every odd row; (B)
bam_to_zarr keeps the aligned BAMs' reverse-complemented SEQ next to native
tags; (C) the SSL writer has v1's same-index flip. Fixed as new code beside
the old (scripts/*_v3.py, sibling templates, rows memmap_v3 / memmap_raw_v3,
entry yoran_v3), tests/test_strand_views.py (8 passed, 5 strict xfails).
Stores: cpg_{pos,neg}_v3.memmap built and verified (odd rows 5.51 vs 0.17,
rows pair with v2); yoran_v3.zarr built (23.40M reads, native);
yoran_raw_v3.memmap building at 36 h (job 64519861, 8,895 of 11,768 shards
on 09-22 08:47), its shard_00000 already passes check_v3.py (both views 0.94,
strand cells 0.94 to 0.97). FOUND 09-22: the old yoran_raw.memmap is a
truncated build (killed 2026-05-08 at 8,197 of 11,778 shards), so ssl_58 saw
the first 69.6 percent of the reads in coordinate order.
Phase 2 gate (analysis/5mc_cpgv3_by_view, same ssl_58 encoders, fixed CpG
store): frozen SSL d768 1k 0.703 -> 0.802 (reverse view 0.599 -> 0.796,
forward 0.784 -> 0.808), 10k 0.758 -> 0.834, 100k 0.794 -> 0.858; frozen
random 1k 0.593 -> 0.671; view gap 0.01 everywhere. Defect A explains the
asymmetry; the encoder reads correct reverse windows. Readout PCA on v3
(analysis/5mc_latent_pca_v3): PC1 no longer the view (r -0.00 vs +0.89) and
alone scores 0.80 AUROC on both views. Figures: strand_view_alignment/
strand_view_alignment.png, 5mc_cpgv3_by_view/by_view_ladder.png,
5mc_latent_pca_v3/pca_readout_by_view.png, 5mc_pca_raw_vs_readout/ (raw
window 0.58 / readout 0.80 / untrained 0.62; rerun per encoder). NEXT ARM: the stable
arm on the fixed store, finetune_stable_joint_cpgv3 (registered, group cpgv3,
not submitted): from scratch and SSL fine-tuned on correct data = the three
manuscript series before the freeze, with the existing encoders.
Phase 3a pilots (09-21/22): DDP on an H200 node works, d768 14.7 it/s at 4
ranks (3.07x), d128 16.5 it/s; staging 4.9 GB/s at 48 streams and not counted
by the utilisation metric. Phase 3 (ssl_64, four widths, one node each, a
random 8,197-shard subset of the complete v3 store, ssl_58's step budgets,
48 to 120 h) is sized in the plan; configs next, then Phase 4 on the new
encoders, then the fold-in. `gwf run report collect_all` pulls the cpgv3 arms.

## Stable arms (finetune_stable_joint, m6a_stable_joint): ANALYSED 09-10

Log rows 09-08; negative_results 09-10 (two). 5mC lift 59/60; from scratch
-0.02 at 100k (encoder 3e-5 under-trains a random encoder). m6A within 0.01
of the early-stopped SSL series except d768@1k.

## Open items

All open tasks, the pipeline defects and the parked experiments are in
docs/todo.md. Manuscript work packages:
~/.claude/plans/read-the-plan-at-zippy-frog.md.

Tests (.venv): 09-04 327 passed / 12 skipped; +12 (09-09), +9 (09-10); 09-19
tests/test_strand_views.py 8 passed / 5 strict xfails (the old writers fail by
design); the three existing pipeline files unchanged, 44 passed.
## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed; per-family probe numbers incl. ssl_59/60/61/62 from the slurm logs: docs/ssl_lineage.md (09-21) |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: frozen readout = low-n anchor: beats from scratch up to 10k (51/52), trails at 8M | finetune_frozen_full | frozen minus frozen random 59/60 |
| CpG: stable recipe = frozen amplitude, ties frozen at 1k, beats it from 5k (20/20), lift 59/60 | finetune_stable_joint | Fig 2 series since 09-10 |
| Reverse-strand view misbuilt in both stores; pretrained encoder transfers on the forward view only (0.78 vs 0.60 at 1k); verified 09-19, fix in progress | analysis/strand_view_alignment, docs/indexing_bug_v3.md | negative_results 09-17; tests/test_strand_views.py |
| CpG: from scratch = logistic regression on the raw window up to 10k labels; pretrained readouts clear the linear model 48/52 and 50/52 | analysis/5mc_raw_logistic | negative_results 09-17; methodology 09-17 |
| m6A: SSL lift 58/60 positive on the endpoint | m6a_grid_2_2 | early-stopped; supplement only |
| m6A: frozen readout below end-to-end FT in every cell; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen minus frozen random 60/60 |
| m6A: stable recipe within 0.01 of the early-stopped SSL series except d768@1k; lift 56/60 | m6a_stable_joint | Fig 3 series since 09-10 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN under every recipe |
| m6A label noise: ~21% suspect positives | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-07, 09-08, 09-10, 09-17, 09-19 (acceptance statistic; v3 writers and registry).
