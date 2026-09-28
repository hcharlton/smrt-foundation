# Research Status
*Last updated: 2026-09-28 evening (report/ now renders every 5mC item from the corrected CpG store; one `gwf run report` submits the whole chain incl. the 8M rung; report_v2/ = frozen v2 render; anchor_5mc_ipd_floor_v3 = first DAG-produced anchor; CLAUDE.md rule 8; Discussion structure plan s.10, calendar s.11; ssl_64 d768 ends 09-29; supervisor meeting Wed 10-01)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) = a TARGETED MANUSCRIPT. Headline: a frozen kinetics foundation model
(ssl_58 autoencoder) plus a small readout matches or beats end-to-end
supervised training of the same architecture up to ~10^4 labelled windows,
with the lift growing with model width the fewer the labels (SimCLRv2's
principle, reproduced in a new modality), on two benchmarks. Plan file:
`~/.claude/plans/read-the-plan-at-zippy-frog.md` (sections 9 to 11: refs,
readiness, Discussion structure, compressed calendar); claims ledger in
`~/.claude/plans/it-s-time-to-write-partitioned-wilkes.md`.

Decisions 09-07: no linear-head arm (frozen head = Linear(d, d/2) -> GELU ->
Linear(d/2, 1); say "shallow readout"); m6A in the main text. 09-10: main
figures draw FULL-BUDGET arms only; series = frozen SSL / SSL fine-tuned
(stable, ssl init) / from scratch (stable, random init); frozen random to the
supplement. 09-11: no plateau claim; d1024 excluded; paired lift vs width =
Fig 2c; probe = S4. 09-14: three main figures (Fig 1 = draw.io a, b + the
5mC ladder c; Fig 2 = report/5mc_lift; Fig 3 = report/m6a_label_efficiency).
09-23: the early-stopped arm is SUPERSEDED and appears nowhere.
09-28 (SUPERSEDES the 09-23 hand-in scope): every 5mC figure and table is
rendered from the corrected store cpg_{pos,neg}_v3.memmap with the ssl_58
encoders (arms finetune_frozen_full_cpgv3, finetune_stable_joint_cpgv3); the
corpus defect stays in the encoders as a stated limitation; ssl_64 enters only
if landed by 10-05, else defense material; WP5 (confirmed subset) cut;
report_v2/ keeps the v2 render, revert = one commit (methodology 09-28).
Rule 8 (CLAUDE.md, 09-28): every persistent result comes from committed code
run as a gwf target; anchors included.

Arm names: frozen = finetune_frozen_full[_cpgv3] / m6a_frozen_full (encoder
fixed, MLP head, patience 0); stable = finetune_stable_joint[_cpgv3] /
m6a_stable_joint (end-to-end, head 3e-3, encoder 3e-5, warmup 0.3, patience 0,
60 epochs). early-stopped (finetune_example / m6a_grid_2_2) = not reported.

## Compute
GenomeDK: 2 x 4 H200 (`gpu-h200`, MaxTime 7 d, node-local NVMe about 5.9 TB);
L40S `gpu-short` (2 h cap). Maintenance reservation root_275 on ALL gn nodes
Wed 10-01 12:00 to 16:00: a job must fit before it (8M rung walltime set to
3 h in both cpgv3 configs for that reason; measured 15 to 84 min).
faststorage compresses: verify outputs by content. d768 on one H200 4.78 it/s.

## Report DAG (09-09/10; anchors as targets since 09-28)
`analysis/` = diagnostics; `report/` = manuscript figures and tables, one bare
script per folder, reading only parquets under data/02_analysis/, anchor
stats and configs. Palette: frozen SSL #eb6834, frozen random #8a8984, from
scratch #4a3aa7, SSL fine-tuned #2a78d6. Chain: collectors (group analysis)
-> anchors (`anchor_<name>`, group analysis, templates.report_script) ->
renderers (group report, registry scripts/utils/report_items.py) -> `report`
(MANIFEST.json). `gwf run report` dry run 09-28: 176 cpgv3 fine-tune and dump
targets, fteval x 2, ft_collect, pred_collect, dataset_inventory (v3 memmaps),
anchor_5mc_ipd_floor_v3, ten items, report; no SSL target. Nothing renders
until the slowest 8M cell lands (Wed night or Thu am is the estimate).
tests/test_report_registry.py: 5 passed, 1 failed until the anchor has run
(fig1c's input analysis/5mc_ipd_floor_v3/stats.json absent); S4 keeps the v2
floor (its probe ran on v2 val1). report/slides/ (09-17) not registered.

## Numbers (val3 endpoints; v2 store = the report_v2/ render, SUPERSEDED for
## 5mC once the chain lands; m6A unchanged)

5mC v2, frozen SSL vs from scratch d768: 0.707 / 0.609 (1k), 0.746 / 0.666
(5k), 0.754 / 0.681 (10k); 51/52 paired cells positive at <= 10k. SSL
fine-tuned vs from scratch 59/60, 1k +0.007 / +0.048 / +0.092 / +0.104; ties
frozen at 1k (+0.003, 14/20), ahead from 5k (20/20). Label efficiency vs from
scratch (log-linear between rungs): fine-tuned 1.3x / 4.5x / 17.9x / 20.6x.
Rise over width (d768 minus d128) at 1k / 5k / 10k: frozen +0.084 / +0.059 /
+0.046, fine-tuned +0.098 / +0.040 / +0.019. Probe AUROC (S4) 0.718 / 0.750 /
0.780 / 0.791 vs random encoder 0.659..0.716. Floors 0.5708 AUROC (5mC v2),
0.8643 AUPR (m6A); reference CNN 0.9654. Linear baseline (v2): from scratch
within 0.011 of logistic regression at <= 10k (26/52); per-view forward rows
0.656 at 1k.

5mC v3 (frozen arm on cpg_*_v3, same ssl_58 encoders; rep 0 dumps,
analysis/5mc_cpgv3_by_view): d768 0.802 / 0.826 / 0.834 / 0.858 at 1k .. 100k
(v2: 0.703 / 0.745 / 0.758 / 0.794); reverse view 0.599 -> 0.796, view gap 0.01;
widths at 1k 0.667 / 0.729 / 0.785 / 0.802; frozen random d768 1k 0.593 -> 0.671
(lift vs control +0.131). From scratch and SSL fine-tuned on v3: [pending] in the
chain. ssl_64 interim d768 (3.9M) logistic ladder 0.815 vs ssl_58 0.801 at 1k on
v3, 14/14 paired chunks (analysis/5mc_readout_ladder; not a manuscript number).

m6A (Fig 3): 1k levels frozen SSL 0.775 / 0.906 / 0.918 / 0.906, SSL
fine-tuned 0.908 / 0.926 / 0.926 / 0.910, from scratch 0.856 / 0.890 / 0.902 /
0.897; frozen minus from scratch 14/15 positive for d256-d768 at 1k, d128
negative; frozen below end-to-end 120/120; SSL fine-tuned minus from scratch
56/60; frozen minus frozen random 60/60. d512@100k from scratch 0.911 =
accuracy-selection artifact (hollow marker). Suspect positives 21 percent.
Fine-tune wall times (analysis/ft_walltime): frozen 1k to 100k 4 to 13 min on
one L40S; 8M on one H200 15 to 32 min frozen vs 27 to 85 end-to-end.

## Strand views (docs/indexing_bug_v3.md; GATE PASSED 09-22)
Three defects (A: CpG v2 writer mirrors ri / rp in every odd row; B:
bam_to_zarr keeps aligned BAMs' reverse-complemented SEQ next to native tags;
C: the SSL writer has v1's same-index flip), fixed as new code beside the old
(scripts/*_v3.py, tests/test_strand_views.py 8 passed, 5 strict xfails).
Stores: cpg_{pos,neg}_v3.memmap verified (same rows, order, split as v2);
yoran_v3.zarr; yoran_raw_v3.memmap complete (11,768 shards). The old
yoran_raw.memmap is a truncated build and ssl_58 saw 6,605 shards; ssl_64
keeps the 8,197-shard draw. Phase 3 (ssl_64, corrected corpus): d768 running
on gn-1003, ends about 09-29 08:00 (probe plateau since 2.5M, best 0.874 at
3.9M); d512 blocked by the maintenance reservation, d256 / d128 pending.
Phase 4 (arms on ssl_64) after that. m6A store never checked for the mirror
(to do, as a gwf target). Readout diagnostics 09-28: layer sweep says the
centre latent is right at every depth, blocks 5 and 6 best by 0.008, default
kept; the single-PC PCA score is not a readout gate (negative_results 09-28).

## Manuscript state (user writes every sentence)
Intro, Results (v2 numbers), Methods drafted; Discussion = stub (structure:
plan s.10, five paragraphs); Abstract, supplement text: empty. Calendar (plan
s.11): Tue store-independent writing; Wed 10-01 supervisor meeting decides v3
vs v2 BEFORE any Results retype; Wed pm to Thu retype Results and the Methods
Data paragraph; Thu am gate on the 8M column (fallback report_v2 plus the
disclosure paragraph); Fri 10-02 content-complete; 10-05 to 10-09 Part A.

## Open items
docs/todo.md (single backlog). Manuscript work packages, checklist, Discussion
structure and calendar: ~/.claude/plans/read-the-plan-at-zippy-frog.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed; docs/ssl_lineage.md |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG v2: frozen readout beats from scratch up to 10k (51/52), trails at 8M | finetune_frozen_full | frozen minus frozen random 59/60 |
| CpG v2: stable recipe ties frozen at 1k, beats it from 5k (20/20), lift 59/60 | finetune_stable_joint | from scratch -0.02 at 100k (recipe under-trains a random encoder) |
| CpG v3: same encoders, frozen d768 1k 0.703 -> 0.802, view gap 0.01 | finetune_frozen_full_cpgv3 | log row 09-19; the manuscript's 5mC store since 09-28 |
| From scratch = logistic regression on the raw window up to 10k (v2) | analysis/5mc_raw_logistic | negative_results 09-17 |
| Reverse-strand view misbuilt in both stores; three defects, v3 writers | docs/indexing_bug_v3.md | negative_results 09-17; tests/test_strand_views.py |
| m6A: frozen readout below end-to-end in every cell; d128 below the floor at 1k | m6a_frozen_full | frozen minus frozen random 60/60 |
| m6A: stable recipe lift 56/60; ssl@8M 0.979 vs reference CNN 0.965 | m6a_stable_joint | Fig 3 series; 21 percent suspect positives |
