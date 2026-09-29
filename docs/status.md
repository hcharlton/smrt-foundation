# Research Status
*Last updated: 2026-09-29 midday (quoted statistics now come from report/results_numbers/*.csv; report/ cleaned; the corrected-store chain landed: every 5mC figure and table now renders from cpg_*_v3 with the ssl_58 encoders; frozen claim restricted to d256 and wider; floor 0.623; manuscript text still carries old-store numbers; supervisor meeting Wed 10-01; ssl_64 d768 still running)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) = a TARGETED MANUSCRIPT. Headline: pretraining on
unlabelled polymerase kinetics (ssl_58 masked autoencoder) makes modification calling
label-efficient: fine-tuning the pretrained encoder beats the same architecture from scratch at
every label budget, a frozen encoder with a shallow readout suffices up to 10^4 labels for d256
and wider, and the lift grows with width the fewer the labels (SimCLRv2's principle in a new
modality), on two benchmarks.

Standing decisions: shallow readout = Linear(d, d/2) -> GELU -> Linear(d/2, 1), never "linear
layer"; main figures draw full-budget arms only; series = frozen SSL / SSL fine-tuned / from
scratch; frozen random in the supplement; no plateau claim, d1024 excluded; three main figures
(methodology 09-14); the early-stopped arm appears nowhere (09-23); every 5mC item renders from
the corrected store, report_v2/ keeps the old-store render, revert = one commit (09-28); every
persistent result comes from committed code run as a gwf target (CLAUDE.md rule 8).

Arms: frozen = finetune_frozen_full_cpgv3 / m6a_frozen_full; stable = finetune_stable_joint_cpgv3
/ m6a_stable_joint (end-to-end, head 3e-3, encoder 3e-5, warmup 0.3, no early stop, 60 passes).

## Where things are

- Figures and tables: rendered 2026-09-29 by `gwf run report` (log row 09-28). Eleven items, fresh
  MANIFEST (records a dirty tree; `gwf run -f report` after the next commit). Fig 2 panel d range
  is data-driven. report/ holds registered items, the manifest and the Fig 1 schematic only.
- NUMBERS TO QUOTE: report/results_numbers/*.csv, written by report/results_numbers/make.py
  (one linear script, definitions in its docstring; methodology 09-29): levels and lifts as the
  mean over the replicates of a cell, one column per train size; sign counts per width and in
  total; width rise; label efficiency; runs above the floor; anchors. Never quote a number from
  memory or from docs/methods_facts.md. .gitignore ignores *.csv, *.svg, *.png: tracking them
  is an open git decision.
- Manuscript: Introduction, Results, Methods, Discussion drafted; Abstract and supplement text
  missing. EVERY 5mC NUMBER IN THE TEXT IS AN OLD-STORE VALUE. Priorities per draft:
  docs/manuscript_todo.md (untracked, rewritten on every pasted draft).
- Open decisions: store for the hand-in (Wed 10-01); linear baseline in or out; interim ssl_64
  number in the Discussion; S4 stays on old-store probe data or is reprobed.
- Backlog: docs/todo.md. Plans: ~/.claude/plans/read-the-plan-at-zippy-frog.md (sections 9 to 11),
  ~/.claude/plans/provenance-hardening.md (Phase A this week, Phase B after the hand-in; figure
  aggregates become in-memory, stats.json goes).

## Numbers the manuscript rests on (val3; corrected store, ssl_58 encoders)

Sources: report/results_numbers/*.csv, report/endpoints/st1_endpoints.csv. Old-store values: report_v2/.
Values below are a snapshot for orientation; the csv files are the authority.

5mC, d768 at 1k / 5k / 10k / 100k / 8M: SSL fine-tuned 0.814 / 0.834 / 0.839 / 0.878 / 0.905;
frozen SSL 0.808 / 0.827 / 0.830 / 0.860 / 0.884; from scratch 0.688 at 1k, 0.756 at 10k, 0.897
at 8M, flat in width at 1k (0.679 to 0.690). Paired lifts vs from scratch, d768: fine-tuned
+0.127 / +0.090 / +0.083 / +0.054 / +0.008, frozen +0.120 / +0.083 / +0.074 / +0.037 / -0.013.
Positive pairs of 60: fine-tuned vs from scratch 58 (d128 at 1k 3/5); frozen vs from scratch 48
(d256 to d768 42/42 up to 100k, 0/3 at 8M; d128 6/15); fine-tuned vs frozen 57 (17/20 at 1k,
every pair from 5k); frozen SSL vs frozen random 59, at 1k +0.021 / +0.071 / +0.115 / +0.137.
Rise over width (d768 minus d128) at 1k / 5k / 10k: fine-tuned +0.118 / +0.042 / +0.027, frozen
+0.123 / +0.088 / +0.077. Label efficiency at d768 (log-linear, between 10k and 100k, the 100k
rung a single run): fine-tuned 73x, frozen 58x. Floor 0.6233 at position 18.
Two-benchmark total, fine-tuned vs from scratch: 114/120.

m6A (Fig 3, unchanged): 1k levels frozen SSL 0.775 / 0.906 / 0.918 / 0.906, SSL fine-tuned 0.908
/ 0.926 / 0.926 / 0.910, from scratch 0.856 / 0.890 / 0.902 / 0.897; fine-tuned vs from scratch
56/60; frozen SSL vs from scratch 14/15 at 1k for d256 to d768, d128 below the floor (the
earlier "frozen below end-to-end 120/120" was counted against the early-stopped arm and does
not hold on the stable arm: take the count from report/results_numbers); floor 0.8643 AUPR, reference CNN 0.9654, 21 percent suspect positives;
d512 at 100k from scratch 0.911 = accuracy-selection artifact (log row 09-11).
NOT FINAL (09-29, analysis/m6a_prob_saturation, log row filled): these m6A levels are ranked by
a float32 prob column that ties at 1.0 from logit 16.64. Ranked by logit: SSL fine-tuned at 1k
0.908 / 0.929 / 0.933 / 0.938 (monotone in width), fine-tuned vs from scratch 60/60, the 0.911
cell 0.950 (0.040 of its deficit was ties, 0.007 the memorised checkpoint); from scratch and
frozen unchanged to 0.002; 29 of 240 dumps move by more than 0.001. Decided 09-29: pred_collect
ranks by logit (code in place, methodology 09-29); the re-collect and the re-render of Fig 3, ST1
and results_numbers are pending (log row 09-29). 5mC is not affected.
m6A store, strand views: correctly built, four tests pass (log row 09-29, indexing_bug_v3 s.12).
S5 (strand views, both benchmarks): rendered 09-29, report/supplement/strand_views.

Other anchors: probe AUROC (S4, old-store windows) 0.718 / 0.750 / 0.780 / 0.791 vs random
encoder 0.659 to 0.716; selected d768 checkpoint step 3.52M = 474 GPU-hours; fine-tune wall
times frozen 4 to 13 min on one L40S up to 100k, 8M on one H200 15 to 85 min; masking 0.15
centres, span 10, about 80 percent masked, median run 20.

## What changed against the old store (negative_results 09-29)

- d128: the frozen readout does not beat from scratch at any rung; its old lift was the
  from-scratch arm's handicap of learning two conventions at once.
- Floor 0.571 -> 0.623: on v2 the signal of position 18 was split between indices 18 and 13.
- Everything else strengthened: levels +0.08 to +0.10 at 1k, lifts larger, label efficiency
  about three times larger.

## Strand views (docs/indexing_bug_v3.md)

Three defects, all order errors, fixed as new code beside the old (scripts/*_v3.py;
tests/test_strand_views.py 8 passed, 5 strict xfails on the old writers): the CpG writer reversed
already-reversed kinetics; bam_to_zarr kept aligned reads' reverse-complemented sequence beside
native-order tags; the SSL writer sliced reverse kinetics at unmirrored coordinates. Stores:
cpg_{pos,neg}_v3.memmap (same rows, order, split as v2), yoran_v3.zarr, yoran_raw_v3.memmap
(11,768 shards). ssl_58 was pretrained on the defective corpus (6,605 shards of a truncated
build); that stays in the encoders and is a stated limitation. ssl_64 = the ssl_58 recipe on the
corrected corpus, one H200 node per width: d768 running since 09-23 (interim 3.9M checkpoint:
logistic readout 0.815 vs ssl_58 0.801 at 1k on v3, 14/14 chunks, a diagnostic, not a manuscript
number); d512 / d256 / d128 queued behind the maintenance of 10-01 12:00 to 16:00. The m6A
store was examined 09-29 and is correctly built. The SSL family comparison (docs/ssl_lineage.md) ran on the defective stores: the
rejected families failed by collapse, the ranking inside the autoencoder family is not claimed;
their checkpoints are archived and can be reprobed on the corrected windows.

## Incident 09-29 (methodology entry)
`gwf run -f report` forced the whole DAG; 543 jobs submitted, 3 ran, none wrote to a store (inode
times, slurm accounting, byte-identical anchor rerun). gwf's tracked-jobs file was reset for the 542
cancelled or failed entries (backup beside it). Rule: `-f` only with `-n`, dry-run first. Open: make
the stores read-only and fingerprint the ssl_64 corpus before the queued runs start.

## Compute
GenomeDK: 2 x 4 H200 (`gpu-h200`, contended), one node of 8 L40S (`gpu-short`, 2 h cap). The
evaluation targets are hard-coded to gpu-h200 with an 8 h request (templates.ft_evaluate); one
takes about 1:40 on an H200. faststorage compresses: verify outputs by content.

## Report DAG
collectors (group analysis) -> anchors (`anchor_<name>`, gwf targets since 09-28; four older
anchors are still by-hand runs) -> renderers (group report, registry
scripts/utils/report_items.py) -> `report` (MANIFEST.json). Standing pair
`gwf run report collect_all`. Audit of 09-28: the chain is traceable to the BAMs through gwf
targets for stores, fine-tunes and collectors; gaps are the by-hand anchors, derived numbers
from a scratchpad script, and the pretraining record (plan provenance-hardening.md).

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants collapsed; docs/ssl_lineage.md |
| Fine-tuning the pretrained encoder beats from scratch, 58/60 on 5mC, 56/60 on m6A | stable arms | corrected store for 5mC |
| Frozen readout beats from scratch up to 100k for d256 to d768 (42/42), trails at 8M; fails at d128 | finetune_frozen_full_cpgv3 | negative_results 09-29 |
| Lift grows with width the fewer the labels | Fig 2c | d128 has 4 layers; selection at 2.65 to 86 epochs |
| From scratch is flat in width at 1k and close to a linear model at <= 10k | analysis/5mc_raw_logistic (v2) | not yet in the manuscript |
| Reverse-strand indexing defects in both stores, fixed | docs/indexing_bug_v3.md | found through the readout PCA |
| m6A: frozen readout below end-to-end in every cell | m6a_frozen_full | 17 of 32 positions padded, signal on one position |
