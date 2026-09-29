# To do

Only open tasks. A finished task is deleted here and its outcome recorded in the experiment log,
methodology or negative results. Per-draft manuscript items: docs/manuscript_todo.md (untracked).
Plans: ~/.claude/plans/read-the-plan-at-zippy-frog.md (manuscript), ~/.claude/plans/provenance-hardening.md.

## Before the hand-in (Fri 2026-10-09; content-complete Fri 10-02)

- Store decision at the supervisor meeting Wed 10-01: the corrected-store render (current report/)
  or report_v2/. No Results retype before it.
- Manuscript writing and revision: docs/manuscript_todo.md.
- Anchors as gwf targets (m6a_ipd_floor, m6a_pilot_vs_floor, m6a_label_noise, 5mc_ipd_floor for S4),
  manifest check in tests/test_report_registry.py, loaded SSL checkpoint logged per run. Plan A2 to A4.
- S2: frozen SSL minus frozen random on both benchmarks (report/supplement/frozen_random).
- m6A store, strand views: check written and registered 09-29 (analysis/m6a_strand_view_alignment,
  tests/test_m6a_strand_views.py); run `analysis_m6a_strand_view_alignment_plot` after the commit,
  then fill the log row and indexing_bug_v3 sections 8 and 12. Gates the two items below.
- m6A endpoint ranked by a float32 prob column that ties at 1.0 (pipeline defect 9): run
  `analysis_m6a_prob_saturation_plot`, then decide whether pred_collect ranks by logit and Fig 3,
  ST1 and the m6A numbers are re-rendered. Log row 09-29 pending.
- m6A re-scoring under AUROC selection and replicates at 100k (decided 09-29, on hold): scope to be
  set again once the saturation result is in, since the hollow cell is mostly the ties.
- report/ cleanup, the git part: `git rm report/evaluation_contract/evaluation_contract.md` (old name of ST4);
  decide whether the renders and csv files under report/ are tracked (.gitignore ignores *.svg, *.png, *.csv);
  .gitignore lines 248 and 249 name two files that no longer exist.
- After the next commit: `gwf run report collect_all` (the manifest records a dirty tree; INDEX.md stale).
- Consistency pass Thu to Fri: every number in the text against the numbers sheet.
- ssl_64 (corrected corpus): d768 running, d512 / d256 / d128 queued behind the 10-01 maintenance.
  Enters the manuscript only if an encoder and its frozen arm land by 10-05. Log row 09-22 pending.

## After the hand-in

- Provenance Phase B: the quoted by-hand analyses as targets; figure scripts without stats.json
  (aggregates in memory); ssl_58 probe histories and slurm logs tracked; store row counts checked
  against the zarrs; stale legacy targets retired.
- Experiment log: 44 rows still pending, most from March to May (the SSL lineage behind the Setup
  paragraph; numbers exist in docs/ssl_lineage.md and the archived slurm logs).
- For the defense (10-22): reprobe the archived checkpoints of the rejected SSL families on the
  corrected windows; ssl_64 fine-tune arms (Phase 4); readout diagnostics rerun on the selected
  ssl_64 checkpoints.
- By-view metric in the prediction collector, so the view split can be a registered supplement item
  (today it lives in analysis/5mc_cpgv3_by_view, rep 0, frozen arm only).
- yoran_raw_v3.memmap: full-store check_v3.py (shard_00000 passed).
- Forward-view probe: random-init control rerun and a lower C grid. Completeness only.

## Pipeline defects (code fixes after the hand-in)

Evidence: docs/methods_facts.md sections 7, 9, 15; analysis/ssl_input_view; docs/indexing_bug_v3.md.

1. All-padding crops: 10.5 percent of pretraining crops carry no loss. Crop inside the real length.
2. Padding invisible as an input: the flag is unused in the embedding and padded tokens are stored
   as A. Pad token or mask channel; m6A recomputed as full 32-base windows.
3. No mask indicator: masked kinetics equal the channel mean. Mask channel or learned embedding.
4. Masking rate never varied (0.15 centres, span 10, about 80 percent masked). Sweep at one width.
5. Frozen readout trains with the encoder in train mode (dropout active). encoder.eval(), cheap rerun.
6. Checkpoint rule is val2 accuracy: 0.001 to 0.010 AUROC at 1k, and the Fig 3 hollow cell
   (log row 2026-09-11). Select on val2 AUROC; the siblings are saved.
7. scripts/ft_eval.py `--limit` help says per class; it is the total. Docstring.
8. Reverse-strand indexing (CpG writer, SSL writer, bam_to_zarr): fixed as v3 writers beside the old
   ones. Still open: the old writers and the two tests that assert their definition
   (test_zarr_to_methyl_memmap_v2.py:275, test_cpg_pipeline_fidelity.py:431) are in the tree; the
   zarrs of the other aligned BAMs (ob007, da1) are not rebuilt.
9. Ranking metrics computed on a float32 sigmoid: scripts/predict.py:147 stores prob as float32
   (1.0 exactly from logit 16.64), scripts/pred_collect.py:62 ranks by it; finetune.py:166 and
   ft_eval.py:164 hand logits to torchmetrics, which applies the same sigmoid. Rank by the logit.
   Evidence: analysis/m6a_prob_saturation (pending). 5mC dumps carry no saturated row.

## Parked experiments

- From scratch with its own encoder rate (3e-4, no early stop), 1k to 100k: about 32 H200-hours
  per benchmark. Buys the 100k from-scratch level and a measured crossover.
- Site-level aggregation on 5mC (public human set, pbmm2, full-val3 inference).
- Confirmed-label-subset bracket on m6A (needs the rep-aware fix of two analysis scripts).
- Dual-strand input (implemented as four kinetics channels, untested; the fwdrev stores were never
  built, log row 2026-09-01 pending).
- Design audit, in the order they could change a conclusion: pad token or mask channel;
  fixed-epoch checkpoints across widths; masking-rate sweep; AUROC-selected checkpoints;
  frozen arm at 60 passes with encoder.eval().
