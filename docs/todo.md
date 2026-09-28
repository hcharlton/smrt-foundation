# To do

Only uncompleted tasks live here. When a task is done it is deleted from this
file and its outcome is recorded where it belongs (docs/experiment_log.md,
docs/methodology.md, docs/negative_results.md); status.md points here and
carries no to-do list of its own. Each item: what, why (one line), evidence.
Claude's implementation plan for the manuscript work packages is
~/.claude/plans/read-the-plan-at-zippy-frog.md (not a docs file).

## Manuscript (hand-in Fri 2026-10-09; the figure freeze passed with the ssl_58 figures; scope decision 09-23/28 in status.md; checklist in plan section 9)

- Results, Discussion, Introduction, Abstract, supplement pages: user writes;
  the sentence-level review of the 09-15 draft is in the session record, the
  numbers in report/results_numbers.md and report/methods_facts.md (untracked
  working sheets, regenerated from the stats files by scratchpad scripts).
- Methods draft corrections: the 14 items in report/methods_facts.md section
  14 (normalisation sample, masking rate, batch per size, d1024, from-scratch
  recipe, frozen budget, replicate chunks, probe partition, job durations);
  job durations are now measured: analysis/ft_walltime/stats.json (frozen 4 to
  13 min on one L40S at 1k to 100k; at 8M on one H200 frozen 15 to 32 min vs
  end-to-end 27 to 85; "under 20 minutes" separates nothing below 10k).
- Fig 1: insert report/5mc_ladder/fig1c_5mc_ladder.svg under the draw.io rows
  a and b at 100 percent, add the letter c, export PDF or SVG.
- `gwf run report` (one command, decided 09-28): pulls the corrected-store arms
  (stable at every rung, frozen at 8M), both ftevals, the collectors, the v3
  inventory, the v3 floor anchor and the ten items; MANIFEST then covers
  fig1c_5mc_ladder, fig2_5mc_lift, fig3_m6a_label_efficiency and the supplement.
  Figures land after the slowest 8M cell; log row 09-28 [pending].
- WP4 docs: experiment_log row for the Fig 3 hollow cell and the Fig 2
  widening (09-11, 09-14); methodology entries for the 09-11 framing decision
  and the 09-14 three-figure set; status.md rewrite under 150 lines.
- WP6: supplement figure S2, frozen SSL minus frozen random on both benchmarks
  (v2: 59/60 and 60/60 positive), report/supplement/frozen_random, registry item;
  the 5mC side from finetune_frozen_full_cpgv3 once collected.
- Week-3 consistency pass: every number in the text found in a stats.json or
  ST table; the three derived numbers (sign-count totals, fine-tuned minus
  frozen per replicate, m6A floor crossing) now have keys or a stated rule.
- Linear baseline: decide whether it enters the manuscript (a Results sentence
  or an ST1 row) and how the from-scratch series is described at <= 10k.
  Why: from scratch = logistic regression on the raw window there (26/52
  paired cells, within 0.011). Evidence: analysis/5mc_raw_logistic/stats.json,
  negative_results 09-17, report/slides/8_1d_ladder_vs_linear.
- Results: every number is retyped from the corrected-store stats files once the
  chain lands (not before the 10-01 supervisor meeting). Of the v2 fixes below
  only the caption wording and the m6A frozen sentence survive the retype.
  Results fixes on the v2 numbers (plan section 9): the width paragraph
  quotes 0.102 / 0.055 (neither is a Fig 2c number; the paired-lift rise is
  +0.098 / +0.040 / +0.019 fine-tuned and +0.084 / +0.059 / +0.046 frozen at
  1k / 5k / 10k, from scratch flat 0.605 to 0.609 at 1k); the m6A paragraph
  lacks the frozen sentence (below end-to-end 120/120, d128 below the floor)
  and the reversed-order note; P1's five deltas are d768's and unlabelled;
  captions Fig 1A (about 80 percent masked), 2D (rises, not monotonic), 3B/3C
  (accuracy-selection artifact, not "overtrained").
- Strand-view defects in the manuscript (RE-DECIDED 09-28, supersedes 09-23):
  every 5mC figure and table is rendered from the corrected store with the
  ssl_58 encoders (methodology 09-28); report_v2/ keeps the v2 render; the
  corpus defect (B, C) stays in the encoders and is a stated limitation. To do:
  rewrite the Methods Data sentence on reverse-strand alignment to describe
  defect A, the v3 writer and the encoder-corpus caveat; check the m6A store
  for the mirror (the strand_view_alignment offset test, as a gwf target; that
  store was never examined); ssl_64 numbers only if landed by 10-05, else
  defense material.
- Early-stopped arm out of the manuscript (decided 09-23): S3 (trajectories and
  endpoint spread only), ST1, ST4 (the selection-cost row reads the four
  manuscript arms), ST5 and the registry done 09-28; MANIFEST follows the chain.
  Left: the Methods "Frozen Readout" motivation sentences (early stop in the
  first quarter, non-monotone val AUROC) become cost and stability (user).
- Intro references: 20 verified 09-22 (plan section 9). Refs 9, 10, 11, 15 and
  17 should cite the published versions (NeurIPS 2020, NeurIPS 2020, ICML
  2020, ICLR 2024, NeurIPS 2023); ref 7 needs URL and access date; ref 2 its
  article number (10).
- Forward-view probe (analysis/5mc_forward_view_probe), low priority: rerun for
  the random-init control (the 09-17 job stopped after two of three
  representations) and extend the C grid below 0.001. Completeness only: the
  frozen random-init arm by view (0.596 vs 0.784 at 1k, forward rows) and the
  latent PCA control (0.621 vs 0.794) already show the gain is pretraining, not
  random features (docs/indexing_bug_v3.md section 9.1). About 20 min CPU:
  `OMP_NUM_THREADS=8 python analysis/5mc_forward_view_probe/collect.py`.
- Discussion: five paragraphs per plan section 10 (user writes); the
  untested-choice list (report/methods_facts.md section 15) and the pipeline
  defects below enter as limitations and future experiments.

## Pipeline defects (found 09-14/15 and 09-17; code fixes after the hand-in unless decided otherwise)

Evidence: analysis/ssl_input_view/stats.json, the 09-14 code audit
(report/methods_facts.md sections 7, 9, 15), model.py, dataset.py,
finetune.py.

1. All-padding crops: 10.5 percent of pretraining crops have no real position
   (reads' last segments are padded to 4096, NormedDataset crops uniformly),
   so no masked position and no loss. Fix: crop inside the real length or skip
   such crops. Wasted compute, not a bias.
2. Padding invisible to the encoder as an input: SmrtEmbedding.forward takes
   is_padding and never uses it; the writers store padded tokens as 0 (= A)
   although configs/data.yaml says pad_idx 4; KineticsNorm normalises padded
   kinetics too, so a padded position enters as "A with kinetics about -4.6
   sd"; only the attention key mask and the downsampled latent mask see the
   flag. Pretraining saw almost no padding; m6A windows are 17 of 32 padding.
   Fix: a pad token or the flag as an input channel; pretraining with random
   padding; m6A recomputed as full 32-base windows from the BAM.
3. No mask indicator: masked kinetics are set to the channel mean, so masked
   and real are told apart only by the exact 0 (80.0 percent of IPD values as
   seen). Fix: a mask channel or a learned mask embedding.
4. Masking rate: p_mask 0.15 with span 10 masks 0.80 of positions (median run
   20, a quarter of latents see no visible kinetics); never varied. Fix: rate
   sweep at one size.
5. Frozen readout: the encoder stays in train mode during head training
   (attention dropout 0.05, stem dropout 0.01 active). Fix: encoder.eval()
   under freeze_encoder; cheap rerun of the frozen arm.
6. Checkpoint rule = best val2 accuracy: measured cost 0.001 to 0.010 AUROC at
   1k (ST4) and the Fig 3 hollow cell (an overfit final step selected). Fix:
   select on val2 AUROC; the AUROC-selected siblings are already saved.
7. scripts/ft_eval.py `--limit` help says per class; the loader splits the
   limit over the two classes (500k per class at 1,000,000). Docstring fix.
Defects 8 to 10 are one bug family (reverse-strand indexing, third iteration):
full record with file and line for every location, the evidence, the required
changes and the acceptance test in docs/indexing_bug_v3.md. Order: 10 before
9; 8 is independent and needs no pretraining.
Fix plan (approved 2026-09-19, five gated phases, new code beside the old):
~/.claude/plans/pasted-content-id-7305-make-a-graceful-shore.md. Phase 0
(independent verification) and Phase 1 (tests/test_strand_views.py, fails
on today's writers) done 2026-09-19. Phase 2 code in place 2026-09-19 (the
three v3 writers, sibling templates, rows and keys, finetune_frozen_full_cpgv3);
Phase 2 gate PASSED 09-22 (analysis/5mc_cpgv3_by_view): frozen SSL d768 1k
0.70 -> 0.80 on the fixed store with the same encoders. Open: (a)
finetune_stable_joint_cpgv3 at every rung and the frozen 8M cells run inside
the report chain (submitted 09-28, log row [pending]); extend the by-view
script to the stable arm; (b) yoran_raw_v3.memmap
finishing (job 64519861, 36 h): rerun check_v3.py on the complete store and
fill the log row; (c) Phase 3 configs written and registered 09-22 (targets
ssl_64_size_d768_L8 / d512_L8 / d256_L8 / d128_L4; log row [pending]; methodology
09-22): submit d768 + d512 once (b) passes, then d256 + d128; stage.n_shards stays
8,197 (decided 09-22: the ssl_58 comparison is a footnote, the seed plus the
staged_shards.txt manifest pin the draw); (d) the
manuscript numbers move: frozen d768 1k 0.80; the figures for the talk / supplement are analysis/strand_view_alignment/plot.py,
5mc_cpgv3_by_view/plot.py and 5mc_latent_pca_v3/plot.py (bare, not registered);
the three readout diagnostics (analysis/5mc_pca_raw_vs_readout_ssl64,
5mc_readout_ladder, 5mc_readout_layer_sweep) ran 09-28 on the interim d768
checkpoint (step 3.9M): rerun with auto_best once the reprobe exists, and
extend the ladder to the other widths as their runs land (prediction (ii)).
NOTE: `gwf run report collect_all` now pulls the whole cpgv3 arm (the
collectors and the three figures depend on it) until that arm has landed.

8. CpG writer, second flip: scripts/zarr_to_methyl_memmap_v2.py:136-139 (and
   143-144). Every odd shard row has the kinetics of window position 31 - k
   under the base at k. Pretrained arms transfer on forward-view rows only
   (d768 1k: 0.78 to 0.79 vs 0.59 to 0.60; from scratch 0.613 / 0.612). Fix:
   use ri[rev_start:rev_end] as stored; new roots cpg_*_v3.memmap (same rows,
   same order, same split); tests test_zarr_to_methyl_memmap_v2.py:275-276
   and test_cpg_pipeline_fidelity.py:431-435 assert the wrong definition.
9. SSL writer, v1's same-index flip: scripts/zarr_to_memmap_instanceNorm.py:155.
   Fix: sequence from read_rev[start:end] reversed and complemented, kinetics
   from read_rev[r_len - end : r_len - start] unflipped.
10. bam_to_zarr ignores the mapping strand: scripts/bam_to_zarr.py:51-52 (same
   in bam_to_labeled_memmap.py:69-72). Every unlabelled BAM is coordinate-
   sorted with about half the reads reverse-mapped (VERIFIED: forward-mapped
   reads have correspondence in the even view 0.933 / odd 0.008, reverse-mapped
   0.003 / 0.968). Fix: get_forward_sequence() / get_forward_qualities(), skip
   secondary and supplementary records; rebuild the zarrs of the aligned BAMs.

## Parked experiments (after this manuscript version)

- WP5 (cut 09-28 for the hand-in): rep-aware fix of analysis/m6a_confirmed_bracket
  and m6a_reference_trainsets, then the confirmed-label-subset bracket (C10).

- From-scratch arm with its own encoder LR: rungs 1k to 100k, the early-stopped
  config minus the stop (encoder 3e-4, patience 0, 60 epochs, 100k on
  gpu-h200 4 h): 52 gpu-short + 4 x 4 h H200 per benchmark, about 32
  H200-hours. Buys the 100k from-scratch level (+0.02) and a measured
  crossover; 8M cells exist at 3e-4 in the early-stopped arm.
- Empirical site-level aggregation on 5mC (PacBio public set, human): pbmm2 on
  the val3 reads, full-val3 inference for 2 to 3 models (about 43M windows,
  1 to 2 H200-h each), group by site. The theory version is a diagnostic in
  analysis/5mc_aggregation_theory (dropped from the manuscript 09-11).
- From the design audit (report/methods_facts.md section 15), in the order
  they could change a conclusion: pad token or mask channel as input (with
  m6A on full 32-base windows); fixed-epoch checkpoints across sizes (the
  probe argmax selected 2.65 to 86 epochs); masking-rate sweep; re-scoring
  the AUROC-selected checkpoints; dual-strand input (implemented as
  n_continuous 4, untested); frozen arm at 60 passes and with encoder.eval().
