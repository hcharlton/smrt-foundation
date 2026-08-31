# Research Status

*Last updated: 2026-08-28 (session end; tree clean at a2a9836, queue empty)*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce, on
BOTH downstream benchmarks; the lift decays as labels grow. Both benchmark
grids are COMPLETE, analyzed, robustness-checked, figured, and committed.
Remaining work is report writing plus optional extras.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`), L40S (`gpu-short` = gn-1001, 2h
cap, schedules immediately; `gpu-l40s` deep-queued). faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.

## Workflow: 116-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`09_post_lown.tsv` = baseline;
  `gwf status | awk '{print $2"\t"$3}' | sort`).
- Submit BY NAME: 13 stale Gefion-era data targets are shouldrun, and
  `gwf run` pulls dependency closures. fteval_m6a_pilot_2_2 is registered
  but unrun (balanced metrics, barred from m6A tables; harmless).

## CpG benchmark - COMPLETE

24 combos (2 inits x 4 archs x {10k, 100k, 8M}). Held-out val3 (fteval)
confirms val2 within <= 0.003: n=10k AUROC lifts d128 +0.079, d256 +0.050,
d512 +0.102, d768 +0.081; n=100k +0.022..+0.046; n=8M +0.002..+0.004.
Figures: report/auroc_scaling (val2 curves + val3 diamonds),
report/model_size_scaling, report/confidence_histogram. Log row 2026-08-25.

## m6A benchmark - COMPLETE

Data: fiber-split conversions, full-scan audits 0 mismatches; refscores
sidecars; t95 = 0.6274; ~21% suspect positives (split-invariant), ~0.5%
suspect negatives. Exact val3 anchors: floor 0.8643 AUPR / 0.9843 AUROC;
reference CNN 0.9654 / 0.9946. Pre-registration (methodology.md
2026-08-27): AUPR at natural prevalence on FULL val3; one table = one row
set and one prevalence; balanced numbers never mixed in (see also the
2026-08-28 methodology entry: AUPR is conditional, not biased).

Pilot m6a_pilot_2_2 (d768_L8, both inits, n {1k, 5k, 10k, 100k, 8M}; 1k/5k
recorded as a post-hoc extension). Val3 AUPR random -> ssl:
1k 0.8486 -> 0.9059 (+0.0573; random BELOW the floor, ssl +4.2pp above),
5k +0.0146, 10k +0.0069, 100k +0.0015, 8M 0.9735 -> 0.9780 (+0.0044).
At 8M random MATCHES the fibertools production CNN on both label brackets;
ssl EXCEEDS it on both (confirmed 0.9869 vs 0.9831).

Robustness (all committed, log rows 2026-08-28):
- Confirmed-subset bracket: gap sign/ordering hold at every n -> decision
  rule PASSES, no distilled-label escalation (report/m6a_confirmed_bracket).
- Mechanism check: both inits fit the disputed labels equally (suspect
  positives scored ~0.9 by both), so the disputed rows are common-mode in
  the SSL-random gap; they DO carry the raw-label lead over their CNN
  (+0.8-1.3pp raw collapses to +0.04-0.4pp confirmed). The bracket is
  load-bearing. Limit: cannot see errors shared by labels and their CNN.
- Reference CNN on the train subsets (report/m6a_reference_trainsets):
  subsets >= 10k are representative (AUROC 0.9944-0.9947 = full-val3
  0.9946); the 1k draw is slightly HARD (0.9870), so the ssl@1k advantage
  was not a fluky easy subset. AUPR panel is balanced-prevalence, labeled.

Figures (final): report/m6a_pilot_vs_floor, m6a_pilot_gap,
m6a_confirmed_bracket, m6a_reference_trainsets, m6a_reference_line,
m6a_label_noise, m6a_reference_scores_dist, m6a_center_class_density.
Phrasing rule for all m6A claims: "shipped-label benchmark", never m6A
ground truth; labels are partly IPD-circular.

## To do (next session)

1. Report writing. Ready to cite: the two scaling stories (CpG log row
   2026-08-25, m6A rows 2026-08-27/28), floor/reference framing, bracket
   robustness, AUPR metric defense (methodology 2026-08-28), figures above.
2. Optional extras, only if the report needs them: cross-cell eval of pilot
   checkpoints on m6a_2_2_cell2 (command in docs/fiberseq_m6a_dataset.md);
   multi-arch m6A grid (config-only extension); seed repeats for the 1k
   point (single-run, fiber-clustered subset - the known weak spot if a
   reviewer presses on variance).
3. Relaunch the gdk SSL long run when ready (raise walltime in its config
   first; resumes from checkpoints/latest).
4. Cleanup, all safe now: data/tmp/fibertoolsMLTrain.tar.gz + npz dir +
   Revio_train_npy duplicate (~45 GB, re-derivable, audits passed); retire
   or deliberately build the 13 stale data targets so group sweeps are safe;
   one full `python -m pytest tests/` for a clean record.

## Tests

.venv is the single test environment. test_zarr_to_methyl_memmap_v2 17,
test_cpg_pipeline_fidelity 18, test_ssl_shared_train 3,
test_npy_to_m6a_memmap 32, test_predict_eval 9. Details: tests/readme.md.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M |
| CpG: SSL lift +0.05-0.10 AUROC at n=10k for every arch; ~+0.003 at 8M | finetune_example grid | val3-confirmed (fteval) |
| m6A: SSL lift +0.057 AUPR at n=1k (random below floor), decaying; robust to label cleaning | m6a_pilot_2_2 | natural prevalence, full val3 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR (val3) | report/m6a_reference_line | ssl@8M exceeds their CNN on both brackets |
| m6A label noise: ~21% suspect positives at t95; both inits FIT them | report/m6a_label_noise + bracket mechanism check | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: methodology.md 2026-08-27;
AUPR conditionality: 2026-08-28.
