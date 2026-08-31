# Research Status

*Last updated: 2026-08-28*

## Objective

Part A report. Hand-in 2026-10-09, defense 2026-10-22. Headline: SSL
pretraining (ssl_58 autoencoder) buys its lift where labels are scarce, on
BOTH downstream benchmarks; the lift decays as labels grow. Both benchmark
grids are now COMPLETE and analyzed - remaining work is report writing,
robustness polish, and optional extras.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`), L40S (`gpu-short` = gn-1001, 2h
cap, schedules immediately; `gpu-l40s` deep-queued). faststorage compresses
transparently: verify outputs by content, never by jobinfo write counters.
Queue is EMPTY as of this update.

## Workflow: 116-target gwf DAG, groups data / ssl / finetune / analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`09_post_lown.tsv` = current baseline;
  `gwf status | awk '{print $2"\t"$3}' | sort`).
- Submit BY NAME: 13 stale Gefion-era data targets are shouldrun, and
  `gwf run` pulls dependency closures (useful deliberately, dangerous in
  group sweeps). fteval_m6a_pilot_2_2 is registered but unrun (balanced
  metrics, excluded from m6A tables by pre-registration; harmless).

## CpG benchmark - COMPLETE (grid + analysis, 2026-08-28)

24 combos (2 inits x 4 archs x {10k, 100k, 8M}). Held-out val3 (fteval)
confirms val2 within <= 0.003: n=10k AUROC lifts d128 +0.079, d256 +0.050,
d512 +0.102, d768 +0.081; n=100k +0.022..+0.046; n=8M +0.002..+0.004
(0.891-0.897). Figures on real outputs: report/auroc_scaling (val2 curves +
val3 diamonds), report/model_size_scaling, report/confidence_histogram.
Log row 2026-08-25 has full numbers.

## m6A benchmark - COMPLETE (pilot + extension + robustness, 2026-08-28)

Data: fiber-split conversions, full-scan audits 0 mismatches; refscores
sidecars; t95 = 0.6274; label noise ~21% suspect positives (split-invariant),
~0.5% suspect negatives. Anchors exact per split: val3 floor 0.8643 AUPR /
0.9843 AUROC; reference CNN 0.9654 / 0.9946. Metric pre-registration
(methodology.md 2026-08-27): AUPR at natural prevalence on FULL val3;
brackets never mixed.

Pilot m6a_pilot_2_2 (d768_L8, both inits, n {1k, 5k, 10k, 100k, 8M}; 1k/5k
added post-hoc 2026-08-28, recorded as such). Val3 AUPR random -> ssl:
1k 0.8486 -> 0.9059 (+0.0573; random is BELOW the floor, ssl +4.2pp above),
5k +0.0146, 10k +0.0069, 100k +0.0015, 8M 0.9735 -> 0.9780 (+0.0044).
At 8M random MATCHES the fibertools production CNN on both label brackets
and ssl EXCEEDS it on both (confirmed bracket 0.9869 vs their 0.9831).
Confirmed-subset robustness: gap sign/ordering hold at every n -> decision
rule PASSES, no distilled-label escalation. Caveats live in the log rows
(single runs, n=1k single eval point + ~10-fiber subsets, labels partly
IPD-circular; phrasing: "shipped-label benchmark", never m6A ground truth).

Figures (all rendered on final data): report/m6a_pilot_vs_floor,
report/m6a_pilot_gap, report/m6a_confirmed_bracket, report/m6a_reference_line,
report/m6a_label_noise, report/m6a_reference_scores_dist,
report/m6a_center_class_density.

## To do

1. USER GIT: commit the 2026-08-28 batch - m6a_pilot_2_2/config.yaml
   (1k/5k), report/{m6a_pilot_gap, m6a_confirmed_bracket,
   m6a_center_class_density} (new), report/auroc_scaling/plot.py (Int64 fix)
   + regenerated outputs across report/, docs/ (log, methodology, status,
   fiberseq doc).
2. Report writing: the two scaling stories + floor/reference framing +
   bracket robustness are ready to cite from the log rows and figures.
3. Optional extras: cross-cell eval of pilot checkpoints on m6a_2_2_cell2
   (command in docs/fiberseq_m6a_dataset.md); multi-arch m6A grid (next
   plan, config-only) if the report needs the capacity axis; seed repeats
   for the 1k point if a reviewer will ask about single-run variance.
4. Relaunch the gdk SSL long run when ready (raise walltime in its config).
5. Cleanup now safe: data/tmp tarball + npz + Revio_train_npy duplicate
   (~45 GB); retire or build the 13 stale data targets; one full
   `python -m pytest tests/` for a clean record.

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
| m6A label noise: ~21% suspect positives at t95, split-invariant | report/m6a_label_noise | 79% confirmable = ceiling |

Partition facts and probe-CSV basis: methodology.md 2026-08-24/25. m6A
conversion contract + metric pre-registration: methodology.md 2026-08-27.
