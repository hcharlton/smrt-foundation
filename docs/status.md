# Research Status

*Last updated: 2026-09-07 (manuscript plan agreed; report/ figure set built; m6A replicate endpoint landed interim)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) is now a TARGETED MANUSCRIPT, not
the 30-page progress report. Headline: a frozen kinetics foundation model
(ssl_58 autoencoder) plus a small readout matches or beats end-to-end
supervised training of the same architecture up to ~10^4 labelled windows,
with the lift growing with model width the fewer the labels (SimCLRv2's
principle, reproduced in a new modality), on two benchmarks. Plan file:
`~/.claude/plans/it-s-time-to-write-partitioned-wilkes.md` (claims ledger,
figure set, writing order, calendar; figure freeze Fri 09-26).

Decisions 09-07: no linear-head arm (the frozen head is the 2-layer MLP
Linear(d, d/2) -> GELU -> Linear(d/2, 1); write "shallow readout on frozen
features", never "one linear layer"); random-init end-to-end = the
from-scratch baseline in main figures; ssl-init joint FT, the d128 negative
transfer and the early-stop lottery go to the supplement; m6A stays in the
main text and waits for its frozen dumps; no new cluster arms.

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (gn-1001, 2h cap,
immediate), `gpu-l40s` deep-queued. faststorage compresses transparently:
verify outputs by content, never by jobinfo write counters.

## Directory rename (09-07, uncommitted)

`report/` -> `analysis/` (all diagnostics and their outputs); a NEW `report/`
holds only manuscript figures, one bare `plot.py` per folder (no argparse,
constants at top, png 300 ppi + svg + stats.json beside the script):

| folder | manuscript | inputs |
|---|---|---|
| report/5mc_label_efficiency | Fig 2: AUROC vs n per arch (frozen SSL / frozen random / from scratch), paired lifts, label-efficiency multiplier | ft_metrics.parquet, analysis/5mc_ipd_floor |
| report/capacity_scaling | Fig 3: AUROC vs width at 1k and 5k; val1 probe AUROC vs width incl. d1024 | ft_metrics.parquet, ssl_58 probe_history_val1.csv |
| report/m6a_label_efficiency | Fig 4: m6A twin of Fig 2 (natural-prevalence AUPR, floor + reference CNN) | pred_metrics.parquet, analysis/m6a_ipd_floor, analysis/m6a_pilot_vs_floor |
| report/readout_stability | Fig 5: n=1k trajectories all reps, feature drift, endpoint sd frozen vs fine-tuned | results.csv, analysis/5mc_finetune_feature_drift, ft_metrics |
| report/tables | ST1 every cell, mean +- sd, paired lift, sign count | ft_metrics + pred_metrics |

Palette (CVD-checked): frozen SSL #eb6834, frozen random #8a8984, from
scratch #4a3aa7, SSL fine-tuned #2a78d6 (Fig 5 only), archs = blue ramp.
Rename fallout FIXED 09-07 (same session): every self-reference under
analysis/ (py, md, sh, yaml, stats json), `.gitignore`, `plot.sh`, comments in
templates.py / workflow.py, docs/adding_experiments.md (Plots section now
describes both trees) and docs/fiberseq_m6a_dataset.md point at analysis/.
Historical rows in experiment_log / methodology / negative_results keep the
old paths on purpose. README.md lines 53 and 60 still say report/ (not
edited: README is user-owned).

## Workflow: gwf DAG (2501 targets), data/ssl/finetune/analysis

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/` (`gwf status | awk '{print $2"\t"$3}' | sort`).
- `bash status.sh [group]`; grid group `recipe_grid`. Submit BY NAME, terminal
  targets only. MAX_SLURM_DEPS = 1000 (per-arch collect shards + merge).
- `analysis:` knobs `natural_val3`, `replicate_preds`, `preds`, `fteval`,
  `collect`; `recipe_axes:` grids via `scripts/utils/recipe_grid.py`;
  `train_top_blocks: k`.
- `ft_collect` -> `data/02_analysis/ft_metrics.parquet` (504 rows).
  `pred_collect` (`scripts/pred_collect.py`, untracked) ->
  `data/02_analysis/pred_metrics.parquet`, built 09-07 09:38: m6a_grid_2_2
  112 natural dumps (reps 0-4), CpG dumps natural=false, NO m6a_frozen_full.

## Numbers the manuscript rests on (val3 endpoints, replicated)

5mC (Fig 2/3, stats.json reproduce these): frozen SSL vs from scratch, d768:
0.707 vs 0.590 (1k), 0.746 vs 0.639 (5k), 0.754 vs 0.675 (10k); from scratch
overtakes at 100k (0.806 vs 0.798). Label-efficiency multiplier (frozen SSL
at 1k = from scratch at): 2.0x / 3.9x / 14.5x / 17.5x (d128..d768); vs
frozen random 5.4x / 15x / 27x / 37x. Paired frozen lift 59/60 positive,
1k: +0.036 / +0.060 / +0.103 / +0.111; persists at 8M (+0.035..+0.061 =
feature quality, never label efficiency). Probe AUROC at auto_best vs width
0.718 / 0.750 / 0.780 / 0.791 / 0.784 (d1024 no better than d768).
Floors: 5mC 0.5708 AUROC (idx 18); m6A 0.8643 AUPR; m6A reference CNN 0.9654.

m6A INTERIM (log row 09-07): the rep-0 "every from-scratch cell below the
floor at 1k" does NOT replicate. Rep 0 (chunk offset 0) is the only draw
below the floor, for every arch and both inits (common-mode hard chunk);
reps 1-4: from scratch 0.89-0.92, ssl 0.91-0.95. Replicated 1k means: from
scratch 0.880-0.891, ssl 0.910-0.933; paired lift +0.027 / +0.034 / +0.044
(2 pairs) / +0.042, 17/17 positive. Manuscript wording: "SSL above the floor
on every draw; from scratch below it on the hardest draw"; lift +0.03..+0.04.

## In flight

Recipe grid 598/1600 on 09-07 morning (collect shards submitted); preds:
m6a_frozen_full 0/120, m6a_grid_2_2 reps 72/80 (d512 1k reps 2-4 missing),
5mC frozen 4/40. `bash status.sh recipe_grid` / `bash status.sh analysis`.
When the m6A frozen dumps land: rerun `pred_collect`, then
`python report/m6a_label_efficiency/plot.py` fills the frozen series and
panels b/c; decision point (plan section 1): if frozen SSL on m6A does not
clear the floor at 1k, Fig 4 shows the joint grid instead, stated as such.
Still crashing on replicate leaves: analysis/m6a_confirmed_bracket/plot.py:37,
analysis/m6a_reference_trainsets/plot.py:49 (regex fix per plan 3b).

## To do (next session)

1. Commit: analysis/ rename + path fix, report/ (5 folders), docs,
   pred_collect.py + its test (user runs git); README lines 53 / 60.
2. Week 1 of the calendar: captions + claims ledger reconciled against the
   report/*/stats.json; Results 1-3 and 6 drafted; Methods skeleton from
   analysis/report_v1.md. Reads-per-chunk count (plan 3c: ~176 rows per
   read -> ~3 molecules per class at n=1k) as a small bare script.
3. m6A landing per above; methodology entry 2026-09-07 for pred_collect;
   fill the m6a_grid_2_2 retrofit and m6a_frozen_full endpoint rows.
4. Later: recipe grid winner -> joint arm (supplement / future work); fwdrev
   builds; gdk SSL relaunch; data/tmp cleanup; 13 stale data targets.

## Tests

.venv is the single test environment. 2026-09-04: 327 passed, 12 skipped.
No code under test changed 09-07 (figure scripts only).

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: SSL lift capacity-ordered at n=1k, replicated (39/39 non-d128 positive; d128 negative 4/5) | finetune_example | early-stopped, oscillating joint recipe |
| CpG: within-cell spread = early-stopping lottery (survival r +0.86) | 5mc_val2_val3_tracking | motivates frozen-full + the recipe grid |
| CpG: frozen readout = low-n anchor: d128 lift +0.04..+0.06, spread halved, beats from scratch up to 10k, trails at 100k / 8M | finetune_frozen_full | 59/60 paired lifts positive |
| m6A: SSL lift positive in every replicated pair; rep-0 below-floor cells were one hard draw | m6a_grid_2_2 + replicate dumps | +0.03..+0.04 AUPR at 1k |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: partitions 08-24/25; m6A contract 08-27; AUPR 08-28;
frozen attribution + endpoints 08-31; replicates 09-01; frozen + grid 09-04.
