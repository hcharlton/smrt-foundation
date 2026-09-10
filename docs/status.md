# Research Status
*Last updated: 2026-09-10 (report DAG phase 2 done: gwf group `report`, one `report` target + MANIFEST.json, gate additions only; stable arms LANDED per the rebuilt parquets, not yet analysed)*

## Objective

Part A hand-in 2026-10-09 (defense 10-22) = a TARGETED MANUSCRIPT. Headline: a frozen kinetics foundation model
(ssl_58 autoencoder) plus a small readout matches or beats end-to-end
supervised training of the same architecture up to ~10^4 labelled windows,
with the lift growing with model width the fewer the labels (SimCLRv2's
principle, reproduced in a new modality), on two benchmarks. Plan file:
`~/.claude/plans/it-s-time-to-write-partitioned-wilkes.md` (claims ledger,
figure set, writing order, calendar; figure freeze Fri 09-26).

Decisions 09-07: no linear-head arm (frozen head = Linear(d, d/2) -> GELU ->
Linear(d/2, 1); say "shallow readout", never "one linear layer"); random-init
end-to-end = from-scratch baseline; ssl-init joint FT to the supplement (under
review, see the m6A decision); m6A in the main text.

## Compute

GenomeDK: 2 x 4 H200 (`gpu-h200`); L40S `gpu-short` (2h cap). faststorage compresses: verify outputs by content.

## Directory split (09-07, committed e71617d / a600831)

`analysis/` = diagnostics; `report/` = manuscript figures only, one bare
script per folder (constants at top, no argparse, png 300 ppi + svg +
stats.json beside it): 5mc_label_efficiency (Fig 2), capacity_scaling (Fig 3),
m6a_label_efficiency (Fig 4), readout_stability (Fig 5), endpoints (ST1),
pretraining_runs (ST2), datasets (ST3), evaluation_contract (ST4), recipes
(ST5). Since 09-09 NO script under report/ reads a run dir, checkpoint, BAM or
shard, and no table reads another table's csv: inputs are the parquets under
data/02_analysis/, the analysis/ anchor stats.json files, configs and schema
files. Palette (CVD-checked): frozen SSL #eb6834, frozen random #8a8984, from
scratch #4a3aa7, SSL fine-tuned #2a78d6, archs = blue ramp.

## Report DAG (plan + tracking sheet: `~/.claude/plans/report-dag.md`)

Phase 1 committed 09-09 (3b21862): `scripts/ssl_collect.py` -> ssl_runs /
ssl_probe_curves / ssl_attempts.parquet (6 runs, 2087 milestones, 8 slurm
jobs; `selected` = the segment holding the arch's auto_best);
`scripts/dataset_inventory.py` -> datasets.parquet (375 facts, long format,
JSON values; 4 min on the m6A shard headers). ST2-ST5, Fig 3b, Fig 5a read
the parquets; 18/26 outputs byte-identical through the migration, the rest
differ only in source-path fields and md footers.
Phase 2 DONE 09-10 (uncommitted at write time): `analysis.collect: true` on
the six manuscript arms; targets ssl_collect + dataset_inventory (group
analysis, file-level inputs: 2115 and 44); group `report` = one target per
figure / table (registry `scripts/utils/report_items.py`: script, inputs,
outputs) + terminal `report` writing report/MANIFEST.json
(`scripts/report_manifest.py`, `--check` for the checkout mtime hole);
`tests/test_report_registry.py` (6) enforces the layer rule. Gate 26 -> 27:
2909 -> 2927 targets, +18, 0 removed, 0 spec / state changes on pre-existing
targets. `gwf run --dry-run report` = fig2, fig4, st1, st4, report. Not below
`report` (no renderer reads them yet): collect_{finetune,m6a}_stable_joint,
collect_m6a_grid_2_2, collect_m6a_frozen_full (all four LANDED 09-10 13:41 with
the first `gwf run report`; fig2 / fig4 / st1 / st4 came back byte-identical,
MANIFEST.json written, `--check` passes). `collect_all` (09-10, uncommitted at
write time): every collector's parquet -> data/02_analysis/INDEX.md (target,
rows, columns, purpose per parquet); standing pair `gwf run report collect_all`.
Phase 3 NEXT: the five analysis anchors (5mc_ipd_floor, m6a_ipd_floor,
m6a_pilot_vs_floor, m6a_label_noise, 5mc_finetune_feature_drift) as targets
with declared inputs; REPORT_ITEMS inputs switch to their outputs.

## Workflow: gwf DAG (2927 targets), data/ssl/finetune/stable_joint/recipe_grid/analysis/report

- `workflow.py` = registry + wiring, `templates.py` = templates. Gate
  snapshots in `scratch/gwf_gate/`. `bash status.sh [group]`. Submit BY NAME,
  terminal targets only. MAX_SLURM_DEPS = 1000.
- Collectors (all `data/02_analysis/`): `ft_collect` -> ft_metrics.parquet
  (744 rows, 8 experiments, rebuilt by gwf 09-09 14:49); `pred_collect` ->
  pred_metrics.parquet (504 dumps, rebuilt 09-09 14:35);
  `collect_<exp>` -> <exp>_{runs,curves}.parquet (by hand for
  finetune_example / finetune_frozen_full, 09-08); ssl_collect and
  dataset_inventory by hand (invocations in docs/adding_experiments.md).

## Numbers the manuscript rests on (val3 endpoints, replicated)

5mC (report/*/stats.json; ledger in the plan): frozen SSL vs from scratch d768
0.707 / 0.590 (1k), 0.746 / 0.639 (5k), 0.754 / 0.675 (10k), overtaken at 100k;
label-efficiency 2.0x / 3.9x / 14.5x / 17.5x (d128..d768, stats only); frozen
lift 59/60 positive. Probe AUROC 0.718 / 0.750 / 0.780 / 0.791 / 0.784.
Floors 0.5708 AUROC (5mC), 0.8643 AUPR (m6A); reference CNN 0.9654.
Chunk order (09-08): rows in ZMW order of one SMRT cell; "first n" = lowest
train ZMWs, replicates = adjacent blocks. Molecules per class per replicate
(5mC): 1k 2-4, 5k 12-17, 10k 26-31, 100k ~290; m6A 1k: 13 pos / 2 neg fibers.
Pretraining compute: ST2. d768 auto_best 3.52M at 59.2 h = 474 GPU-h = 16.7
epochs; d1024 = base + _long, selected step 2.93M in _long.

m6A endpoint LANDED (log rows filled 09-08): joint paired lift at 1k
+0.027 / +0.034 / +0.038 / +0.042 (d128..d768), 58/60 positive. FROZEN
readout on m6A below joint FT in 120/120 cells (ssl -0.049 AUPR at 1k).
Fig 4 series at 1k, frozen SSL vs from scratch: d128 0.775 vs 0.883 (below
the 0.864 floor), d256 0.906 vs 0.891, d512 0.918 vs 0.895, d768 0.906 vs
0.891. DECISION OPEN (plan section 1): (A) frozen twin with the caveat; (B)
"SSL fine-tuned" as a fourth series in Fig 2 and Fig 4; (C) m6A panel from
the end-to-end grid only.

## Stable arms: LANDED, NOT YET ANALYSED

finetune_stable_joint + m6a_stable_joint (submitted 09-08): observed 09-09
in the collectors only. ft_metrics.parquet has 120 fteval rows per arm
(inter_ssl_eval.csv written 14:37 / 14:48), pred_metrics.parquet 40 + 120
dumps. Log rows stay [pending] until the eval scaffolds run:
analysis/{5mc,m6a}_stable_joint_eval (grid_collect the two dirs first for the
amplitude panel). Fig 2 / 3 / 5 / ST1 outputs are unchanged by the new rows
(they filter by experiment); ST4's selection-cost row now lists the stable
arms (accuracy vs AUROC selection at 1k: +0.0029 / +0.0020 5mC, +0.0003 m6A).
Watch: enc 3e-5 at 100k / 8M from scratch.

## To do (next session)

1. Commit `collect_all` + report/MANIFEST.json (git block handed over 09-10),
   then `gwf run collect_all` once (writes INDEX.md).
2. Stable-arm analysis over the new curves parquets: the two eval scaffolds
   (analysis/{5mc,m6a}_stable_joint_eval), fill the two [pending] log rows,
   Fig 2 / Fig 4 decision (B/D); a stable-arm series in Fig 2 / Fig 4 is a
   renderer edit + REPORT_ITEMS inputs + `gwf run report`.
3. Report-DAG phase 3 (anchors), then week 1 of the calendar: captions +
   claims ledger against report/*/stats.json; Results 1-3 and 6; Methods
   skeleton from analysis/report_v1.md.

Tests: .venv only; 2026-09-04: 327 passed, 12 skipped; 09-09 + 12 (test_ssl_collect,
test_dataset_inventory); 09-10 + 6 (test_report_registry) + 3 (test_collect_index); collector-side files: 52 passed.

## Established results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24-58 | contrastive variants failed |
| ssl_58 d768 best probe 0.7133 top1 | ssl_58 d768_L8_long | auto_best = step 3.52M; d256's auto_best is step 140k of 4.39M |
| CpG: SSL lift capacity-ordered at n=1k, replicated (39/39 non-d128 positive; d128 negative 4/5) | finetune_example | early-stopped, oscillating joint recipe |
| CpG: within-cell spread = early-stopping lottery (survival r +0.86) | 5mc_val2_val3_tracking | motivates frozen-full + the recipe grid |
| CpG: frozen readout = low-n anchor: d128 lift +0.04..+0.06, spread halved, beats from scratch up to 10k, trails at 100k / 8M | finetune_frozen_full | 59/60 paired lifts positive |
| CpG: stable joint recipe (head 3e-3 / enc 3e-5 / warmup 0.3, patience 0) matches the frozen amplitude, beats its level by ~0.02 at 5k | finetune_recipe_grid | methodology 09-08 |
| m6A: SSL lift 58/60 positive on the endpoint, +0.03..+0.04 AUPR at 1k | m6a_grid_2_2 + replicate dumps | endpoint bars from pred_metrics.parquet |
| m6A: frozen readout below joint FT in 120/120 cells; frozen SSL clears the floor at 1k for d256-d768 only | m6a_frozen_full | frozen paired lift +0.08..+0.16, 60/60 |
| m6A honest-split window: floor 0.864 -> their CNN 0.965 AUPR | analysis/m6a_reference_line | ssl@8M exceeds their CNN |
| m6A label noise: ~21% suspect positives; both inits fit them | analysis/m6a_label_noise | 79% confirmable = ceiling |

Methodology anchors: 08-24/25, 08-27, 08-28, 08-31, 09-01, 09-04, 09-07, 09-08 (grid gate).
