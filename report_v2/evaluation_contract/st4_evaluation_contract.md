# Evaluation contract

## A. Splits

| split | 5mC fraction (by read) | m6A fraction (by fiber) | used for | may select | reported |
|---|---|---|---|---|---|
| train | 0.70 | 0.70 | fine-tune training sets (first-n blocks per class); probe-head fitting | nothing | nothing |
| val1 | 0.10 | 0.10 | linear probe of every pretraining milestone | the SSL checkpoint (one per architecture, shared by both benchmarks) | probe curves only |
| val2 | 0.10 | 0.10 | in-training evaluation of every fine-tune run | the fine-tune checkpoint within a run; recipes within an experiment | trajectory figures only |
| val3 | 0.10 | 0.10 | one scoring pass per finished run | nothing | every endpoint in the paper |

Both splits are seeded permutations (seed 42 / 42, schemes `permutation_v1` / `fiber_permutation_v1`); a molecule lands in exactly one split. m6A: 236,153 fibers.

## B. Endpoints

| | 5mC | m6A |
|---|---|---|
| primary metric | AUROC | AUPR at natural prevalence |
| evaluation rows | 1,000,000 val3 rows, class-balanced (500,000 per class; pipeline default) | full val3, 9,110,848 rows at 0.129 positive |
| why this metric | prevalence-invariant, so commensurable with the full-split floor | AUROC saturates (floor 0.984, reference 0.995); AUPR spans 0.864 to 0.965 |
| secondary metric | none in the main text | AUROC |
| no-model floor | rank val3 by the stored IPD code at the best single window position: position 18, AUROC 0.5708 (full val3, 10,700,024 pos / 32,201,798 neg) | same rule: position 15 (the centre T), AUPR 0.8643, AUROC 0.9843 (full val3, 1,176,515 pos / 7,934,333 neg) |
| reference line | none | fibertools CNN scored on the same rows: AUPR 0.9654, AUROC 0.9946 |
| label caveat | sample-level labels (whole library methylated or unmethylated) | GMM-call labels; 21.0% of val3 positives fall below the reference CNN's own t95 = 0.6274; conclusions re-checked on the confirmed subset |
| lift definition | paired: same block and seed for both encoders within a replicate; mean, min to max, count of positive pairs; no intervals at n <= 5 | same |

## C. Checkpoint selection

| stage | rule | split | measured cost of the rule |
|---|---|---|---|
| pretraining checkpoint | argmax of val1 linear-probe top-1 accuracy over every 10k-step milestone (auto_best) | val1 | best-AUROC milestone exceeds the selected one by d128_L4 0.0000, d256_L8 0.0003, d512_L8 0.0002, d768_L8 0.0008, d1024_L8 0.0000 AUROC |
| fine-tune checkpoint | best val2 `accuracy` over the eval schedule (40 log-spaced points; val2 evaluated on 1,000,000 balanced rows) | val2 | AUROC-selected sibling minus accuracy-selected, val3 AUROC at n = 1k: finetune_example/random mean +0.0097, max +0.0322 (n 16); finetune_example/ssl_58_best mean +0.0031, max +0.0203 (n 16); finetune_frozen_full/random mean +0.0017, max +0.0114 (n 20); finetune_frozen_full/ssl_58_best mean +0.0014, max +0.0060 (n 20); finetune_stable_joint/random mean +0.0029, max +0.0142 (n 20); finetune_stable_joint/ssl_58_best mean +0.0020, max +0.0126 (n 20); m6a_frozen_full/random mean +0.0008, max +0.0062 (n 20); m6a_frozen_full/ssl_58_best mean +0.0007, max +0.0042 (n 20); m6a_grid_2_2/random mean +0.0003, max +0.0010 (n 16); m6a_grid_2_2/ssl_58_best mean +0.0001, max +0.0009 (n 16); m6a_stable_joint/random mean +0.0003, max +0.0021 (n 20); m6a_stable_joint/ssl_58_best mean +0.0003, max +0.0014 (n 20) |
| fine-tune recipe (stable arm) | val2 trajectory amplitude and level at n = 5k, rep 0 (analysis/5mc_recipe_grid_selection) | val2 | n/a (val3 never read) |

Sources: split schema.json files; analysis/{5mc_ipd_floor,m6a_ipd_floor,m6a_pilot_vs_floor,m6a_label_noise}/stats.json; scripts/experiments/finetune_example/config.yaml; data/02_analysis/ft_metrics.parquet; data/02_analysis/ssl_runs.parquet. Constants: val3 evaluation size 1,000,000 rows (scripts/ft_eval.py default) and the auto_best rule (scripts/utils/select_best_ssl_checkpoint.py).
