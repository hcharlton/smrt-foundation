| | 5mC end-to-end (stable) | 5mC frozen readout | m6A end-to-end (stable) | m6A frozen readout |
|---|---|---|---|---|
| experiment | finetune_stable_joint_cpgv3 | finetune_frozen_full_cpgv3 | m6a_stable_joint | m6a_frozen_full |
| gwf group | cpgv3 | cpgv3 | stable_joint | finetune |
| benchmark data | cpg_pos_v3 | cpg_pos_v3 | pos | pos |
| architectures | d128_L4 (h2), d256_L8 (h4), d512_L8 (h8), d768_L8 (h12) | d128_L4 (h2), d256_L8 (h4), d512_L8 (h8), d768_L8 (h12) | d128_L4 (h2), d256_L8 (h4), d512_L8 (h8), d768_L8 (h12) | d128_L4 (h2), d256_L8 (h4), d512_L8 (h8), d768_L8 (h12) |
| inits | random: none, ssl_58_best: auto_best | random: none, ssl_58_best: auto_best | random: none, ssl_58_best: auto_best | random: none, ssl_58_best: auto_best |
| encoder trained | yes | no (frozen) * | yes | no (frozen) * |
| head | Linear(d, d/2), GELU, Linear(d/2, 1) on the readout latent | Linear(d, d/2), GELU, Linear(d/2, 1) on the readout latent | Linear(d, d/2), GELU, Linear(d/2, 1) on the readout latent | Linear(d, d/2), GELU, Linear(d/2, 1) on the readout latent |
| trainable parameters d128 / d256 / d512 / d768 | 1,228,417 / 8,052,993 / 32,162,305 / 72,327,937 | 8,321 / 33,025 / 131,585 / 295,681 * | 1,228,417 / 8,052,993 / 32,162,305 / 72,327,937 | 8,321 / 33,025 / 131,585 / 295,681 * |
| optimizer | AdamW, weight decay 0.02 | AdamW, weight decay 0.02 | AdamW, weight decay 0.02 | AdamW, weight decay 0.02 |
| head LR | 3e-3 | 3e-3 | 3e-3 | 3e-3 |
| encoder LR | 3e-5 | n/a * | 3e-5 | n/a * |
| schedule | cosine, warmup 30% of the budget, floor 5% of peak | cosine, warmup 10% of the budget, floor 5% of peak * | cosine, warmup 30% of the budget, floor 5% of peak | cosine, warmup 10% of the budget, floor 5% of peak * |
| batch | 512 windows sampled with replacement (min(512, n)) | 512 windows sampled with replacement (min(512, n)) | 512 windows sampled with replacement (min(512, n)) | 512 windows sampled with replacement (min(512, n)) |
| budget rule | 60 passes, min 100 steps, max 312,500 | 20 passes, min 100 steps, max 400,000 * | 60 passes, min 100 steps, max 312,500 | 20 passes, min 100 steps, max 400,000 * |
| steps at 1k / 5k / 10k / 100k / 8M | 120 / 600 / 1,200 / 11,760 / 312,500 | 100 / 200 / 400 / 3,920 / 312,500 * | 120 / 600 / 1,200 / 11,760 / 312,500 | 100 / 200 / 400 / 3,920 / 312,500 * |
| evaluation | 40 log-spaced points from step 100 on val2 (1,000,000 balanced rows) | 40 log-spaced points from step 100 on val2 (1,000,000 balanced rows) | 40 log-spaced points from step 100 on val2 (1,000,000 balanced rows) | 40 log-spaced points from step 100 on val2 (1,000,000 balanced rows) |
| early stop | none (full budget) | none (full budget) | none (full budget) | none (full budget) |
| checkpoint | best val2 accuracy | best val2 accuracy | best val2 accuracy | best val2 accuracy |
| label smoothing | 0.0 | 0.0 | 0.0 | 0.0 |
| normalisation | log1p + global z-score, statistics refit on each training set | log1p + global z-score, statistics refit on each training set | log1p + global z-score, statistics refit on each training set | log1p + global z-score, statistics refit on each training set |
| replicates 1k / 5k / 10k / 100k / 8M | 5 / 5 / 3 / 1 / 1 | 5 / 5 / 3 / 1 / 1 | 5 / 5 / 3 / 1 / 1 | 5 / 5 / 3 / 1 / 1 |
| partition 1k / 5k / 10k / 100k / 8M | gpu-short / gpu-short / gpu-short / gpu-h200 / gpu-h200 | gpu-short / gpu-short / gpu-short / gpu-short / gpu-h200 * | gpu-short / gpu-short / gpu-short / gpu-h200 / gpu-h200 | gpu-short / gpu-short / gpu-short / gpu-short / gpu-h200 * |
| walltime 1k / 5k / 10k / 100k / 8M | 02:00:00 / 02:00:00 / 02:00:00 / 04:00:00 / 03:00:00 | 02:00:00 / 02:00:00 / 02:00:00 / 02:00:00 / 03:00:00 * | 02:00:00 / 02:00:00 / 02:00:00 / 04:00:00 / 12:00:00 | 02:00:00 / 02:00:00 / 02:00:00 / 02:00:00 / 12:00:00 * |
| analysis dumps | rep-0 val3 preds, fteval | rep-0 val3 preds, fteval | natural_val3=True, replicate_preds=True | natural_val3=True, replicate_preds=True |

* differs from the end-to-end (stable) arm of the same benchmark. Sources: scripts/experiments/<experiment>/config.yaml; encoder parameter counts from data/02_analysis/ssl_runs.parquet; step budgets by the trainer's rule (scripts/finetune.py compute_step_budget).
