| | d128_L4 | d256_L8 | d512_L8 | d768_L8 | d1024_L8 |
|---|---|---|---|---|---|
| used in | Figs 2-4, S3, S4 (fine-tuned) | Figs 2-4, S3, S4 (fine-tuned) | Figs 2-4, S3, S4 (fine-tuned) | Figs 2-4, S3, S4 (fine-tuned) | excluded: base run + min-LR continuation, schedule not comparable (methodology 2026-09-11) |
| d_model / layers / heads | 128 / 4 / 2 | 256 / 8 / 4 | 512 / 8 / 8 | 768 / 8 / 12 | 1024 / 8 / 16 |
| encoder parameters (PE buffer excluded) | 1,220,096 | 8,019,968 | 32,030,720 | 72,032,256 | 128,024,576 |
| autoencoder parameters (encoder + decoder) | 1,351,682 | 8,545,282 | 34,129,922 | 76,753,922 | 136,417,282 |
| pretraining context (bases) | 512 | 512 | 512 | 512 | 512 |
| masking | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place |
| optimizer | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 |
| schedule | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) |
| per-GPU batch x GPUs = global batch | 512 x 8 = 4096 | 256 x 8 = 2048 | 128 x 8 = 1024 | 64 x 8 = 512 | 32 x 8 = 256 |
| training rows (4096-base segments, fwd + revcomp, as logged) | 108,216,320 | 108,216,320 | 108,216,320 | 108,216,320 | 108,216,320 |
| steps per epoch | 26,420 | 52,840 | 105,680 | 211,360 | 422,720 |
| hardware | 8 x H100 (Gefion DGX node) | 8 x H100 (Gefion DGX node) | 8 x H100 (Gefion DGX node) | 8 x H100 (Gefion DGX node) | 8 x H100 (Gefion DGX node) |
| jobs (node, start, end, reason) | 583887 (dgx114, 2026-05-07T15:48 to 2026-05-11T15:48, TIME LIMIT) | 583888 (dgx168, 2026-05-07T15:48 to 2026-05-11T15:48, TIME LIMIT) | 583889 (dgx141, 2026-05-07T15:48 to 2026-05-11T15:48, TIME LIMIT) | 583890 (dgx137, 2026-05-07T15:48 to 2026-05-11T15:48, TIME LIMIT) | 592762 (dgx050, 2026-05-08T15:20 to 2026-05-09T08:09, completed (total_steps reached)); 606796 (dgx046, 2026-05-11T10:46 to 2026-05-11T11:37, SIGNAL Terminated); 607950 (dgx172, 2026-05-11T11:51 to 2026-05-11T12:00, SIGNAL Terminated); 608016 (dgx165, 2026-05-11T12:00 to 2026-05-13T00:00, TIME LIMIT) |
| walltime requested | 96:00:00 | 96:00:00 | 96:00:00 | 96:00:00 | 120:00:00 + 36:00:00 |
| last milestone step | 2,400,000 | 4,390,000 | 5,230,000 | 5,700,000 | 3,100,000 |
| wall-clock hours, all training | 96.0 | 95.9 | 96.0 | 95.9 | 52.8 |
| GPU-hours, all training | 768 | 767 | 768 | 768 | 422 |
| it/s in the loop (median logged) | 7.5 | 14.9 | 18.4 | 21.2 | 22.1 |
| it/s effective, milestone to milestone (median) | 7.0 | 12.8 | 15.2 | 16.6 | 16.3 |
| selected checkpoint step (argmax val1 probe top-1) | 2,280,000 | 140,000 | 3,360,000 | 3,520,000 | 2,930,000 |
| val1 probe top-1 / AUROC at selection | 0.6547 / 0.7178 | 0.6816 / 0.7502 | 0.7030 / 0.7801 | 0.7133 / 0.7909 | 0.7090 / 0.7841 |
| val1 probe top-1 / AUROC at step 0 (random encoder) | 0.6150 / 0.6591 | 0.6354 / 0.6856 | 0.6382 / 0.7055 | 0.6429 / 0.7156 | 0.6576 / 0.7165 |
| best val1 probe AUROC over all milestones (step) | 0.7178 (step 2,280,000) | 0.7505 (step 150,000) | 0.7803 (step 2,720,000) | 0.7917 (step 5,290,000) | 0.7841 (step 2,930,000) |
| hours from job start to selected checkpoint | 91.2 | 3.1 | 61.5 | 59.2 | 49.8 |
| GPU-hours to selected checkpoint | 730 | 25 | 492 | 474 | 399 |
| epochs at selection | 86.3 | 2.65 | 31.79 | 16.65 | 6.93 |
| segments seen at selection (steps x global batch) | 9,338,880,000 | 286,720,000 | 3,440,640,000 | 1,802,240,000 | 750,080,000 |
| bases seen at selection | 4,781,506,560,000 | 146,800,640,000 | 1,761,607,680,000 | 922,746,880,000 | 384,040,960,000 |
| git hash at selected checkpoint | 333b5d6fd4a3bdd33fc6a018eac239d3580061cd | 333b5d6fd4a3bdd33fc6a018eac239d3580061cd | 333b5d6fd4a3bdd33fc6a018eac239d3580061cd | 333b5d6fd4a3bdd33fc6a018eac239d3580061cd | 8ab72d9cdcc0e548e18e26690069cadeccdae5c4 |

Sources per row (collected by scripts/ssl_collect.py into data/02_analysis/ssl_{runs,probe_curves,attempts}.parquet): architecture, masking, optimizer, schedule, batch and walltime from each run's config.yaml; rows, parameter total, steps per epoch, it/s and the CANCELLED line from the slurm .out; job start and node from the TensorBoard event-file name under archive/training_logs/ssl/; wall clock per step from checkpoint mtimes; encoder parameters and git hash from the selected checkpoint; selection and probe values from probe_history_val1.csv (argmax top-1 over every milestone, verified one row per milestone). See provenance.json.
