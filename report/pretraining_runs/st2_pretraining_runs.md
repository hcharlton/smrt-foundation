| | d128_L4 | d256_L8 | d512_L8 | d768_L8 |
|---|---|---|---|---|
| d_model / layers / heads | 128 / 4 / 2 | 256 / 8 / 4 | 512 / 8 / 8 | 768 / 8 / 12 |
| encoder parameters (PE buffer excluded) | 1,220,096 | 8,019,968 | 32,030,720 | 72,032,256 |
| autoencoder parameters (encoder + decoder) | 1,351,682 | 8,545,282 | 34,129,922 | 76,753,922 |
| pretraining context (bases) | 512 | 512 | 512 | 512 |
| masking | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place | p = 0.15, span 10 bases, kinetics zeroed in place |
| optimizer | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 | AdamW, peak LR 3e-4, weight decay 0.02, grad clip 5.0 |
| schedule | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) | warmup 30,000 steps, cosine to step 1,000,000, then constant 5% floor (1.5e-05) |
| per-GPU batch x GPUs = global batch | 1024 x 4 = 4096 | 512 x 4 = 2048 | 256 x 4 = 1024 | 128 x 4 = 512 |
| training rows (segments of the staged subset, as logged) | 134,292,574 | 134,292,574 | 134,292,574 | 134,292,574 |
| steps per epoch | 32,787 | 65,573 | 131,146 | 262,291 |
| hardware | 4 x H200 (one GenomeDK node) | 4 x H200 (one GenomeDK node) | 4 x H200 (one GenomeDK node) | 4 x H200 (one GenomeDK node) |
| jobs (node, start, end, reason) | 33883 (gn-1004, 2026-10-03T07:51 to 2026-10-05T01:24, completed (total_steps reached)) | 33884 (gn-1004, 2026-10-05T07:08 to 2026-10-06T21:39, ended without a CANCELLED line at logged step 1688000); 1919272 (gn-1003, 2026-10-08T00:51 to 2026-10-10T13:58, completed (total_steps reached)) | 33874 (gn-1003, 2026-10-01T16:23 to 2026-10-06T11:49, completed (total_steps reached)) | 33875 (gn-1003, 2026-09-23T20:31 to 2026-09-29T11:31, completed (total_steps reached)) |
| walltime requested | 60:00:00 | 120:00:00 | 144:00:00 | 168:00:00 |
| last milestone step | 2,400,000 | 4,390,000 | 5,230,000 | 5,700,000 |
| milestones saved (every 10,000 steps, step 0 included) | 241 | 440 | 524 | 571 |
| wall-clock hours, all training | 41.5 | 99.6 | 115.4 | 135.0 |
| GPU-hours, all training | 166 | 398 | 462 | 540 |
| it/s in the loop (logged) | 16.3 | 12.7 | 13.0 | 14.6 |
| it/s effective, milestone to milestone (median) | 16.1 | 12.5 | 12.6 | 13.9 |
| oracle milestone step (first maximum of probe top-1) | 2,260,000 | 4,360,000 | 5,020,000 | 3,850,000 |
| probe top-1 / AUROC at the oracle milestone | 0.7492 / 0.8257 | 0.7583 / 0.8355 | 0.7834 / 0.8666 | 0.7897 / 0.8730 |
| probe top-1 / AUROC at step 0 (random encoder) | 0.6667 / 0.7309 | 0.6755 / 0.7580 | 0.7072 / 0.7773 | 0.7143 / 0.7855 |
| best probe AUROC over all milestones (step) | 0.8260 (step 2,330,000) | 0.8355 (step 4,360,000) | 0.8673 (step 5,110,000) | 0.8737 (step 5,050,000) |
| hours of training to the oracle milestone | 39.1 | 99.0 | 110.8 | 94.3 |
| epochs at the oracle milestone | 68.93 | 66.49 | 38.28 | 14.68 |
| epochs at the last milestone | 73.2 | 66.95 | 39.88 | 21.73 |
| segments seen at the last milestone (steps x global batch) | 9,830,400,000 | 8,990,720,000 | 5,355,520,000 | 2,918,400,000 |
| bases seen at the last milestone | 5,033,164,800,000 | 4,603,248,640,000 | 2,742,026,240,000 | 1,494,220,800,000 |
| git hash of the run | b75649e70ce7823d2dca7a21e4624354a85616e2 | 9c8087006db434e0dbea85f8beb3dc177f80e899 | 477e90a127d717c56a3c12fda39071f9b709fb17 | 6a2575738c94b133e23ae77acb1fed0fd7f6dc24 |

Sources per row (collected by scripts/ssl_collect.py into data/02_analysis/ssl_{runs,probe_curves,attempts}.parquet): architecture, masking, optimizer, schedule, batch and walltime from each run's config.yaml; rows, parameter total, steps per epoch, it/s and each job's node, start and end from the job logs; the time of a milestone from its checkpoint file; encoder parameters and git hash from the oracle checkpoint; the probe from the in-training linear probe (500k CpG training windows, scored on val1, every 10,000 steps), its first maximum of top-1 being the oracle milestone. The fine-tuning runs choose their milestone on their own labels among 16 evenly spaced ones (Fig S11). See provenance.json.
