# SSL lineage: every pretraining design tried before and beside ssl_58

Fact base for the Results "Setup" sentence on what was tried and why the
in-place masked autoencoder was kept. Written 2026-09-21 from
docs/experiment_log.md, docs/negative_results.md, docs/methodology.md and
the archived slurm logs (archive/experiments/<name>/**/*.out), which hold
the probe trajectories of the arms whose log rows never got filled.

Probe = frozen-encoder linear probe on the 5mC CpG windows, top-1 at 0.5
(val1 since the four-way split of 2026-05-12; the March runs used the
older CpG val set and a different harness, so their absolute numbers are
not comparable to the later grids and should not be quoted). Single runs,
unseeded probe fit (about 0.01 run-to-run). "step 0" = the randomly
initialised encoder under the same probe.

## Families

| # | family | experiments | design | corpus, context | probe top-1 (best, and where) | outcome |
|---|---|---|---|---|---|---|
| 1 | Contrastive masked prediction (wav2vec 2.0 style) | ssl_21, ssl_23, ssl_26 | Smrt2VecInputMask: kinetics masked at the input, AgInfoNCE against the unmasked CNN latents | ob007 2M reads, ctx 4096 / 128; CpG windows ctx 32 | 0.56 to 0.59, flat or declining over 12 epochs (.out); log: ~58 / ~63 | no transfer; targets are layer-normed CNN features that move during training (negative_results ~2026-03) |
| 2 | Masked autoencoder, default stem (RF 107) | ssl_24, ssl_25, ssl_29 | SmrtAutoencoder: in-place kinetics masking, shallow ConvTranspose decoder, MSE on masked positions | ob007 ctx 128; CpG windows ctx 32; ob007 25G subset, random crops, 3000 epochs | .out: 0.62 / 0.62 / 0.64 to 0.655; log: 62-63 / 66 / 63 | above contrastive by 3 to 5 points on the same data; fine-tuned ssl_25 (supervised_27) 79 vs 82 from scratch with the labelled set as the pretraining corpus (no information advantage, methodology 2026-03) |
| 3 | Small-RF stem (RF 27) under the autoencoder | ssl_30 | ssl_25 with CNNSmallRF (4 ResBlocks, two stride-2), 1.35M vs 2.17M params | CpG windows ctx 32 | 0.629 to 0.632 over 12 epochs | not above ssl_25 on the same harness (0.62); the stem was kept for ssl_58 by the locality argument (methodology 2026-04) and never ablated inside ssl_58 (methods_facts A2) |
| 4 | SimCLR, augmentation invariance | ssl_50 pilot, ssl_51 grid, ssl_52 (+grad clip), ssl_53 (full ob007, step cadence), ssl_54 (yoran), ssl_55 (LN projection head) | SimCLRSmrt: two views per read by random 32-base sub-crop + channel dropout + Gaussian noise + temporal blur, NT-Xent, 2-layer projection head; four widths 2.1M to 102M params (default stem) | ob007 200k reads, then full ob007, then yoran; ctx 32 | best per width over ssl_53 to ssl_55: d128 0.640 to 0.645, d256 0.656 to 0.665, d512 0.663 to 0.670, d768 0.653 to 0.670 at the first evaluation | best value at or near the first evaluation in every run, then decline; d768 collapsed to 0.50 in ssl_51, ssl_53, ssl_54 and ssl_55; ssl_54 d768 = projection-head magnitude runaway (negative_results 2026-04-27); the LN head (ssl_55) bounded the magnitude but d768 still collapsed and d512 oscillated 0.61 to 0.67 with best at start |
| 5 | SimCLR, neighbour invariance | ssl_56 gap_16 / 32 / 64 / 128 | positives = two non-overlapping 32-base windows of the same molecule gap_bp apart; d128 only | yoran, ctx 32 | 0.585 / 0.592 / 0.594 / 0.606 at the first evaluation, 0.56 to 0.58 by 280k steps | all four gaps decline: the locality hypothesis of ssl_55's diagnosis is falsified by the row's own pass rule |
| 6 | Contrastive masked prediction, modern harness | ssl_57 300k; 1m v1 to v5 | Smrt2VecInputMaskLN (LN projection head), p_mask 0.05, four widths; v2 shorter warmup, v3 scheduler bug fixed, v4 LR 1e-4, v5 small-RF stem | yoran, ctx 4096 | 300k: d128 0.583, d256 0.632, d512 0.646, d768 0.648, flat after about 150k; every 1M variant collapsed to chance between 100k and 900k steps | dimensional collapse of the projection (z_std to 0.4); neither warmup, LR, the schedule fix nor the stem prevented it (log 2026-04-29 to 2026-05-04) |
| 7 | Masked autoencoder, small-RF stem, ctx 512 (KEPT) | ssl_58 d128 / d256 / d512 / d768 (_long) | SmrtAutoencoderSmallRF, p_mask 0.15 span 10, MSE on masked kinetics | yoran 108M segments, ctx 512, 96 h per width | 0.655 / 0.682 / 0.703 / 0.713 at selection (ST2); step 0: 0.615 / 0.635 / 0.638 / 0.643; within the first 1M steps 0.646 / 0.682 / 0.684 / 0.696 | monotone in width, no collapse at any width; d256's selected checkpoint is an early peak (140k of 4.39M steps) |
| 8 | True MAE (sparse encoder) | ssl_59 d512 | SmrtAutoencoderMAE: 75 percent of post-CNN latents dropped from the encoder transformer, 2-layer decoder transformer + mask token, same MSE | yoran, ctx 512, 1M steps | step 0 0.653; 0.50 to 0.60 throughout; 0.511 at 1M | below its own random encoder for the whole run; FAIL by the row's criterion |
| 9 | Context 1024 | ssl_60 d256 / d512 / d768 (48 h) | ssl_58 byte-identical except crop 1024 | yoran, ctx 1024 | 0.667 / 0.671 / 0.672 (best within about 1M steps) | below ssl_58 at ctx 512 within 1M steps (0.682 / 0.684 / 0.696); no gain from context |
| 10 | Corpus arms (not architecture) | ssl_61 DA1 + yoran 50/50 with per-source norm; ssl_62 DA1 only | ssl_58 architecture and recipe | Sequel II + Revio; Sequel II | ssl_61: 0.635 / 0.686 / 0.697 / 0.681 (d768 long 0.686 at 1.69M); ssl_62: 0.637 (200k only) / 0.664 / 0.688 / 0.701 (d768 long 0.701 at 1.2M) | equal to or above ssl_58 at a matched step count; yoran kept for the cross-chemistry claim (Revio pretraining, Sequel II benchmarks) |

## Downstream checks of the non-autoencoder encoders

- supervised_48 / 49: the ssl_53 SimCLR d256 encoder fine-tuned over 16
  train sizes: 0.711 at 8k, 0.759 at 32k, 0.891 at 8M (best val AUROC)
  against the d128 random grid (supervised_47) 0.655 / 0.712 / 0.889.
  Confounded by width (the log row says so); not evidence either way.
- supervised_50 (architecture-matched, 300k checkpoints, best val AUROC
  over 40 evaluations, single runs, ds_grid harness): ssl_55 SimCLR minus
  random at 10k / 100k: d128 +0.046 / +0.056, d256 +0.019 / +0.046,
  d512 -0.009 / +0.001 (d768 not run); ssl_57 input-mask minus random:
  d128 -0.018 / +0.010, d256 -0.033 / +0.008, d512 -0.053 / -0.002,
  d768 +0.004 / -0.011. For scale, the ssl_58 lift at the same rungs in
  finetune_example (val2 AUROC) is d128 +0.076 / +0.045, d512 +0.099 /
  +0.03. So the SimCLR encoders were not useless once fine-tuned at d128
  and d256; they were smaller lifts from early checkpoints of runs that
  then got worse, and nothing at d512.

What "contrastive failed" therefore means, stated exactly: no contrastive
run produced a probe trajectory that improved with training or with width,
every contrastive run at d768 collapsed to chance, and the best contrastive
checkpoints were the earliest ones. The autoencoder is the only family whose
probe rose with training and with width and whose fine-tuned lift over
random initialisation held at every width tested.

## Readout-side variants (May 2026 F-series, supervised_53 / 54)

Mid-layer readout, decoder-init warm start and a 3-layer head none
separated from the plain Linear(d, d/2)-GELU-Linear(d/2, 1) head; LP-FT with
layer-wise LR decay never ran (torch.compile optimizer bug, negative_results
2026-07-07); the bs 512 / 20-epoch schedule from the head-recipe control is
what tamed late-run overfitting. These changed the readout, not the encoder.

## Caveats

- Single runs everywhere in this table; the probe is unseeded.
- ssl_53 to ssl_57 trained under the AcceleratedScheduler step-multiplier
  bug (cosine bottomed at 1/8 of the configured horizon; negative_results
  2026-05-04). ssl_58 onward did not.
- The March harness numbers differ between the log and the .out files
  (ssl_25: 66 vs 0.62; ssl_26: 63 vs 0.59). The ordering autoencoder above
  contrastive holds in both; do not quote the absolute values.
- Log rows still [pending] whose outcome is in this table: ssl_30, ssl_50,
  ssl_51, ssl_53, ssl_56, ssl_57 (300k), ssl_59, ssl_60 (d256 to d768),
  ssl_61; ssl_62 has no row.
