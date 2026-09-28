# Results numbers, working sheet (untracked)

Generated 2026-09-14 by a scratchpad script from the files named under each section; nothing typed. Rounded to 3 decimals here (ST1 carries 4). Series: frozen SSL = finetune_frozen_full / m6a_frozen_full (ssl init); SSL fine-tuned = finetune_stable_joint / m6a_stable_joint (ssl init); from scratch = the same stable arms, random init. Every lift is paired: both encoders in a replicate see the same label chunk and seed; the number is the mean over replicates and (k/n) is positive pairs over pairs. Replicates per rung: 5 / 5 / 3 / 1 / 1 at 1k / 5k / 10k / 100k / 8M, so 100k and 8M are single runs. Brackets after a level are min to max over replicates.

## 1. Fig 1c and Fig 2b: pretraining lifts every architecture at every 5mC label budget

Source: report/5mc_ladder/stats.json (`levels`, `label_efficiency.rows`) and report/5mc_lift/stats.json (`lift_ssl_finetuned_minus_from_scratch`); ST1 block "5mC, end-to-end (stable)" has the same cells with sd. Metric: val3 AUROC of the val2-selected checkpoint on 1,000,000 class-balanced rows. IPD floor rule in the panel: 0.5708.

Levels, all three series (Fig 1c):

| series, arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| frozen SSL, d128_L4 | 0.618 [0.587, 0.640] | 0.672 [0.638, 0.714] | 0.690 [0.679, 0.710] | 0.749 | 0.779 |
| frozen SSL, d256_L8 | 0.652 [0.621, 0.683] | 0.706 [0.690, 0.735] | 0.721 [0.705, 0.740] | 0.784 | 0.832 |
| frozen SSL, d512_L8 | 0.692 [0.666, 0.711] | 0.739 [0.730, 0.754] | 0.748 [0.745, 0.754] | 0.789 | 0.827 |
| frozen SSL, d768_L8 | 0.707 [0.682, 0.718] | 0.746 [0.736, 0.764] | 0.754 [0.741, 0.763] | 0.798 | 0.840 |
| SSL fine-tuned, d128_L4 | 0.611 [0.583, 0.653] | 0.701 [0.674, 0.745] | 0.730 [0.717, 0.750] | 0.830 | 0.896 |
| SSL fine-tuned, d256_L8 | 0.655 [0.625, 0.685] | 0.728 [0.713, 0.759] | 0.742 [0.719, 0.762] | 0.821 | 0.893 |
| SSL fine-tuned, d512_L8 | 0.701 [0.685, 0.715] | 0.756 [0.744, 0.772] | 0.764 [0.752, 0.776] | 0.826 | 0.895 |
| SSL fine-tuned, d768_L8 | 0.713 [0.691, 0.724] | 0.755 [0.747, 0.773] | 0.766 [0.750, 0.779] | 0.823 | 0.893 |
| from scratch, d128_L4 | 0.605 [0.582, 0.630] | 0.652 [0.632, 0.675] | 0.663 [0.650, 0.681] | 0.761 | 0.890 |
| from scratch, d256_L8 | 0.607 [0.587, 0.628] | 0.658 [0.626, 0.687] | 0.670 [0.659, 0.692] | 0.773 | 0.888 |
| from scratch, d512_L8 | 0.609 [0.590, 0.629] | 0.661 [0.640, 0.691] | 0.678 [0.666, 0.695] | 0.772 | 0.887 |
| from scratch, d768_L8 | 0.609 [0.591, 0.621] | 0.666 [0.646, 0.695] | 0.681 [0.673, 0.695] | 0.784 | 0.886 |

Fig 2b, SSL fine-tuned minus from scratch, mean (positive pairs / pairs):

| arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| d128_L4 | +0.007 (4/5) | +0.049 (5/5) | +0.066 (3/3) | +0.069 (1/1) | +0.006 (1/1) |
| d256_L8 | +0.048 (5/5) | +0.069 (5/5) | +0.072 (3/3) | +0.048 (1/1) | +0.005 (1/1) |
| d512_L8 | +0.092 (5/5) | +0.095 (5/5) | +0.087 (3/3) | +0.054 (1/1) | +0.008 (1/1) |
| d768_L8 | +0.104 (5/5) | +0.089 (5/5) | +0.085 (3/3) | +0.039 (1/1) | +0.007 (1/1) |

- Positive pairs over all 20 cells: 59/60. At or below 10k: 51/52. The one negative pair is d128 at 1k.
- 1k lift by width: +0.007 / +0.048 / +0.092 / +0.104 (d128 to d768). 8M lift: +0.006 / +0.005 / +0.008 / +0.007 (single runs).
- d768 levels over the ladder, SSL fine-tuned vs from scratch: 1k 0.713 vs 0.609; 5k 0.755 vs 0.666; 10k 0.766 vs 0.681; 100k 0.823 vs 0.784; 8M 0.893 vs 0.886.
- Label-efficiency multiplier: the number of from-scratch labels needed to reach the SSL series' mean level at 1k, read off the from-scratch mean curve with log-linear interpolation between adjacent rungs. Quote with the bracketing rungs; the two large ones are coarse.

| arch | frozen SSL | SSL fine-tuned |
|---|---|---|
| d128_L4 | 1.6x (1,558 labels, between 1k and 5k; target 0.618) | 1.3x (1,254 labels, between 1k and 5k; target 0.611) |
| d256_L8 | 4.1x (4,147 labels, between 1k and 5k; target 0.652) | 4.5x (4,462 labels, between 1k and 5k; target 0.655) |
| d512_L8 | 14.2x (14,165 labels, between 10k and 100k; target 0.692) | 17.9x (17,890 labels, between 10k and 100k; target 0.701) |
| d768_L8 | 17.7x (17,703 labels, between 10k and 100k; target 0.707) | 20.6x (20,600 labels, between 10k and 100k; target 0.713) |

## 2. Fig 1c and Fig 2a: a frozen encoder with a small readout suffices on 5mC up to 10k labels

Source: report/5mc_lift/stats.json (`lift_frozen_ssl_minus_from_scratch`, `lift_ssl_finetuned_minus_frozen_ssl`); ST1 block "5mC, frozen SSL vs from scratch (stable)"; trainable parameters and step budgets from report/recipes/st5_recipes.md.

Fig 2a, frozen SSL minus from scratch:

| arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| d128_L4 | +0.013 (4/5) | +0.021 (5/5) | +0.026 (3/3) | -0.012 (0/1) | -0.112 (0/1) |
| d256_L8 | +0.045 (5/5) | +0.048 (5/5) | +0.051 (3/3) | +0.011 (1/1) | -0.056 (0/1) |
| d512_L8 | +0.082 (5/5) | +0.078 (5/5) | +0.070 (3/3) | +0.018 (1/1) | -0.060 (0/1) |
| d768_L8 | +0.097 (5/5) | +0.080 (5/5) | +0.073 (3/3) | +0.014 (1/1) | -0.046 (0/1) |

- Positive pairs at or below 10k: 51/52 (the miss is one d128 replicate at 1k). Over all 20 cells: 54/60.
- 1k lift by width: +0.013 / +0.045 / +0.082 / +0.097.
- Where the advantage goes: at 100k -0.012 / +0.011 / +0.018 / +0.014; at 8M -0.112 / -0.056 / -0.060 / -0.046. So: within 0.02 at 100k (positive for the 8-layer models, negative for d128), reversed at 8M for every width.
- d768 levels, frozen SSL vs from scratch: 1k 0.707 vs 0.609; 5k 0.746 vs 0.666; 10k 0.754 vs 0.681; 100k 0.798 vs 0.784; 8M 0.840 vs 0.886.
- SSL fine-tuned minus frozen SSL, paired per replicate (report/5mc_lift/stats.json key lift_ssl_finetuned_minus_frozen_ssl, pooled over widths): 1k +0.003 (14/20); 5k +0.019 (20/20); 10k +0.022 (12/12); 100k +0.045 (4/4); 8M +0.075 (4/4). Reading: level at 1k, fine-tuning ahead from 5k on.
- Trainable parameters, frozen readout: 8,321 / 33,025 / 131,585 / 295,681; end-to-end: 1,228,417 / 8,052,993 / 32,162,305 / 72,327,937. Steps per rung, frozen: 100 / 200 / 400 / 3,920 / 312,500; stable end-to-end: 120 / 600 / 1,200 / 11,760 / 312,500 (the frozen readout gets about a third of the steps at or below 100k).

## 3. Fig 2c and 2d: the fewer the labels, the more width helps (5mC)

Source: report/5mc_lift/stats.json (`levels_vs_width`, the two lift lists at 1k / 5k / 10k, `rise_over_width`); probe from report/supplement/pretraining_probe/stats.json (`selected`, `excluded`).

Fig 2d levels vs width (mean [min, max]):

| series | n | d128 | d256 | d512 | d768 |
|---|---|---|---|---|---|
| frozen SSL | 1k | 0.618 [0.587, 0.640] | 0.652 [0.621, 0.683] | 0.692 [0.666, 0.711] | 0.707 [0.682, 0.718] |
| frozen SSL | 5k | 0.672 [0.638, 0.714] | 0.706 [0.690, 0.735] | 0.739 [0.730, 0.754] | 0.746 [0.736, 0.764] |
| SSL fine-tuned | 1k | 0.611 [0.583, 0.653] | 0.655 [0.625, 0.685] | 0.701 [0.685, 0.715] | 0.713 [0.691, 0.724] |
| SSL fine-tuned | 5k | 0.701 [0.674, 0.745] | 0.728 [0.713, 0.759] | 0.756 [0.744, 0.772] | 0.755 [0.747, 0.773] |
| from scratch | 1k | 0.605 [0.582, 0.630] | 0.607 [0.587, 0.628] | 0.609 [0.590, 0.629] | 0.609 [0.591, 0.621] |
| from scratch | 5k | 0.652 [0.632, 0.675] | 0.658 [0.626, 0.687] | 0.661 [0.640, 0.691] | 0.666 [0.646, 0.695] |

- From scratch over width at 1k: 0.605 to 0.609 (spread 0.005): width buys nothing without pretraining at this budget.
- From scratch over width at 5k: 0.652 to 0.666 (spread 0.014): width buys nothing without pretraining at this budget.
- Note for the caption: SSL fine-tuned at 5k is 0.756 at d512 and 0.755 at d768, so "rises with width" is safer than "monotonic" for that series; frozen SSL is monotonic at both n.

Fig 2c paired lift vs width, mean (positive/pairs):

| lift | n | d128 | d256 | d512 | d768 | rise d768 minus d128 |
|---|---|---|---|---|---|---|
| frozen SSL minus from scratch | 1k | +0.013 (4/5) | +0.045 (5/5) | +0.082 (5/5) | +0.097 (5/5) | +0.084 |
| frozen SSL minus from scratch | 5k | +0.021 (5/5) | +0.048 (5/5) | +0.078 (5/5) | +0.080 (5/5) | +0.059 |
| frozen SSL minus from scratch | 10k | +0.026 (3/3) | +0.051 (3/3) | +0.070 (3/3) | +0.073 (3/3) | +0.046 |
| SSL fine-tuned minus from scratch | 1k | +0.007 (4/5) | +0.048 (5/5) | +0.092 (5/5) | +0.104 (5/5) | +0.098 |
| SSL fine-tuned minus from scratch | 5k | +0.049 (5/5) | +0.069 (5/5) | +0.095 (5/5) | +0.089 (5/5) | +0.040 |
| SSL fine-tuned minus from scratch | 10k | +0.066 (3/3) | +0.072 (3/3) | +0.087 (3/3) | +0.085 (3/3) | +0.019 |

- The rise column is the sentence: the lift grows with width under both readouts, and the growth is largest at 1k and shrinks as labels are added.
- Pretraining-side check (S4): val1 linear-probe AUROC at the selected checkpoint, pretrained vs random encoder: d128_L4 0.718 vs 0.659; d256_L8 0.750 vs 0.686; d512_L8 0.780 vs 0.705; d768_L8 0.791 vs 0.716. Top-1: d128_L4 0.655 vs 0.615; d256_L8 0.682 vs 0.635; d512_L8 0.703 vs 0.638; d768_L8 0.713 vs 0.643. Selected steps: d128_L4 2,280,000, d256_L8 140,000, d512_L8 3,360,000, d768_L8 3,520,000.
- d1024: excluded (base run + min-LR continuation, schedule not comparable (methodology 2026-09-11)); no plateau claim.

## 4. Fig 3: m6A, the fine-tuning lift reproduces above a near-saturated floor; the frozen readout does not

Source: report/m6a_label_efficiency/stats.json (`anchors`, `levels`, both `lift_*` lists, `label_efficiency.rows`, `artifacts`); ST1 blocks "m6A, end-to-end (stable)" and "m6A, frozen SSL vs from scratch (stable)" (footnote [a] = the hollow cell). Metric: AUPR at natural prevalence (12.9% positive) on the full val3 split, 9,110,848 rows.

- Anchors: single-position IPD floor (the centre T) AUPR 0.8643, AUROC 0.9843; reference CNN (fibertools, scored on the same rows) AUPR 0.9654, AUROC 0.9946. Sources analysis/m6a_ipd_floor/stats.json `floor`, analysis/m6a_pilot_vs_floor/stats.json `reference_cnn`.

Levels (Fig 3a); HOLLOW = the artifact cell:

| series, arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| frozen SSL, d128_L4 | 0.775 [0.692, 0.819] | 0.852 [0.847, 0.860] | 0.871 [0.867, 0.874] | 0.919 | 0.941 |
| frozen SSL, d256_L8 | 0.906 [0.853, 0.927] | 0.936 [0.934, 0.937] | 0.942 [0.941, 0.942] | 0.953 | 0.967 |
| frozen SSL, d512_L8 | 0.918 [0.872, 0.939] | 0.942 [0.934, 0.945] | 0.947 [0.946, 0.949] | 0.956 | 0.969 |
| frozen SSL, d768_L8 | 0.906 [0.819, 0.931] | 0.942 [0.940, 0.944] | 0.946 [0.945, 0.947] | 0.953 | 0.971 |
| SSL fine-tuned, d128_L4 | 0.908 [0.861, 0.938] | 0.940 [0.928, 0.949] | 0.948 [0.947, 0.949] | 0.965 | 0.979 |
| SSL fine-tuned, d256_L8 | 0.926 [0.900, 0.939] | 0.943 [0.932, 0.948] | 0.945 [0.933, 0.950] | 0.964 | 0.978 |
| SSL fine-tuned, d512_L8 | 0.926 [0.888, 0.946] | 0.950 [0.937, 0.955] | 0.955 [0.954, 0.956] | 0.965 | 0.979 |
| SSL fine-tuned, d768_L8 | 0.910 [0.831, 0.943] | 0.945 [0.934, 0.953] | 0.956 [0.955, 0.958] | 0.964 | 0.979 |
| from scratch, d128_L4 | 0.856 [0.730, 0.902] | 0.925 [0.920, 0.928] | 0.936 [0.933, 0.937] | 0.958 | 0.976 |
| from scratch, d256_L8 | 0.890 [0.833, 0.916] | 0.933 [0.929, 0.937] | 0.939 [0.935, 0.942] | 0.959 | 0.977 |
| from scratch, d512_L8 | 0.902 [0.848, 0.929] | 0.936 [0.932, 0.939] | 0.933 [0.924, 0.943] | 0.911 HOLLOW | 0.977 |
| from scratch, d768_L8 | 0.897 [0.827, 0.925] | 0.938 [0.935, 0.941] | 0.938 [0.927, 0.944] | 0.955 | 0.977 |

Fig 3c, SSL fine-tuned minus from scratch:

| arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| d128_L4 | +0.053 (5/5) | +0.016 (5/5) | +0.013 (3/3) | +0.007 (1/1) | +0.002 (1/1) |
| d256_L8 | +0.036 (5/5) | +0.011 (4/5) | +0.005 (2/3) | +0.005 (1/1) | +0.000 (1/1) |
| d512_L8 | +0.024 (5/5) | +0.014 (5/5) | +0.023 (3/3) | +0.054 (1/1) HOLLOW | +0.001 (1/1) |
| d768_L8 | +0.013 (5/5) | +0.007 (3/5) | +0.018 (3/3) | +0.009 (1/1) | +0.002 (1/1) |

- Positive pairs over all 20 cells: 56/60; at 1k 20/20. 1k lift by width: +0.053 / +0.036 / +0.024 / +0.013 (largest for d128 because the random init under-trains most in 120 steps; quote per width, never as capacity-ordered). 8M lift: +0.002 / +0.000 / +0.001 / +0.002.
Fig 3b, frozen SSL minus from scratch:

| arch | 1k | 5k | 10k | 100k | 8M |
|---|---|---|---|---|---|
| d128_L4 | -0.081 (0/5) | -0.073 (0/5) | -0.065 (0/3) | -0.039 (0/1) | -0.036 (0/1) |
| d256_L8 | +0.017 (5/5) | +0.003 (4/5) | +0.002 (2/3) | -0.006 (0/1) | -0.010 (0/1) |
| d512_L8 | +0.016 (5/5) | +0.007 (4/5) | +0.014 (3/3) | +0.045 (1/1) HOLLOW | -0.008 (0/1) |
| d768_L8 | +0.009 (4/5) | +0.003 (4/5) | +0.008 (3/3) | -0.002 (0/1) | -0.006 (0/1) |

- 1k, d256 to d768 only: 14/15 positive, lifts +0.017 / +0.016 / +0.009; within 0.015 at 5k and 10k; behind by 0.002 to 0.010 at 100k and 8M (ignore the hollow d512 cell). d128: below from scratch at every rung, -0.081 at 1k.

Label-efficiency multipliers (same rule as 5mC; small because from scratch is near the floor already):

| arch | frozen SSL | SSL fine-tuned |
|---|---|---|
| d128_L4 | 1.0x (1,000 labels, 1k; target 0.775); censored: from scratch already above the target at 1k | 3.4x (3,422 labels, between 1k and 5k; target 0.908) |
| d256_L8 | 1.9x (1,864 labels, between 1k and 5k; target 0.906) | 3.9x (3,888 labels, between 1k and 5k; target 0.926) |
| d512_L8 | 2.1x (2,143 labels, between 1k and 5k; target 0.918) | 3.1x (3,108 labels, between 1k and 5k; target 0.926) |
| d768_L8 | 1.4x (1,433 labels, between 1k and 5k; target 0.906) | 1.7x (1,672 labels, between 1k and 5k; target 0.910) |

- Floor crossing at 1k, per run (derived from data/02_analysis/pred_metrics.parquet rows with split val3, natural, size 1000, against the floor AUPR; not a key in any stats file): frozen SSL 13/20 at or above the floor (below: d128_L4 rep 0 0.692; d128_L4 rep 1 0.819; d128_L4 rep 2 0.805; d128_L4 rep 3 0.796; d128_L4 rep 4 0.762; d256_L8 rep 0 0.853; d768_L8 rep 0 0.819); SSL fine-tuned 18/20 at or above the floor (below: d128_L4 rep 0 0.861; d768_L8 rep 0 0.831); from scratch 16/20 at or above the floor (below: d128_L4 rep 0 0.730; d256_L8 rep 0 0.833; d512_L8 rep 0 0.848; d768_L8 rep 0 0.827). Replicate 0 (the first label chunk) is the hard draw for every series.
- The hollow cell (from scratch, d512, 100k, rep 0; source data/02_analysis/m6a_stable_joint_runs.parquet and _curves.parquet): the val2-accuracy rule selected step 11,760 of 11,760 (the last); val2 AUROC peaked at 0.9947 at step 1,302 and was 0.9911 at the selected step; training loss 0.0000 and val2 loss 0.338 at the selected step against a val2-loss minimum of 0.082 at step 798; val2 accuracy 0.9738 at the loss minimum vs 0.9749 at the selected step. val3 AUPR 0.911 against d256 0.959, d768 0.955 and the SSL-init d512 0.965 at the same rung.
- Regime facts (why the frozen readout is not needed on m6A): the centre-T raw IPD alone ranks val3 at AUROC 0.9843; every other in-window position is between 0.537 and 0.615 (analysis/m6a_ipd_floor/stats.json `per_position_ipd_auroc`). A logistic model on all 30 kinetics features of the window reaches AUPR 0.887 against 0.864 for the centre IPD alone (analysis/m6a_kinetics_context_gap/stats.json `rungs`, 2,000,000-row sample). A sequence-only logistic model scores AUROC 0.746 (analysis/m6a_sequence_shortcut/stats.json). Labels: ipdSummary GMM MM/ML tags, min_ml 200 presumed (m6adata defaults); not semi-supervised-refined (verified 2026-08-26); suspect positives at the reference CNN's t95: t95 = 0.6274; train 21.0%; val1 21.1%; val2 21.0%; val3 21.0% (negatives below 0.6% in every split) (ST3).

## 5. Closing sentence: where the lifts go at 8M

- 5mC, SSL fine-tuned minus from scratch at 8M: +0.006 / +0.005 / +0.008 / +0.007; frozen SSL minus from scratch: -0.112 / -0.056 / -0.060 / -0.046.
- m6A, SSL fine-tuned minus from scratch at 8M: +0.002 / +0.000 / +0.001 / +0.002; frozen: -0.036 / -0.010 / -0.008 / -0.006.

## 6. 5mC IPD floor (reference line in Figs 1c and 2d; the per-position scan is supplement S1)

- Best single window position by raw IPD on full val3 (10,700,024 pos / 32,201,798 neg rows): index 18 (three bases 3' of the C at index 15), AUROC 0.5708. Centre C itself 0.5449. Next best positions: index 13 0.5648, index 16 0.5479. Source analysis/5mc_ipd_floor/stats.json `floor`, `center_ipd`, `per_position_ipd_auroc`.
- Use in the text: from scratch at 1k (0.605 to 0.609) sits 0.035 above it; the frozen d768 readout at 1k (0.707) 0.136 above it.

