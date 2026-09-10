# Recipe grid at n = 5k: selection on val2

200 recipes x 4 archs, SSL and random init each (rep 0 chunk, seed 42, 600 steps, val2 200k rows).

## Frozen-full 5k reference (mean over 5 reps, SSL init, 200 steps, val2 1M rows)

| arch | frozen SSL level (val2, acc-selected) | amp | flips | max_drop |
|---|---|---|---|---|
| d128_L4 | 0.6701 | 0.0048 | 0.240 | 0.0064 |
| d256_L8 | 0.7043 | 0.0055 | 0.434 | 0.0102 |
| d512_L8 | 0.7368 | 0.0047 | 0.434 | 0.0119 |
| d768_L8 | 0.7453 | 0.0062 | 0.509 | 0.0212 |

## Pre-registered gate (flips and max_drop <= frozen, all 4 archs): 2 recipes pass; ranked by mean paired val2 lift

| recipe | archs_pass_prereg | archs_pass_amp | archs_above_frozen | mean_level | mean_rnd_level | mean_lift_sel | mean_vs_frozen | mean_amp | worst_drop | mean_flips |
|---|---|---|---|---|---|---|---|---|---|---|
| h1em4_e3em5_w0.1_top1 | 4 | 2 | 2 | 0.7175 | 0.6383 | 0.0792 | 0.0033 | 0.0052 | 0.0070 | 0.2105 |
| h3em4_e3em5_w0.1_top1 | 4 | 3 | 3 | 0.7187 | 0.6436 | 0.0751 | 0.0046 | 0.0046 | 0.0096 | 0.3026 |

## Amplitude gate (amp and max_drop <= frozen, all 4 archs): 0 recipes pass; ranked by mean paired val2 lift

(none)

## Stable AND above the frozen SSL level in all 4 archs: 0 recipes

(none)

## Highest SSL-init level regardless of stability

| recipe | archs_pass_prereg | archs_pass_amp | archs_above_frozen | mean_level | mean_rnd_level | mean_lift_sel | mean_vs_frozen | mean_amp | worst_drop | mean_flips |
|---|---|---|---|---|---|---|---|---|---|---|
| h3em3_e3em4_w0.3_topall | 0 | 0 | 4 | 0.7326 | 0.6768 | 0.0558 | 0.0184 | 0.0087 | 0.0463 | 0.5526 |
| h3em3_e3em5_w0.3_topall | 1 | 1 | 4 | 0.7321 | 0.6699 | 0.0623 | 0.0180 | 0.0055 | 0.0211 | 0.4539 |
| h3em3_e1em3_w0.3_topall | 0 | 0 | 4 | 0.7317 | 0.6736 | 0.0581 | 0.0176 | 0.0132 | 0.0993 | 0.5855 |
| h3em3_e1em4_w0.3_topall | 1 | 0 | 4 | 0.7316 | 0.6744 | 0.0572 | 0.0175 | 0.0067 | 0.0221 | 0.4408 |
| h3em3_e3em5_w0.1_topall | 0 | 1 | 4 | 0.7311 | 0.6682 | 0.0629 | 0.0169 | 0.0050 | 0.0251 | 0.5658 |
| h1em3_e3em4_w0.1_topall | 0 | 0 | 3 | 0.7308 | 0.6738 | 0.0570 | 0.0167 | 0.0098 | 0.0428 | 0.6645 |
| h3em4_e3em4_w0.1_topall | 0 | 0 | 4 | 0.7306 | 0.6752 | 0.0554 | 0.0165 | 0.0088 | 0.0321 | 0.5197 |
| h3em3_e1em4_w0.1_topall | 0 | 0 | 4 | 0.7302 | 0.6748 | 0.0554 | 0.0161 | 0.0075 | 0.0240 | 0.6250 |
| h3em4_e1em3_w0.3_topall | 0 | 0 | 3 | 0.7284 | 0.6746 | 0.0538 | 0.0143 | 0.0121 | 0.0470 | 0.5921 |
| h1em3_e3em5_w0.1_topall | 0 | 1 | 3 | 0.7284 | 0.6738 | 0.0547 | 0.0143 | 0.0054 | 0.0198 | 0.5395 |
| h1em3_e1em4_w0.3_topall | 1 | 1 | 4 | 0.7283 | 0.6726 | 0.0556 | 0.0141 | 0.0071 | 0.0312 | 0.4145 |
| h1em4_e1em3_w0.3_topall | 0 | 0 | 3 | 0.7277 | 0.6766 | 0.0511 | 0.0136 | 0.0103 | 0.0389 | 0.5789 |

## The early-stopped ladder recipe inside the grid

| recipe | archs_pass_prereg | archs_pass_amp | archs_above_frozen | mean_level | mean_rnd_level | mean_lift_sel | mean_vs_frozen | mean_amp | worst_drop | mean_flips |
|---|---|---|---|---|---|---|---|---|---|---|
| h3em3_e3em4_w0.1_topall | 0 | 0 | 4 | 0.7270 | 0.6725 | 0.0545 | 0.0129 | 0.0086 | 0.0313 | 0.6184 |

## Axis marginals (SSL-init runs, means over the other axes; top_blocks 99 = all)

### head_lr

| value | level | lift | amp | max_drop | pass_amp_frac |
|---|---|---|---|---|---|
| 3e-05 | 0.7141 | 0.0729 | 0.0073 | 0.0186 | 0.18 |
| 0.0001 | 0.7151 | 0.0728 | 0.0071 | 0.0188 | 0.18 |
| 0.0003 | 0.7158 | 0.0726 | 0.0069 | 0.0202 | 0.17 |
| 0.001 | 0.7171 | 0.0736 | 0.0068 | 0.0224 | 0.18 |
| 0.003 | 0.7183 | 0.0747 | 0.007 | 0.0235 | 0.08 |

### encoder_lr

| value | level | lift | amp | max_drop | pass_amp_frac |
|---|---|---|---|---|---|
| 3e-05 | 0.7183 | 0.0682 | 0.0056 | 0.0105 | 0.3 |
| 0.0001 | 0.7174 | 0.0684 | 0.006 | 0.0129 | 0.25 |
| 0.0003 | 0.7173 | 0.0716 | 0.0068 | 0.0178 | 0.16 |
| 0.001 | 0.7157 | 0.0759 | 0.0078 | 0.0249 | 0.06 |
| 0.003 | 0.7117 | 0.0825 | 0.0089 | 0.0375 | 0.01 |

### pct_start

| value | level | lift | amp | max_drop | pass_amp_frac |
|---|---|---|---|---|---|
| 0.1 | 0.7155 | 0.075 | 0.0068 | 0.0208 | 0.16 |
| 0.3 | 0.7167 | 0.0717 | 0.0073 | 0.0206 | 0.15 |

### top_blocks

| value | level | lift | amp | max_drop | pass_amp_frac |
|---|---|---|---|---|---|
| 1 | 0.7151 | 0.084 | 0.0059 | 0.0136 | 0.2 |
| 2 | 0.7131 | 0.0809 | 0.0064 | 0.0165 | 0.18 |
| 3 | 0.7155 | 0.0805 | 0.0065 | 0.0192 | 0.18 |
| 99 | 0.7206 | 0.0478 | 0.0093 | 0.0335 | 0.06 |
