# Fine-tune recipes

## The two recipes (smrt_foundation/config.py; * = differs from the stable recipe)

| field | stable (SSL fine-tuned, from scratch) | frozen (frozen SSL, frozen random) |
|---|---|---|
| name | stable | frozen * |
| freeze_encoder | False | True * |
| head_lr | 0.003 | 0.003 |
| encoder_lr | 3e-05 | 3e-05 |
| weight_decay | 0.02 | 0.02 |
| warmup | 0.3 | 0.1 * |
| batch_size | 512 | 512 |
| max_epochs | 60 | 20 * |
| min_steps | 100 | 100 |
| max_steps | 312500 | 400000 * |
| n_evals | 40 | 40 |
| first_eval_step | 100 | 100 |
| label_smoothing | 0.0 | 0.0 |

Loop: batches drawn with replacement, AdamW with a head group and an encoder group, cosine schedule with warmup, no early stopping; the reported state is the one with the first maximum of AUROC on the selection half.

## Steps, evaluations and batch per rung

| rung | stable: steps / evaluations / batch | frozen: steps / evaluations / batch |
|---|---|---|
| 1k | 100 / 31 / 500 | 100 / 31 / 500 |
| 2k | 120 / 34 / 512 | 100 / 31 / 512 |
| 3k | 180 / 36 / 512 | 100 / 31 / 512 |
| 5k | 300 / 39 / 512 | 100 / 31 / 512 |
| 10k | 600 / 40 / 512 | 200 / 37 / 512 |
| 30k | 1,800 / 40 / 512 | 600 / 40 / 512 |
| 50k | 2,940 / 40 / 512 | 980 / 40 / 512 |
| 100k | 5,880 / 40 / 512 | 1,960 / 40 / 512 |
| 300k | 17,580 / 40 / 512 | 5,860 / 40 / 512 |
| 500k | 29,340 / 40 / 512 | 9,780 / 40 / 512 |
| 1M | 58,620 / 40 / 512 | 19,540 / 40 / 512 |
| 3M | 175,800 / 40 / 512 | 58,600 / 40 / 512 |
| 5M | 292,980 / 40 / 512 | 97,660 / 40 / 512 |

## Parameters per width

| width | encoder | head | trained, stable | trained, frozen |
|---|---|---|---|---|
| d128_L4 | 1,220,096 | 8,321 | 1,228,417 | 8,321 |
| d256_L8 | 8,019,968 | 33,025 | 8,052,993 | 33,025 |
| d512_L8 | 32,030,720 | 131,585 | 32,162,305 | 131,585 |
| d768_L8 | 72,032,256 | 295,681 | 72,327,937 | 295,681 |

## From-scratch recipe search (5mC)

Grid: learning rate 3e-05, 0.0001, 0.0003, 0.001, 0.003 (head and encoder alike) x weight decay 0, 0.02, 0.1, 0.3 x batch 64, 512; 10,000 steps, first evaluation at step 20; rungs 1k, 2k, 5k, 10k; three label partitions no arm reads (replicates 25 to 27). The winner has the highest mean selection-half AUROC over the three.

| width | rung | winner | mean selection-half AUROC |
|---|---|---|---|
| d128_L4 | 1k | lr1em3_wd0.3_bs512 | 0.6979 |
| d128_L4 | 2k | lr3em4_wd0.3_bs512 | 0.7494 |
| d128_L4 | 5k | lr3em3_wd0.1_bs512 | 0.7554 |
| d128_L4 | 10k | lr3em3_wd0.1_bs512 | 0.7700 |
| d256_L8 | 1k | lr3em3_wd0.3_bs512 | 0.7051 |
| d256_L8 | 2k | lr3em4_wd0_bs64 | 0.7505 |
| d256_L8 | 5k | lr3em4_wd0_bs512 | 0.7592 |
| d256_L8 | 10k | lr1em3_wd0_bs512 | 0.7734 |
| d512_L8 | 1k | lr3em3_wd0.02_bs512 | 0.6992 |
| d512_L8 | 2k | lr3em3_wd0.02_bs512 | 0.7570 |
| d512_L8 | 5k | lr3em5_wd0.1_bs512 | 0.7607 |
| d512_L8 | 10k | lr1em4_wd0.1_bs512 | 0.7777 |
| d768_L8 | 1k | lr3em3_wd0.3_bs64 | 0.7137 |
| d768_L8 | 2k | lr3em3_wd0.1_bs512 | 0.7531 |
| d768_L8 | 5k | lr1em4_wd0_bs512 | 0.7603 |
| d768_L8 | 10k | lr3em5_wd0.3_bs512 | 0.7773 |
