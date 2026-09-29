# Methods facts, working sheet (untracked)

Moved from report/ on 2026-09-29 (report/ holds registered items only). Facts read from configs and code do not depend on the store. One number here is an old-store value: the 5mC floor in section 12 (0.5708); on the corrected store it is 0.6233 (report/results_numbers/anchors.csv). Made by a scratchpad script on 2026-09-14/15, so nothing here is a source for a quoted result.

Written 2026-09-14 from the code, the experiment configs and the ST tables; every fact names its source. Where the Methods draft of 2026-09-11 says something different, the line is marked DRAFT with what the draft says and what is correct. Not a manuscript text: a checklist to write from.

## 1. Data: reads and kinetics

- Reads are PacBio CCS (HiFi) consensus reads; the per-base kinetics used are the BAM tags fi, fp (forward-strand IPD and pulse width) and ri, rp (reverse strand), stored as the 0 to 255 PacBio codec values. Other per-base tags (sm, sx, sa, fn, rn; the per-base quality) are read by the BAM to Zarr step but not used by any model. Source: configs/data.yaml `per_base_tags`, `kinetics_features`; scripts/bam_to_zarr.py.
- Zarr layout: one uint8 CSR store per BAM, `data[total_bases, n_features]` with `indptr[n_reads + 1]`. Source: scripts/bam_to_zarr.py, CLAUDE.md.
- The model input is one strand view at a time: four channels [nucleotide token, IPD, PW, padding flag] per position (float16 on disk, float32 in the loader), tokens A 0, C 1, G 2, T 3, N 4; padding flag 1.0 = padded, 0.0 = real. There is no padding token: padded positions carry token value 0 and zero kinetics and are excluded by the padding channel (attention mask, downsampled mask, normalisation statistics). Source: smrt_foundation/model.py `SmrtEmbedding` docstring and `get_latents`; data.yaml `token_map`.
- No read-quality filter is recorded for the corpus (the converter has an optional mean-quality filter; the store's schema records only normalization raw and reverse_complement true). Source: data/01_processed/ssl_sets/yoran_raw.memmap/schema.json; scripts/zarr_to_memmap_instanceNorm.py `filter_qual`.

## 2. Data: pretraining corpus and its tiling

- Corpus: one Revio library; BAM yoran_kinetics_diploid.bam, instrument REVIO, movie m84108_260128_170854_s1, library 2025_63_sperm_pool2, sample BioSample6, kits 103-496-900 / 103-496-700, read type CCS. Species is NOT recorded in any artifact. DRAFT: "chimp"; confirm from the library metadata before naming the organism. Source: ST3.
- Tiling: each read is cut into ceil(L / 4096) consecutive non-overlapping 4096-base segments, the last one zero-padded and flagged. For every segment two views are written: the forward view (seq, fi, fp) and the reverse view, which is the segment reversed with the sequence reverse-complemented and the reverse-strand kinetics (ri, rp) in that reversed order. Views are separate training examples. Source: scripts/zarr_to_memmap_instanceNorm.py lines 143 to 165; schema reverse_complement true.
- Size: 108,216,320 segments (both views counted) at the time of pretraining; 134,299,648 on disk now. Shards of 16,384 segments, float16, raw codec values (no per-read normalisation was applied to this store despite the script's name). Source: ST3; schema normalization raw; ST2 training rows.
- No held-out split of the corpus; all of it is training data (ds_limit 0). Source: ssl_58 config `ds_limit: 0`, ST4 table A.

## 3. Data: normalisation and sampling

- Normalisation is online in the loader: log1p on the two kinetics channels, then a per-channel z-score with a mean and standard deviation computed once per run over the real (unpadded) positions of a sample of the run's own training data; the token and padding channels are untouched. Source: smrt_foundation/normalization.py `KineticsNorm`.
- Statistics sample. Pretraining: 16,384 segments (about 67M positions) drawn at the start of the run, saved as norm_stats.pt with the checkpoints and reloaded on resume. DRAFT: "a size 1 million sample"; that is the default cap of the class (1,048,576 samples) and applies to fine-tuning, not to pretraining. Source: _shared_train.py line 502 `KineticsNorm(ds, max_samples=16_384)`; normalization.py default `max_samples=1_048_576`.
- Fine-tuning: the statistics are computed on the training chunk of that run (all n windows; the 8M rung uses 1,048,576 of them) and stored in the run's checkpoint, so evaluation reproduces the run's normalisation exactly. val2 and val3 are normalised with the training chunk's statistics. Source: scripts/finetune.py `prepare_data`.
- Masked kinetics in pretraining are set to 0.0 after normalisation, i.e. to the channel mean. Source: model.py `apply_input_mask` on the normalised input (NormedDataset applies the norm before the model).
- Pretraining sampling: the sampler walks the shards in chunks of 2,048 consecutive segments, shuffles the chunk order and the order within each chunk (ChunkedRandomSampler), and every drawn segment is randomly cropped to 512 positions (uniform start). Source: _shared_train.py `NormedDataset`, `ChunkedRandomSampler(normed_ds, 2048)`; config `chunk_size: 2048`, `context: 512`.
- Fine-tuning sampling is different: the whole training chunk is preloaded to the GPU and every batch is drawn with replacement (torch.randint), batch size min(512, n). Source: finetune.py `preload_to_gpu`, `finetune` loop.

## 4. Data: 5mC benchmark

- Libraries: SEQUELII; m64168_200823_191315 (pos), m64168_200820_000733 (neg); one SMRT cell each; kits 101-789-500 / 101-826-100. Reads (pos / neg) 607,872 / 1,904,593; mean read length 8,555 / 8,805 bases bases. Label = the library's status assigned to every window of every read (sample-level labels). Source: ST3.
- Windows: 32 bases centred on each CpG; two rows per site (forward view with fi/fp, reverse view with ri/rp re-indexed to the reverse complement). The C sits at window index 15 of 32. Forward-strand CpGs only (the site is found on the forward read sequence); the reverse view re-indexes ri/rp so they stay aligned to the reverse-complemented sequence. Windows (pos / neg / total) 106,979,430 / 322,307,468 / 429,286,898; sites 214,643,449; windows per read 176 / 169; natural positive fraction 0.249 (every training and evaluation set is drawn class-balanced). Source: ST3; scripts/zarr_to_methyl_memmap_v2.py docstring.
- Split: by read, seed 42, scheme permutation_v1, train 0.70 / val1 0.10 / val2 0.10 / val3 0.10. Rows per split (pos / neg): train 74,823,594 / 225,620,658; val1 10,743,220 / 32,261,026; val2 10,712,592 / 32,223,986; val3 10,700,024 / 32,201,798. Source: ST3.
- Molecules per class in a training chunk: 1k: 3, 5k: 14, 10k: 29, 100k: 290, 8M: 23,174 (first-n rows per class in stored read order; exact counts in the text). Source: ST3.

## 5. Data: m6A benchmark

- Source: fibertools training data, PS00109_2_npy; chemistry sequel_ii_2.2. Label provenance: ipdSummary GMM MM/ML tags, min_ml 200 presumed (m6adata defaults); not semi-supervised-refined (verified 2026-08-26). Negatives are nucleosome-interior A/T (chromatin-biased background), not a uniform sample. Source: ST3; docs/fiberseq_m6a_dataset.md.
- Window: 15 bases in the source, placed at offsets 8-22 of a 32-base row (centre T at index 15); 17 of 32 positions padded and flagged in the mask channel. Frame: windows are in the revcomp frame of the base incorporated opposite the m6A adenine; strand handling done upstream. Kinetics raw 0-255 PacBio codec values (source values * 255); the normaliser applies unchanged. Source: ST3.
- Windows (pos / neg / total) 11,770,451 / 79,386,682 / 91,157,133; natural positive fraction 0.1291; fibers 236,153. Split: by fiber, seed 42, scheme fiber_permutation_v1, train 0.70 / val1 0.10 / val2 0.10 / val3 0.10; fibers per split train 165,308; val1 23,615; val2 23,615; val3 23,615. Suspect positives: t95 = 0.6274; train 21.0%; val1 21.1%; val2 21.0%; val3 21.0% (negatives below 0.6% in every split). Source: ST3.
- Molecules per class at 1k on m6A: 13 positive-carrying and 2 negative-carrying fibers (log 2026-09-01 / plan 09-07; not in a table).

## 6. Encoder

- Embedding: nucleotide token through nn.Embedding(5, d/2); the two kinetics values through nn.Linear(2, d/2); each scaled by sqrt(d); concatenated to d; then LayerNorm(d). DRAFT omits the LayerNorm and says "concatenated and scaled" (the scaling happens before the concatenation). Source: model.py `SmrtEmbedding.forward`.
- Stem (CNNSmallRF): four residual blocks with kernel 3, the last two with stride 2, so 4x downsampling (512 positions to 128 latents in pretraining; 32 to 8 downstream). Each block is GroupNorm, ReLU, Conv1d, GroupNorm, ReLU, Conv1d plus a residual (identity, or a 1x1 strided projection on the stride-2 blocks); GroupNorm with min(d/4, 32) groups; no bias in the convolutions. One Dropout(0.01) on the stem output. Receptive field 27 positions (computed by the model, checked 2026-09-14). The padding flag is max-pooled through the same strides so each latent has a padding flag. DRAFT: "two stride-2 stages of Group-normed convolutions ... 4 residual blocks with kernel size 3 ... receptive field 27": correct; note the ReLU (the transformer uses GELU) and that the dropout is on the stem output, not inside it. Source: model.py `ResBlock`, `CNNSmallRF`.
- Positional encoding: fixed sinusoidal (Vaswani), added to the downsampled latents before the transformer blocks; buffer sized to the training context (128 latents in pretraining, 8 downstream). When an SSL encoder is loaded into the 32-context classifier the buffer is dropped for shape and recomputed; nothing learned is lost. Source: model.py `PositionalEncoding`, `SmrtEncoder.forward`; finetune.py `load_encoder`.
- Transformer: n_layers pre-LayerNorm blocks; each block x = x + Attn(LN(x)); x = x + MLP(LN(x)) (unscaled residuals). Attention: bidirectional scaled-dot-product attention with the latent padding flag as the key mask, QKV and output projections without bias, attention dropout 0.05 during training and 0 at evaluation; no other dropout in the block. MLP: Linear(d, 4d), GELU, Linear(4d, d). No final LayerNorm after the last block: the readout takes the block output directly. Source: model.py `BidirectionalSelfAttention`, `MLP`, `TransformerBlock`.
- Sizes (d_model / layers / heads): 128 / 4 / 2; 256 / 8 / 4; 512 / 8 / 8; 768 / 8 / 12; head dimension 64 throughout. Encoder parameters 1,220,096 / 8,019,968 / 32,030,720 / 72,032,256; autoencoder (encoder + decoder) 1,351,682 / 8,545,282 / 34,129,922 / 76,753,922; classifier (encoder + head) 1,228,417 / 8,052,993 / 32,162,305 / 72,327,937. d1024_L8 (128,024,576 encoder parameters) was pretrained on a non-comparable schedule and is excluded from every figure and claim (ST2 column, methodology 2026-09-11). DRAFT lists 1024/8 in the capacity grid without the exclusion. Source: ST2, ST5.
- Readout: the single latent at index 4 of the 8 (c.shape[1] // 2), i.e. the centre latent, for every probe and classifier. Source: model.py `DirectClassifierSmallRF.forward`, _shared_train.py `_extract_centers`.

## 7. Pretraining (ssl_58, SmrtAutoencoderSmallRF)

- Objective: masked kinetics reconstruction. Mask centres are drawn independently per real position with probability 0.15 and each centre is dilated to a 10-position span (max-pool, kernel 10); spans merge. The kinetics channels are zeroed on the union; the token and padding channels are left intact. Effective masking, measured on 2,048 crops of one pretraining shard through the actual pipeline (analysis/ssl_input_view/stats.json, 2026-09-15): the masked fraction of real positions per crop is 0.801 on average (median 0.805, p5 0.721, p95 0.877; the independent-centre formula gives 1 - 0.85^10 = 0.803); masked runs have median 20 positions (mean 26, p95 64), visible runs median 5; a stem receptive field (27 positions) contains on average 5.3 visible kinetics values and 23 percent of latents see none. 13 percent of crops contain padding and 10 percent are entirely padding (uniform crops of reads' padded last segments), contributing no loss. DRAFT: "masked positions, which occurred with p 0.15 and span 10" reads as 15 percent masking; state the 80 percent. Source: model.py `apply_input_mask`; analysis/ssl_input_view.
- Loss: mean squared error between the decoder's two-channel output and the normalised kinetics, over masked positions only. Source: smrt_foundation/loss.py `MaskedReconstructionLoss`.
- Decoder: ConvTranspose1d(d, d, kernel 4, stride 2, padding 1) + GELU, twice (128 latents back to 512 positions), then Linear(d, 2). Source: model.py `SmrtDecoder`.
- Crops: every drawn segment is randomly cropped to 512 positions (the model's context); the encoder sees 128 latents. Source: section 3.
- Optimiser: AdamW, peak LR 3e-4, weight decay 0.02, gradient clipping at 5.0; bf16 mixed precision under HuggingFace Accelerate, DDP over 8 GPUs (one process per GPU). Source: _shared_train.py `Accelerator(mixed_precision='bf16')`, optimizer block; config `grad_clip: 5.0`.
- Schedule: linear warmup over the first 30,000 steps (3 percent of a 1,000,000-step horizon), cosine to 5 percent of peak (1.5e-5) at step 1,000,000, then constant at that floor until walltime (total_steps 10,000,000 configured; the 96 h walltime is the binding stop). Source: config `pct_start: 0.03`, `schedule_steps: 1000000`, `total_steps: 10000000`; smrt_foundation/optim.py `min_lr_ratio = 0.05`; ST2.
- Batch: per-GPU x 8 = global 512 x 8 = 4096 / 256 x 8 = 2048 / 128 x 8 = 1024 / 64 x 8 = 512. DRAFT: "global batch size of 512" holds for d768 only. Steps per epoch 26,420 / 52,840 / 105,680 / 211,360. Source: ST2.
- Runs: one 96 h job per size on an 8 x H100 node (Gefion); last milestone step 2,400,000 / 4,390,000 / 5,230,000 / 5,700,000; wall-clock hours 96.0 / 95.9 / 96.0 / 95.9; GPU-hours 768 / 767 / 768 / 768. Source: ST2.
- Checkpoint selection: argmax of the val1 linear-probe top-1 over the 10,000-step milestones (auto_best). Selected steps 2,280,000 / 140,000 / 3,360,000 / 3,520,000; hours to selection 91.2 / 3.1 / 61.5 / 59.2; GPU-hours to selection 730 / 25 / 492 / 474; epochs at selection 86.3 / 2.65 / 31.79 / 16.65. d256's selected checkpoint is an early peak (step 140,000 of 4.39M). Source: ST2.

## 8. The linear probe (checkpoint selection)

- Every 10,000 steps: the encoder is frozen and put in eval mode (no dropout); centre latents are extracted for 250,000 windows per class from the CpG train split and 250,000 per class from the probe partition (limit 500,000, balanced); a single nn.Linear(d, 1) is trained with Adam (lr 3e-3), batch 512, 3 epochs, BCE-with-logits; top-1 accuracy at threshold 0.5 and AUROC are reported. A step-0 row gives the random-encoder baseline. Source: _shared_train.py `linear_probe_eval`; config `probe:`.
- Caveat to state: the probe partition at pretraining time was the pre-rebuild two-way `val` partition (config paths `cpg_*_v2.memmap/val`); the four-way split (val1/val2/val3) was built afterwards, and the selection was re-checked on val1 for one milestone (analysis/d768_reprobe_curve). Say "val1" only with that note, or say "a held-out 10 percent read-level partition". Source: ssl_58 config `probe_pos_val`; plan 09-07 limitations; ST4 table A.

## 9. Fine-tuning, all arms (scripts/finetune.py)

- Model: DirectClassifierSmallRF at context 32 = the encoder above plus a head Linear(d, d/2), GELU, Linear(d/2, 1) on the centre latent; BCE-with-logits; label smoothing 0. The `ssl_58_best` init loads the encoder weights only (the head is always freshly initialised); `random` is PyTorch default initialisation of the whole model. Source: finetune.py `build_model`, `load_encoder`; ST5 `head`.
- Optimiser: AdamW, weight decay 0.02, two parameter groups when the head and encoder LRs differ; one cosine schedule with linear warmup (fraction pct_start of the budget) to a floor of 5 percent of peak. No gradient clipping in fine-tuning. bf16 autocast; torch.compile. Source: finetune.py `build_optimizer`, loop; optim.py.
- Budget rule: total steps = clamp(max_epochs x ceil(n / batch), min_steps, max_steps), batch = min(512, n), batches drawn with replacement. Evaluation at 40 geometrically spaced steps from step 100 (or total / 40 if smaller) to the last step, on val2 with 1,000,000 balanced rows; the checkpoint with the best val2 accuracy is kept (an AUROC-selected sibling is also saved for the ST4 cost check). Early stopping on val loss with a patience is available and is OFF (patience 0) in the frozen and stable arms. Source: finetune.py `compute_step_budget`, loop; configs `scaling:`.
- Dropout during fine-tuning: the model is in train mode for every step, so attention dropout 0.05 and stem dropout 0.01 are active, including inside the frozen encoder; evaluation is in eval mode. Source: finetune.py loop `model.train()`, `evaluate` `model.eval()`.

## 10. The three arms (ST5 numbers)

| field | frozen readout | end-to-end stable (SSL fine-tuned and from scratch) | end-to-end early-stopped (supplement only) |
|---|---|---|---|
| experiment | finetune_frozen_full | finetune_stable_joint | finetune_example |
| encoder trained | no (frozen) | yes | yes |
| trainable parameters | 8,321 / 33,025 / 131,585 / 295,681 | 1,228,417 / 8,052,993 / 32,162,305 / 72,327,937 | same as stable |
| head LR / encoder LR | 3e-3 / n/a | 3e-3 / 3e-5 | 3e-3 / 3e-4 |
| schedule | cosine, warmup 10% of the budget, floor 5% of peak | cosine, warmup 30% of the budget, floor 5% of peak | cosine, warmup 10% of the budget, floor 5% of peak |
| budget rule | 20 passes, min 100 steps, max 400,000 | 60 passes, min 100 steps, max 312,500 | 20 passes, min 100 steps, max 400,000 |
| steps at 1k / 5k / 10k / 100k / 8M | 100 / 200 / 400 / 3,920 / 312,500 | 120 / 600 / 1,200 / 11,760 / 312,500 | 100 / 200 / 400 / 3,920 / 312,500 |
| early stop | none (full budget) | none (full budget) | val loss, patience 8 evals, after 10 evals |
| checkpoint | best val2 accuracy | best val2 accuracy | best val2 accuracy |
| partition / walltime per rung | gpu-short / gpu-short / gpu-short / gpu-short / gpu-h200; 02:00:00 / 02:00:00 / 02:00:00 / 02:00:00 / 12:00:00 | gpu-short / gpu-short / gpu-short / gpu-h200 / gpu-h200; 02:00:00 / 02:00:00 / 02:00:00 / 04:00:00 / 12:00:00 | as frozen |

- DRAFT, from-scratch baseline: "encoder used a learning rate of 3e-4 and the head 3e-3" describes the early-stopped recipe. The main-figure from scratch is the stable arm's random init: head 3e-3, encoder 3e-5, warmup 30 percent, 60 passes, no early stop, checkpoint by val2 accuracy; the same arm and same runs' configuration as SSL fine-tuned, differing only in the initialisation. The recipe was selected on val2 at n = 5k for the SSL init (recipe grid, analysis/5mc_recipe_grid_selection) and is known to under-train a random encoder at 100k by about 0.02 AUROC (negative_results 2026-09-10).
- DRAFT, frozen readout: "identical optimizer, schedule, and budget as the from scratch run" is false under the 09-10 decision: warmup 10 percent, 20 passes, 100 / 200 / 400 / 3,920 / 312,500 steps, i.e. about a third of the stable budget at or below 100k. The frozen readout's total learnable parameters 8,321 to 295,681 are right. "(see figure 5)" is now supplement S3.
- The m6A arms (m6a_frozen_full, m6a_stable_joint, m6a_grid_2_2) use the same recipes on the m6A data; their only additions are the natural-prevalence val3 prediction dumps for every replicate. Source: ST5 m6A columns.

## 11. Replication and pairing

- Replicate r of train size n takes, from each class, the n/2 rows starting at row offset r x n in stored shard order, and uses seed 42 + r (data order, initialisation of new parameters, batch draws). Consecutive replicate chunks are therefore disjoint with an unused gap of n/2 rows between them. DRAFT: "replicates drawn from adjacent blocks" is not exact; "disjoint blocks" is. Source: finetune.py main (`subset_offset = rep * train_size`, `seed = 42 + rep`); dataset.py `LabeledMemmapDataset(offset=...)` (offset skips rows of EACH class; the limit is split n/2 per class).
- Both initialisations, and all three arms, share the chunk and the seed for a given (n, r), because the rule lives in finetune.py and the data paths and ladder are identical across the configs; that is what makes the lifts paired, within an arm (SSL fine-tuned minus from scratch) and across arms (frozen SSL minus from scratch). Source: finetune.py; configs.
- Stored order is the read order of the source file as converted, not a shuffle; for the 5mC HiFi BAMs (unaligned CCS reads) that is the instrument's ZMW order of one SMRT cell, so a chunk is a block of consecutive molecules. Block check: the single-position IPD floor is 0.570 / 0.579 / 0.583 AUROC on start / middle / end blocks (log 2026-09-04). Source: zarr_to_methyl_memmap_v2 (sequential read walk); plan 09-07.
- Replicates per rung 5 / 5 / 3 / 1 / 1; the pairing statistic is the mean paired difference with min to max whiskers and the count of positive pairs. Source: ST5; figure scripts.

## 12. Evaluation

- Split roles: train for fine-tuning chunks and probe fitting; val1 for the pretraining probe and SSL checkpoint selection (with the section 8 caveat); val2 for in-training evaluation and checkpoint selection within a run (and recipe selection); val3 scored once per finished run and never used to select anything. Source: ST4 table A.
- 5mC endpoint: val3 AUROC of the selected checkpoint on 1,000,000 class-balanced rows (500,000 per class). The evaluator's `--limit` is documented as a per-class cap but the loader splits the limit across the two classes; 500,000 per class is what runs. Source: scripts/ft_eval.py `--limit` default 1_000_000; dataset.py limit split; ST4 table B.
- m6A endpoint: AUPR at natural prevalence on the full val3 split (val3 1,176,515 / 7,934,333), from a prediction dump per run; AUROC secondary. Source: ST4 table B.
- Floors: 5mC, rank full val3 by the raw codec IPD at the best single window position (index 18), AUROC 0.5708; m6A, the centre-T IPD, AUPR 0.8643 / AUROC 0.9843. Reference line (m6A): the fibertools CNN scored on the same rows, AUPR 0.9654 / AUROC 0.9946. Source: ST4 table B; analysis/{5mc,m6a}_ipd_floor, m6a_pilot_vs_floor stats.json.
- Selection costs measured (ST4 table C): the best-AUROC pretraining milestone exceeds the selected one by at most 0.0008 probe AUROC; at n = 1k the AUROC-selected fine-tune checkpoint beats the accuracy-selected one on val3 by 0.001 to 0.010 mean AUROC depending on the arm. Source: ST4.

## 13. Compute

- Pretraining: Gefion DGX SuperPOD, one node of 8 x H100 per size, 96 h jobs, DDP with bf16. The d768 run: 5.70M steps in 95.9 h; selected checkpoint at step 3.52M = 59.2 h = 474 GPU-hours = 16.7 epochs of the 108M-segment corpus (an epoch = one 512-crop from every segment). Source: ST2.
- Fine-tuning and evaluation: GenomeDK; one GPU per run; L40S (gpu-short, 2 h cap) for 1k to 10k and for the frozen and early-stopped 100k runs; H200 for the stable 100k runs (4 h allocation) and every 8M run (12 h allocation). DRAFT: "Finetune jobs range from 2 minutes to 20 minutes on a single L40S GPU" is not recorded in any artifact (no wall time in the runs parquet); either drop it or take it from the slurm logs. Source: ST5; configs `resources_by_train_size`.

## 14. Draft corrections in one list

1. Species of the pretraining library: not recorded; confirm before writing it.
2. Pretraining normalisation statistics: 16,384 segments, not a 1M sample (1M is the fine-tuning cap).
3. Masking: mask centres at 0.15 dilated to 10-position spans mask about 80 percent of positions (measured 0.797), in runs of median 21; say so.
4. Embedding: scaled then concatenated, then LayerNorm.
5. Stem: ReLU inside the blocks, GELU only in the transformer; dropout 0.01 on the stem output.
6. Transformer: no final LayerNorm; QKV without bias.
7. Global batch is per size (4096 / 2048 / 1024 / 512), not 512.
8. d1024 is excluded; do not list it as part of the grid without saying so.
9. From-scratch baseline = the stable recipe's random init (encoder 3e-5, warmup 30 percent, 60 passes, no early stop); not encoder 3e-4 with early stopping.
10. Frozen readout: 20 passes, warmup 10 percent, about a third of the stable budget; not "identical schedule and budget"; "figure 5" is S3.
11. Replicate chunks are disjoint blocks at offset r x n per class with a gap, not adjacent blocks.
12. Probe partition: pre-rebuild `val`, re-checked on val1 for one milestone; word "val1" with the caveat.
13. Fine-tuning has no gradient clipping and keeps dropout active in a frozen encoder.
14. Fine-tune job durations: not verifiable from artifacts; drop or source from slurm logs.

## 15. Audit of design choices (2026-09-14): what is evidence, what is inherited, what is known-suboptimal

Status: EVIDENCE = tested in this project and kept on the result; INHERITED = convention never varied; MEASURED = kept with a measured cost; STRUCTURAL = a data or design limitation, not a knob. "Test" = the experiment that would settle it.

| # | choice | status | test |
|---|---|---|---|
| P1 | masking rate: centres at 0.15 dilated to 10-position spans, about 80 percent of positions masked | INHERITED (lineage convention, never varied) | mask-rate sweep 0.3 / 0.5 / 0.8 at d256, probe and 1k frozen readout as the metric |
| P2 | masked kinetics set to the channel mean with no mask indicator | INHERITED; a learned-mask-token variant exists only under the earlier contrastive objective | add a mask channel or learned mask embedding under the autoencoder objective |
| P3 | sequence channel never masked; the pretext is kinetics from sequence plus sparse visible kinetics | decision, untested | joint sequence and kinetics masking, or predicting kinetics residuals from a sequence-only baseline |
| P4 | 512-position random crops of 4096-base segments | INHERITED (128 in ssl_29, 512 since) | context 128 / 512 / 2048 at one size |
| P5 | shallow decoder (two transposed convolutions, linear head) | decision (MAE reasoning), untested | decoder depth 1 / 2 / 4 blocks |
| P6 | one pretraining corpus: one library, one instrument (Revio), one species; no corpus-size scaling | STRUCTURAL | subsample the corpus (10 / 30 / 100 percent) at one size; add a Sequel II corpus to test the chemistry gap in both directions |
| P7 | checkpoint by probe argmax selects 2.65 epochs (d256, 25 GPU-h) to 86 epochs (d128, 730 GPU-h); d256's probe declined after 140k steps | MEASURED but it confounds width with pretraining duration in Fig 3 | fixed-epoch checkpoints across sizes, or selection by downstream val2 at one rung |
| P8 | probe metric = top-1 at 0.5, unseeded 3-epoch fit | MEASURED: best-AUROC milestone within 0.0008 (ST4) | none needed |
| P9 | global log1p z-score, statistics from 16,384 segments; per-read MAD normalisation implemented, not compared in this lineage | INHERITED | per-read vs global normalisation at one size (cheap: fine-tune arms only) |
| A1 | single-nucleotide tokens, locality from the 27-position stem | decision | k-mer or BPE vocabulary at one size |
| A2 | small-RF stem (27) instead of the default stem (107) | reasoned for context 32, not ablated within ssl_58 | default stem at one size |
| A3 | padding invisible as an input: the flag is unused in the embedding, padded positions are token A with kinetics about -3 sd; only the attention key mask sees it; pretraining saw almost no padding; m6A windows are 17 of 32 padding | STRUCTURAL, likely part of why the frozen readout fails on m6A | pad token or mask channel as an input feature; pretraining with random padding; m6A recomputed as full 32-base windows from the BAM |
| A4 | centre-latent readout, no final LayerNorm, head Linear(d, d/2)-GELU-Linear(d/2, 1); no linear-head arm | decision (mid-layer readout and decoder-init explored in the May 2026 F-series, not in the manuscript) | mean-pooled and linear readouts at one rung |
| A5 | fixed sinusoidal positional encoding on the latents | decision | rotary or learned PE at one size |
| A6 | dropout 0.05 attention, 0.01 stem; active inside the frozen encoder during head training | quirk, untested | rerun the frozen arm with the encoder in eval mode (cheap) |
| A7 | width grid at fixed depth 8 with d128 at depth 4; head dimension 64 | decision; the capacity claim is width with one depth confound | d128 at 8 layers, or depth varied at one width |
| F1 | recipe head 3e-3, encoder 3e-5, warmup 0.3, 60 passes | EVIDENCE (200-recipe grid, val2, n = 5k, SSL init) applied beyond its selection: under-trains a random encoder at 100k (-0.02) and d768 at m6A 1k (-0.022) | from-scratch rerun with its own encoder LR (parked, 32 H200-h); m6A 1k with a longer budget |
| F2 | frozen arm budget 20 passes against 60 for the stable arm | decision; the frozen readout wins at or below 10k anyway | frozen arm at 60 passes (cheap) |
| F3 | checkpoint selection by val2 accuracy | MEASURED: 0.001 to 0.010 AUROC cost at 1k (ST4); the Fig 4 artifact cell | re-score the saved AUROC-selected siblings (5mC exists as ft_eval columns; m6A needs natural dumps) |
| F4 | batch 512 with replacement, 40 geometric evaluation points, minimum 100 steps | INHERITED; the m6A 1k under-training (15 of 40 runs still rising at step 120) shows the budget rule is 5mC-tuned | m6A budget scaled to its own val2 plateau |
| F5 | 8M rung capped at 312,500 steps; single run | decision (allocation), convergence not checked | none unless the 8M numbers are argued from |
| F6 | replicates 5 / 5 / 3 / 1 / 1; chunks are consecutive molecules (first-N, offset r x n), single runs at 100k and 8M | decision with the block check | random-sample chunks as a second replicate design at 1k |
| F7 | class-balanced training and 5mC evaluation despite 24.9 and 12.9 percent natural prevalence | decision | natural-prevalence training at one rung |
| D1 | 5mC: one SMRT cell per class, so cell batch is confounded with the label | STRUCTURAL | cross-cell test on a public 5mC set; a mixed library; native genome against bisulfite |
| D2 | 5mC labels are sample-level (every CpG of the methylated library counted as methylated) | STRUCTURAL; purity bound at most 0.15 unmethylated for the d768 1k model (dropped aggregation note) | native genome with bisulfite truth |
| D3 | m6A labels are GMM calls from the IPD itself; 21 percent suspect positives | STRUCTURAL; confirmed-subset bracket (S5, pending) | an m6A set with orthogonal truth |
| D4 | one strand view per example; dual-strand input implemented (n_continuous = 4) but untested here | decision | fwdrev arm at one size |
| D5 | no per-base quality or pass-count feature | decision | add the CCS quality channel |
