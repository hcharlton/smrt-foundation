# Negative Results

## ~2026-02: Normalization Method Does Not Explain Memmap Regression

**Hypothesis:** The accuracy gap between legacy parquet (~80%) and new memmap pipeline (~70%) is caused by different normalization (legacy uses log-Z, new uses ZNorm without log1p).

**Experimental Setup:** Experiment 16 (supervised_16_log1p_znorm). Added log1p to ZNorm to match legacy normalization. Same DirectClassifier architecture, matched LR and ds_limit.

**Observation:** ~70% top-1 accuracy, same as without log1p. No improvement.

**Conclusion:** Normalization is not the cause. The regression was later traced to reverse kinetics misalignment in v1 `zarr_to_methyl_memmap.py`.

## ~2026-03: Contrastive Pretraining (InfoNCE) Does Not Transfer to CpG Classification

**Hypothesis:** Wav2vec 2.0-style contrastive pretraining on masked kinetics produces representations useful for downstream CpG methylation classification.

**Experimental Setup:** Experiment 21 (ssl_21_pretrain). Smrt2VecInputMask with AgInfoNCE loss, d=128, L=4, ctx=4096, p_mask=0.15, 12 epochs on 2M samples. Linear probe evaluation (frozen encoder + shallow head) on labeled CpG data every epoch.

**Observation:** InfoNCE training loss converges normally. However, linear probe accuracy on CpG classification *declines* over training epochs. The more the encoder trains on the contrastive objective, the worse it gets at the downstream task.

**Conclusion:** Three compounding issues: (1) normalization mismatch between SSL and probe data (partially fixable), (2) 128× length mismatch between pretraining context (4096→1024 latents) and probe context (32→8 latents), (3) fundamental task misalignment — InfoNCE teaches position discrimination in cosine-similarity space, which doesn't preserve the actual kinetics signal needed for methylation classification. The targets are layer-normed CNN features that shift during training (moving target problem).

## 2026-03-28: Masked Autoencoder Only Marginally Improves Over Contrastive Pretraining

**Hypothesis:** Direct kinetics reconstruction (MSE on masked positions) forces the encoder to preserve methylation-relevant signal, unlike InfoNCE which operates in abstract cosine-similarity space. This should produce representations that transfer better to CpG classification.

**Experimental Setup:** Experiment 24 (ssl_24_autoencoder). SmrtAutoencoder with shallow decoder (2× ConvTranspose1d + Linear), d=128, L=4, H=4, ctx=128, bs=512, lr=3e-4, p_mask=0.15, mask_size=10, MaskedReconstructionLoss (MSE), 12 epochs. Linear probe evaluation on CpG classification (frozen encoder + shallow head).

**Observation:** Probe accuracy ~62-63% top-1 across epochs. Contrastive model (exp 21/23) achieved ~58%. Supervised baseline is ~80%.

**Conclusion:** Switching from contrastive to reconstruction objective yields only ~4-5 percentage points of improvement. The pretraining objective alone is not the dominant bottleneck. Possible remaining factors: (1) the encoder architecture itself may not learn transferable features at this scale/depth, (2) the unlabeled SSL data (full reads) may not contain enough methylation-discriminative signal for the probe to extract, (3) the linear probe evaluation may be too shallow to exploit the learned representations — full fine-tuning (exp 22) could reveal more. The gap between 63% and 80% suggests pretrained features carry *some* methylation signal but far less than direct supervision provides.

## 2026-03-30: Training on CpG Data Improves but Does Not Close Gap to Supervised

**Hypothesis:** The 16-20pp gap between SSL pretraining and supervised baseline is primarily caused by data distribution mismatch (full reads vs CpG-centered windows). Training SSL directly on CpG data (labels discarded, context=32) should close the gap.

**Experimental Setup:** Experiment 25 (autoencoder on CpG data, ctx=32, 12 epochs) and experiment 26 (contrastive on CpG data, ctx=32, 12 epochs). Both use CpG pos+neg memmap data with labels discarded, KineticsNorm from CpG data, same architecture (d=128, L=4).

**Observation:** Autoencoder probe: ~66% (up from 62% on full reads). Contrastive probe: ~63% (up from 58% on full reads). Both stable across epochs, not improving. 30 minutes training each.

**Conclusion:** Data regime mismatch accounts for ~4-5pp of the gap but not the remaining ~16pp. The improvement is consistent across both architectures, suggesting it's a data effect, not architecture-specific. The SSL objectives themselves (reconstruction and contrastive) produce representations that plateau at ~63-66% linear probe accuracy regardless of data regime. The linear probe may be too strict a test — fine-tuning (exp 22) should be run next to determine if the representations contain non-linearly-separable signal that end-to-end training can unlock.

## ~2026-03: Reducing Pretraining Context Length Does Not Fix Transfer

**Hypothesis:** The transfer failure in experiment 21 is primarily caused by the length mismatch between pretraining (4096 bases) and downstream evaluation (32 bases). Training at context=128 (32 latents after CNN, matching probe) will fix probe accuracy.

**Experimental Setup:** Experiment 23 (ssl_23_shortctx). Same as experiment 21 but with context=128, batch_size=512, max_negatives=1024.

**Observation:** Probe accuracy still declines over training epochs, same pattern as experiment 21.

**Conclusion:** Length mismatch is not the dominant blocker. Task misalignment (contrastive objective vs. classification signal) is likely the primary cause. This motivates the switch to autoencoder pretraining (experiment 24), which directly targets kinetics reconstruction rather than position discrimination.

## 2026-04-27: SimCLR Projection-Head Magnitude Runaway at d_model >= 768

**Hypothesis:** ssl_54's d=768 SimCLR run scales monotonically from d=512. Same architecture family, same hyperparameters, same data — only `d_model` and `n_head` change (head_dim=64 fixed) and `batch_size` halves to 256 for activation memory.

**Experimental Setup:** ssl_54_simclr_grid_yoran/size_d768_L8. SimCLRSmrt with `MLPProjectionHead` (Linear → GELU → Linear, no internal normalization), d_model=768, n_head=12, n_layers=8, ctx=32, batch_size=256, max_lr=3e-4, weight_decay=1e-4, pct_start=0.05, grad_clip=5.0, temperature=0.1, ds_limit=0, epochs=50, yoran dataset. Trained ~970k steps observed.

**Observation:** Two-phase failure.

- **Phase 1 (steps 0 → ~150k): slow magnitude drift.** `embed_z_std` (per-channel std of pre-`F.normalize` projection output) climbed from ~0 to ~50. `grad_norm` stayed bounded at ~0.4 throughout — the `clip_grad_norm_=5.0` threshold never engaged. `probe_top1` peaked at **0.65 in epoch 1** (matching d=512's plateau) then began drifting down.
- **Phase 2 (~step 150k–200k): single-step catastrophic explosion.** `grad_norm` spiked to ~6.5×10¹⁷ then transitioned to **Infinity** for the remaining ~770k steps. `embed_z_std` jumped to ~3.6M and plateaued. `probe_top1` collapsed to **0.50 (random)** and stayed there.

`d=512_L8` with the identical architecture family (only width differs) bumped to z_std ≈ 60 around step 100k and decayed back to ~50, with probe stable at ~0.65. Phase 2 never triggered at d=512.

**Conclusion:** `MLPProjectionHead` without internal normalization is unsafe at `d_model >= 768`. Mechanism: `F.normalize`'s Jacobian scales with `1/||z||`, so as the projection head drifts to high-magnitude outputs the gradient flowing back through the contrastive loss is damped proportionally. The model can't pull magnitudes back down because the very thing that would supply that gradient is what's being damped. Eventually a single batch produces non-finite gradients; `clip_grad_norm_` cannot recover from this (when `total_norm = Inf`, `clip_coef = 5/Inf = 0`, but `0 × Inf = NaN`, so the clip itself can introduce NaNs into the parameters). After that point every forward produces non-finite values and `grad_norm` is pinned at `Inf` permanently — a zombie run.

The failure is **width-dependent and tied to projection-head capacity**: the head has `O(d_model²)` parameters, so d=768's head has ~21× the capacity of d=128's head. Smaller heads can't drift as easily into the high-magnitude attractor. The encoder is briefly capable at d=768 (epoch 1 probe = 0.65 = d=512's plateau), so this is a head-dynamics problem rather than a fundamental encoder-capacity limit.

**Fix tested in ssl_55:**
1. Cause-side: `MLPProjectionHeadLN` with LayerNorm between Linear→GELU on hidden layers and a final LayerNorm after the last Linear (immediately before `F.normalize`). Bounds the per-channel scale of the projection output. LN placement mirrors SimCLR v1 §4.2's BN placement (Chen et al. 2020).
2. Defensive: `_shared_train.py` skips both `optimizer.step()` and `scheduler.step()` when `clip_grad_norm_` returns a non-finite value, with a `nonfinite_skip_count` TB counter. Converts a single bad batch from "permanently corrupts the run" into "one lost step." Should not engage if the LN fix is doing its job.

**Reading:** Wang & Isola, "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere" (ICML 2020). Jing et al., "Understanding Dimensional Collapse in Contrastive Self-Supervised Learning" (ICLR 2022). Chen et al., SimCLR v1 §4.2 and Appendix B (NeurIPS 2020) for the original BN-in-projection-head empirical justification.

## 2026-05-04: All Accelerate-Driven SSL Runs Trained at 1/num_processes the Specified Schedule Horizon

**Hypothesis (implicit, never explicitly tested):** `total_steps=N` in an SSL config produces a cosine schedule that bottoms at global step N.

**Experimental Setup:** Investigation triggered by the ssl_57 1m_v2 collapse (`docs/experiment_log.md` 2026-05-01). 1m_v2 was a single-variable warmup-duration fix (`pct_start: 0.10 → 0.03`) over 1m_v1, motivated by the hypothesis that the long warmup destabilized the moving-target AgInfoNCE training. v2 also collapsed. The shared early-trajectory shape between v2 and the 300k run prompted plotting z_std vs cumulative LR (`report/training_dynamics/ssl57_zstd_attractor/`) to test a shared-attractor reading, which led to inspecting the actual LR schedule. Source-checked `accelerate.scheduler.AcceleratedScheduler.step` (accelerate 1.13.0, default `split_batches=False` path).

**Observation:** `accelerator.prepare(scheduler)` wraps the underlying `LambdaLR` as `AcceleratedScheduler`, whose `step()` method advances the wrapped scheduler by `num_processes` per call:

```python
# accelerate/scheduler.py: AcceleratedScheduler.step()
else:
    # the training dataloader batch size was multiplied by `num_processes`,
    # so we need to do num_processes steps per training step
    num_processes = AcceleratorState().num_processes
    for _ in range(num_processes):
        ...
        self.scheduler.step(*args, **kwargs)
```

With 8 GPUs and `total_steps=1000000`, the cosine bottoms at global step **125,000** (= 1M / 8). The remaining 87% of training runs at `min_lr_ratio × max_lr = 0.05 × 3e-4 = 1.5e-5` — effectively frozen. **Every Accelerate-driven SSL run in the project carries this bug**: ssl_53, ssl_54, ssl_55, ssl_56, ssl_57 (300k, 1m, 1m_v2). The supervised harness already had the fix in supervised_40 (`docs/experiment_log.md` 2026-04-16); the SSL harness never inherited it.

**Conclusion:** Single-line patch — remove `scheduler = accelerator.prepare(scheduler)` from `ssl_57_inputmask_grid_lnhead/_shared_train.py:463`. The raw `LambdaLR` from `get_cosine_schedule_with_warmup` (`smrt_foundation/optim.py:5`) is correct; the training loop's per-step `scheduler.step()` advances it by 1 per global step. Applied to ssl_57 in the 1m_v3 row (`docs/experiment_log.md` 2026-05-04). `ssl_55_simclr_grid_lnhead/_shared_train.py` and `ssl_56_simclr_neighbor_invariance/_shared_train.py` carry the same bug; not patched here because those experiments are not being rerun, but the same one-line removal is needed if either is ever resubmitted.

**Caveat for past SSL interpretations:** ssl_53/54/55/56/57 probe trajectories should be read with the schedule-compression confound. The 300k SSL runs effectively trained at full LR for ~37,500 global steps then idled at 1.5e-5 for the remaining 262,500. Patterns previously interpreted as "stable plateau" (300k probe trajectories), "oscillating without monotone improvement" (ssl_55 d=512), or "still climbing at 300k" (ssl_57 300k probe reading from the user-reported screenshots) were partially the encoder not actually training in the late phase. ssl_57 1m_v3 is the first Accelerate-driven SSL run to test the actual schedule horizon. Cross-experiment "did extending help?" questions across the historical SSL log are confounded by the bug.

## 2026-05-07: yoran Tissue Kinetics Carry No Generalisable Tissue Signal at 50k Labelled Reads

**Hypothesis:** `supervised_52_tissue` overfits because the architecture or preprocessing is suppressing tissue signal in the kinetics. A model-independent sklearn probe with comparable features should at least beat chance on val_s1 if the signal is there.

**Experimental Setup:** `report/probe_tissue_yoran/` — 13 standalone scripts running on a GenomeDK interactive node (`.venv`) against the same `data/01_processed/tissue_sets/yoran_ctx4096/partition.csv` the deep model uses. 10k train / 2k val_s1 / 2k val_s2 subsample, `KineticsNorm(n_continuous=4)` + deterministic centre-crop 4096 → 2048 (matches `_shared_train.py:355-370`). Probe matrix: pooled_summary (25-d: per-channel mean/std/p10/p50/p90 + 5 base frequencies) × binned_summary (16 bins × 4 channels × 2 stats = 128-d) × flat_kinetics (2048 × 4 = 8192-d) crossed with LogisticRegression / RandomForest / HistGradientBoostingClassifier (saga LogReg L2 only on the 8192-d rep). Plus diagnostics: cell-classifier from same features, read-length only, seq-only, raw vs normed, ctx=2048 vs 4096, 8 binary 1-vs-rest, PCA scatter, per-channel densities by tissue and by cell, and a reverse-kinetics alignment EDA via per-base symmetry.

**Observation:**

- Every kinetics-summary representation collapses to chance on validation despite RF / HGB / saga LogReg achieving train top1 = 1.0:
  - pooled (25-d): val_s1 ∈ {0.129, 0.137, 0.132}, val_s2 ∈ {0.136, 0.130, 0.128}.
  - binned (128-d): val_s1 ∈ {0.132, 0.137, 0.129}, val_s2 ∈ {0.131, 0.132, 0.130}.
  - flat (8192-d): val_s1 = 0.134, val_s2 = 0.123.
  Chance is 1/8 = 0.125. Macro-F1 tracks accuracy.
- All 8 binary 1-vs-rest LogReg AUROCs lie in [0.50, 0.57] on both val_s1 and val_s2. No single tissue is meaningfully separable.
- Cell s1 vs s2 from pooled features: LogReg val 0.549 / AUROC 0.555. A weak but real batch effect, not strong enough on its own to explain the failure.
- Read-length only: val 0.142. Seq composition only: val 0.142. Both at chance.
- Raw vs `KineticsNorm`-normed pooled features (HistGB): val_s1 0.131 vs 0.132. Identical to two decimals — normalisation is not destroying signal.
- ctx=2048 (centre-cropped) vs ctx=4096 (full window) (HistGB on pooled summary): val_s1 0.132 vs 0.121, val_s2 0.128 vs 0.116. The full window is *worse*; the centre-crop is not throwing away tissue signal.
- Reverse-kinetics alignment is correct: per-base symmetry test (`results/reverse_kinetics_alignment_per_base.csv`) shows `fp@fwd-C ≈ rp@fwd-G` to within 0.04 raw uint8 units across all four base pairs. The position-level Pearson floor at ~0.15 between `fi[j]` and `ri[j]` (vs ~0.15 for the reversed pairing) is a per-read overall-rate effect, not misalignment.
- Two on-disk anomalies surfaced as side-effects: `partition.csv` has one row with `'val_s1 '` (trailing space, byte 0x20) which silently drops one read from any string-equality filter on `split == 'val_s1'`; and 580 read_names have multiple manifest rows (max 4) so `pl.col('read_name').is_in(train_names)` produces 50,018 rather than the declared 50,000 train rows (val_s1 +3, val_s2 +6). Both detected by `report/probe_tissue_yoran/eda_partition_sanity.py`.

**Conclusion:** The supervised_52_tissue val plateau reflects the data, not the architecture, the preprocessing, or any alignment bug. With a 50k-labelled-read subsample on yoran, the kinetics features at every level of granularity (per-window summary, per-bin summary, per-position) carry no extractable tissue signal that generalises across reads. The deep model is doing exactly what an sklearn probe with the same features does: memorise the training set and predict at chance on validation.

The cell-batch effect exists but is small (cell-classifier val 0.55 vs chance 0.5) and not the dominant blocker. The kinetics shift between the two cells (per-channel mean shift ~0.06 z-score units, see `results/kinetics_means_by_tissue_cell.csv`) is comparable in magnitude to the within-cell between-tissue mean shift, so a global z-score (`KineticsNorm`) leaves the cell shift in the data. A per-cell normalisation step (subtract per-cell channel mean before global z-score) would test whether removing the batch shift exposes more tissue signal, but the probe results suggest the within-cell signal is also weak.

Practical implications:
1. Stop iterating supervised_52 architecture variants on this dataset size — there is no signal to fit.
2. The next viable moves on the tissue task are: scale labelled data (50k → much larger), per-cell normalisation as an A/B, sequence-aware features beyond base composition (k-mer composition, mappability, repeat content), or exploiting which genomic regions the read maps to (the deep encoder sees raw kinetics, not where the read comes from).
3. Two `partition.csv` anomalies should be fixed at the source (`scripts/make_tissue_partition.py` should `.str.strip_chars()` before write; the upstream BAM has duplicate primary records causing the 580 manifest duplicates and either the build script or the partition script should de-duplicate or document the inflation explicitly).

## 2026-05-11: Resume Silently Reset the Cosine Scheduler to last_epoch=-1

**Hypothesis:** `accelerator.load_state(resume_from)` on the ssl_58 / ssl_59 / ssl_60 harness restores enough state (model + optimizer + RNG + progress_state) that a resumed run continues the cosine LR schedule from where the previous run left off.

**Experimental Setup:** `size_d1024_L8_long` was scaffolded as a continuation of `size_d1024_L8` (base run completed 1M-step cosine inside walltime, cosine bottomed at min_lr=3e-6). `resume_from` pointed at `size_d1024_L8/checkpoints/latest/`; `schedule_steps=1_000_000` and `total_steps=10_000_000` were chosen so the resumed run should sit at min_lr for the full 48h.

**Observation:** TB `learning_rate` chart showed the resumed run starting at `global_step=1_000_000` with LR ≈ 0 (-warmup start) and ramping back up to `max_lr=3e-4` over ~30k steps — i.e. the cosine scheduler did a fresh warmup followed by a new cosine cycle, NOT a flat tail at min_lr.

**Conclusion:** `_shared_train.py` only registers `progress_state` with `accelerator.register_for_checkpointing(...)`, never the scheduler (the AcceleratedScheduler wrap was removed 2026-05-04 to fix the step-multiplier bug, and nothing replaced the checkpointing path). `accelerator.save_state` therefore never persists `scheduler.state_dict()` and `accelerator.load_state` cannot restore it. The freshly-constructed `LambdaLR` has `last_epoch=-1`; on the first `scheduler.step()` of the resumed loop it advances to 0 and re-enters warmup. `progress_state.global_step=1_000_000` only governs the outer-loop bookkeeping and TB step axis, hiding the misalignment.

**Patched** in `_shared_train.py` for ssl_58, ssl_59, ssl_60: after `accelerator.load_state`, replay `scheduler.step()` `progress_state.global_step - (scheduler.last_epoch + 1)` times so the scheduler's internal step count matches the outer loop's. Cheap (~1s at 1M steps). Works for both old checkpoints (no scheduler.bin on disk) and any future checkpoint format. Also extends the resume log line to print `scheduler.last_epoch` and `get_last_lr()` so the alignment can be verified at job start without waiting for TB.

**Practical implications:**
1. The d=1024_L8_long run was producing a warm-restart-with-new-cosine, not the intended min_lr tail. Job killed and re-submitted after the patch.
2. Any other resumed runs on the ssl_58 / ssl_59 / ssl_60 harness *before* this patch had the same silent corruption. ssl_58 base runs that resumed across walltime boundaries (the `_long` variants were fresh-start, so unaffected; the per-checkpoint `resume_every_steps` mechanism inside a single sbatch is also unaffected — only cross-job resumes hit this) were the at-risk pattern. Audit before treating any of those probe trajectories as a single coherent schedule.

## 2026-07-07: ds_grid_v3 Built Its Optimizer After torch.compile, Silently Emptying Name-Based Param Groups

**Hypothesis (implicit):** In `scripts/ds_grid_v3.py`, the treatment optimizers that split parameters by name -- `lpft_lldr`'s layer-wise-LR-decay groups and the `head_lr != encoder_lr` decoupled-LR path -- actually receive the parameters their name filters select.

**Experimental Setup:** Post-hoc analysis of the F-series result CSVs (`report/finetune_analysis/`), triggered by `lpft_lldr` scoring best_acc ~0.50 at every one of its 30 arch/init/size cells (`supervised_53_finetune_revamp/lpft_lldr/results.csv`). `ds_grid_v3.train_one_combo` calls `model = torch.compile(model)` (ds_grid_v3.py:765) and *then* `_build_optimizer(model, ...)` (ds_grid_v3.py:773). The optimizer builders match parameters by name: `_is_head_param` checks `name.startswith('head.')`; `_opt_lldr` groups on `encoder.blocks.{i}.`, `encoder.embed.`, `encoder.cnn.` etc.

**Observation:** `torch.compile` returns an `OptimizedModule` whose `named_parameters()` prefixes every name with `_orig_mod.`. Verified directly:

```
uncompiled: total=57 head-matched=4 | sample=encoder.embed.nuc_embed.weight
compiled  : total=57 head-matched=0 | sample=_orig_mod.encoder.embed.nuc_embed.weight
```

Consequences, both confirmed:

- **`lpft_lldr`:** every LLDR group (head, each transformer block, embed/cnn base) matched 0 of 77 params. `torch.optim.AdamW` accepts all-empty param groups and `.step()`s without error, so *zero parameters were ever updated*. The model sat at random init -> best_acc ~0.50 across the entire grid. This is not evidence about LP-FT or layer-wise LR decay; the method was never run.
- **Decoupled LR (`supervised_54` sane_lr):** the `head_lr != encoder_lr` branch put 0 params in the head group and ALL params in the encoder group. So the head did not get its own LR -- everything trained at the single `encoder_lr`. "sane_lr (head 3e-3 / enc 3e-4)" was really uniform 3e-4; "current_lr (head 3e-3 / enc 3e-3)" hit the equal-LR `else` branch (`model.parameters()` at max_lr) and was uniform 3e-3.
- **Unaffected:** `supervised_53` midlayer / decoder_init / recipe_match used the default `head_lr == encoder_lr`, so they fell through to the `else` branch's `model.parameters()` (name-agnostic) and trained normally. Only the name-based optimizer paths were corrupted.

**Conclusion:** Two F-series conclusions must be rewritten. (1) `lpft_lldr`'s collapse is a harness bug, not a method failure -- discard it. (2) `supervised_54`'s "decoupled LR wins" is really "uniform LR 3e-4 beats uniform 3e-3 at d768" (lower LR = less late-run overfitting); the head/encoder decoupling never engaged, so the genuinely-decoupled recipe remains untested.

**Fix:** `scripts/finetune.py` builds the optimizer on the *uncompiled* model, then compiles (`torch.compile` shares the same Parameter objects, so grads still flow). This is why the clean rewrite is a correctness fix, not only a simplification. General rule for this codebase: any code that groups parameters by `named_parameters()` name must run before `torch.compile`, or must strip the `_orig_mod.` prefix. `state_dict()` saving already handles this via the `_orig_mod` unwrap in the training loops; the optimizer path did not.

## 2026-08-31: SSL Joint Finetuning Is Net Harmful at n=1k; d128_L4 Shows Negative Transfer at Any Tested LR

**Hypothesis:** the SSL-init lift from the finetune_example grid extends below n=10k for every architecture (pre-registered in the 2026-08-31 low-n extension log row, by analogy with the m6A n=1k result).

**Experimental Setup:** grid low-n extension (2 inits x 4 archs x n {1000, 5000}, shared recipe head 3e-3 / enc 3e-4), plus two mechanism probes on identical subsets (report/5mc_lown_frozen_probe, report/5mc_finetune_feature_drift) and an in-pipeline frozen-encoder anchor (finetune_lown_frozen: freeze_encoder true, d128+d768, ssl init, same trainer/fteval path). All endpoints = fteval val3 AUROC, balanced 1M rows.

**Observation:** d128_L4 ssl lands BELOW random at both sizes (-0.023 at 1k, -0.022 at 5k) while d256-d768 gain +0.061..+0.098. The frozen anchor restores a positive d128 lift (0.6245 at 1k vs random-ft 0.5829; 0.6810 at 5k vs 0.6645) and the feature-drift probe shows why: ~9 effective steps of joint training cut d128's frozen-probe AUROC 0.619 -> 0.566 at 0.5% weight drift (functional distortion from the random head's gradients at near-peak LR), while d256/d512 break even and d768 gains. Surprise beyond the pre-registration: at n=1k the frozen anchor beats joint finetuning for d768 TOO (0.7013 vs 0.6891); by 5k joint FT overtakes for d768 (0.7445 vs 0.7348) but not d128.

**Conclusion:** the rejected claim is "SSL + shared joint-finetune recipe helps everywhere": at n=1k, freezing the encoder is the best available recipe for both tested capacities, and d128's joint-FT deficit is recipe-induced feature destruction, not absent feature signal. Also: the local logistic probe UNDERSTATES the in-pipeline frozen anchor (0.614/0.664 vs 0.6245/0.7013 - trained MLP head vs sklearn linear head), which had flipped the d768@1k comparison; anchor numbers must come from the pipeline (the reason the two-implementation design gated on this run). Grid numbers stay the fixed-recipe comparison; the report gets the frozen anchor as the low-n reference line.

## 2026-08-31: Uniform 3e-4 Does Not Rescue d128 at Low n (LR Is Not the Whole Story)

**Hypothesis:** the d128 low-n instability is an LR problem: uniform 3e-4 (the recipe that genuinely won supervised_54's uniform-LR comparison) should stabilize the ssl-d128 runs and restore a positive lift, per the CPU diagnostic where it reached 0.623 smoothly (LR-sensitivity log row 2026-08-31).

**Experimental Setup:** finetune_lown_sane_lr - one factor changed vs finetune_example (max_lr = head_lr = encoder_lr = 3e-4), 4 archs x 2 inits x n {1000, 5000}, lifts within-recipe, fteval val3.

**Observation:** d128@1k lift is NOT rescued: -0.0513 (0.5940 -> 0.5427), nominally worse than baseline's -0.0234; d128@5k -0.0215 (unchanged). The GPU ssl-d128@1k trajectory still oscillates and val loss inflates 0.73 -> 0.87 from step 9, early-stopping at step 14 with best val2 AUROC 0.567 - far from the CPU run's smooth 0.623 under the same config and seed. The runs do NOT share a batch sequence (torch.randint draws from device-specific RNG streams) or precision (fp32 vs bf16 autocast), so identical-seed agreement was never guaranteed. Non-d128 lifts are within +-0.016 of baseline in both directions (d768@1k +0.1027 vs +0.0976). Secondary observation: accuracy-based checkpoint selection costs 1-3pp AUROC at n=1k (acc-selected 0.540 vs auroc-best 0.567 on this run).

**Conclusion:** rejected - lowering the LR reduces but does not eliminate the ssl-d128 low-n instability; single runs of a still-unstable process disagree across batch-sequence draws, which is exactly what the CPU-vs-GPU flip demonstrates. The only recipe that reliably held d128's features is freezing (see the entry above). If the residual instability is ever chased: an fp32/no-autocast arm and seed repeats (needs a --seed knob; RNG is device-bound) would separate precision from draw variance; not scheduled - freeze covers the report's needs.

## 2026-09-01: Replicates Quantify the Low-n Instability; the m6A d128@10k Negative Cell Does Not Replicate

**Hypothesis:** (follow-up to both 2026-08-31 entries, whose "single runs of a still-unstable process disagree across draws" was itself a single-run inference) with 5/5/3 replicates at n {1k, 5k, 10k} - each rep a disjoint train chunk + seed 42+r, inits paired per chunk - the single-run conclusions should hold in sign, and any single-run cell that flips is draw noise.

**Experimental Setup:** finetune_example + m6a_grid_2_2 replicate arms (log rows 2026-09-01); paired per-rep lifts from the per-rep fteval val3 rows; ft_metrics.parquet 264 rows.

**Observation:** what replicated and what did not. HELD: every non-d128 5mC paired lift is positive (39/39 pairs) and every m6A paired gap is positive on the balanced metric (52/52); d128's 5mC negative transfer holds 4/5 at both 1k and 5k. DID NOT HOLD: one 5mC d128 draw per size flips positive (+0.031 at 1k), so "negative at any tested LR" is a 4-of-5-draws statement, not a certainty; the m6A d128@10k cell (-0.0065 AUPR, the 40-combo grid's only negative endpoint) is rep 0's draw - reps 1/2 flip positive, so that cell is draw noise, not negative transfer. Quantified instability: ssl-d128 val3 AUROC sd 0.091 (range 0.18) at 10k on 5mC - the instability is not confined below 10k. Accuracy-selection cost re-measured across 40 replicate runs: mean +0.009 (random) / +0.003 (ssl) AUROC forgone, max +0.034, consistent with the single-run 1-3pp estimate.

**Conclusion:** the deferred "seed repeats" item is closed by the replicate design (one knob covers draw + training noise; --seed/--subset-offset overrides remain for a decomposition arm if ever needed). Report language updated: d128 negative transfer is "in 4 of 5 draws"; the m6A grid has NO replicable negative cell; every replicated SSL-vs-random comparison outside 5mC-d128 is sign-consistent.

## 2026-09-07: The Frozen Readout Is Not a Single Manuscript Recipe (Rejected Above 10k)

**Hypothesis:** (the B arm of the 2026-09-04 batch) trained to its full step budget with no early stop, the frozen readout (encoder fixed, head trained) would match or beat the landed joint recipe at every train size, giving one recipe for the whole ladder on both benchmarks and removing the oscillating joint recipe from the manuscript.

**Experimental Setup:** finetune_frozen_full and m6a_frozen_full (log rows 2026-09-04): both inits, 4 archs, the five-size ladder, replicates 5/5/3/1, patience 0, same chunks and seeds as the landed grids; endpoints from the per-rep fteval val3 rows (5mC) and, for m6A, the balanced fteval rows as the interim stability measure (the natural-prevalence AUPR endpoint is pending the pred dumps). Comparison per (arch, size, rep) against finetune_example / m6a_grid_2_2.

**Observation:** 5mC: frozen-ssl beats joint-ssl only at n <= 5k, and mainly at d128 (+0.043 at 1k, +0.039 at 5k, 5/5 reps; d768 +0.005, d256 -0.003..-0.012); at 10k the 8-layer archs are behind (-0.008), at 100k behind by 0.03-0.08 and at 8M by 0.05-0.12, 0/8 frozen wins. m6A (balanced AUROC): frozen below joint in 120/120 cells, from -0.014 (ssl, 1k) to -0.002 (8M). The full-budget schedule changed the frozen numbers by at most +0.016 vs the early-stopped anchor, so this is not a budget artifact. What held: the frozen readout halves the within-cell spread on 5mC, removes the d128 negative transfer (paired lift +0.036 / +0.056 at 1k / 5k), and its paired SSL lift is positive in 59/60 (5mC) and 60/60 (m6A) replicated cells, persisting at 8M (+0.035..+0.061 5mC) where the joint lift has decayed to +0.003.

**Conclusion:** a fixed encoder cannot use labels beyond a few thousand examples, so the frozen readout is the low-n anchor and the clean feature-quality comparison (SSL features vs random features under one head), not the ladder-wide recipe. The manuscript recipe for the full ladder has to be a joint recipe that does not oscillate, which is what finetune_recipe_grid searches; until it lands, the headline model-size figure carries both the early-stopped joint series and the full-budget frozen series, labelled as such. The persistent frozen lift at 8M must be described as feature quality, never as label efficiency.

## 2026-09-07: The m6A "From Scratch Below the No-Model Floor at n=1k" Result Is One Hard Draw (interim, 72/80 dumps)

**Hypothesis:** (m6a_grid_2_2 log row 2026-09-01, single run per cell) at n=1k every random-init end-to-end model sits below the 0.864 natural-prevalence AUPR floor and every SSL-init model above it, so pretraining is "the difference between failing and clearing the floor at every model size".

**Experimental Setup:** the replicate natural-prevalence val3 dumps of m6a_grid_2_2 (analysis.replicate_preds retrofit, 72 of 80 landed) collected by scripts/pred_collect.py into data/02_analysis/pred_metrics.parquet on 2026-09-07 09:38; per-(arch, rep) AUPR at 1k read directly from the parquet (report/tables/make_tables.py, report/m6a_label_efficiency/plot.py).

**Observation:** rep 0 (chunk offset 0) is the only replicate below the floor, for every architecture: random 0.801 / 0.840 / 0.843 / 0.849 (d128..d768) on rep 0 versus 0.893-0.918 on reps 1-4. The SSL cells are lower on rep 0 too (0.875-0.906 vs 0.913-0.947), so the chunk is common-mode hard, which the pairing absorbs: paired lift +0.027 (d128, 5/5), +0.034 (d256, 5/5), +0.044 (d512, 2/2), +0.042 (d768, 5/5). Replicated 1k means: from scratch 0.880-0.891, SSL 0.910-0.933.

**Conclusion:** rejected as a general statement. Both inits clear the floor on four of five label draws; the SSL init clears it on all five. The paired lift at 1k is +0.03..+0.04 AUPR (17/17 positive), about half the rep-0 gaps of +0.05..+0.07 that the single-run grid reported. Manuscript wording: "SSL models sit above the no-model floor on every draw; from scratch drops below it on the hardest draw". The remaining 8 dumps (d512 reps 2-4 at 1k and 5k) and the frozen arm's endpoint are still pending and may move the d512 numbers.

**Addendum 2026-09-07 (m6A endpoint landed):** on the pre-registered m6A endpoint (natural-prevalence val3 AUPR, per-rep dumps) the frozen readout is below joint FT in 120/120 paired cells, -0.049 at 1k and still -0.016 at 8M, and frozen-ssl d128 sits below the no-model floor at 1k in all five reps (0.775 vs 0.864; the 8-layer archs clear it, 0.906-0.918). The rejection therefore holds on both benchmarks and, on m6A, at every size. The frozen paired lift itself is the project's largest (+0.08..+0.16 AUPR at 1k, 60/60 positive) and remains a feature-quality statement.

## 2026-09-10: The Stable Recipe's Random Init Is Not a Ladder-Wide From-Scratch Baseline (Under-Trains at 100k)

**Hypothesis:** (finetune_stable_joint log row 2026-09-08) the stable recipe's random init (head 3e-3, encoder 3e-5, warmup 0.3, patience 0, 60 epochs) would serve as a from-scratch baseline that is not early-stopped and could replace the early-stopped baseline (encoder 3e-4, patience 8, 20 epochs) in the main figures; the expectation flagged to watch was under-training at 100k / 8M.

**Experimental Setup:** finetune_stable_joint vs finetune_example, random init, same chunks and seeds, paired per (arch, size, rep) on val3 AUROC from data/02_analysis/ft_metrics.parquet; trajectories and selection steps from finetune_stable_joint_{runs,curves}.parquet (analysis/5mc_stable_joint_eval). m6A twin from pred_metrics.parquet (natural-prevalence val3 AUPR).

**Observation:** 5mC, stable minus early-stopped from scratch: 1k +0.013 / +0.014 / +0.025 / +0.020 (d128..d768; 4/5, 3/5, 4/5, 4/5), 5k and 10k within 0.03 with mixed signs, 100k -0.025 / -0.019 / -0.024 / -0.022 (0/4), 8M -0.002..-0.005 (0/4). Frozen SSL against this baseline is +0.011..+0.018 at 100k for the 8-layer archs, against the early-stopped baseline -0.006..-0.008: the rung at which from scratch overtakes the frozen readout moves from 10k-100k to 100k-8M purely through the baseline recipe. m6A: the same random init is 0.007-0.014 below the early-stopped series at 10k (1/12 positive), 0.028 below at d128@1k (4/5 runs still rising at step 120), and its d512@100k cell is an accuracy-selection artifact (0.911 AUPR; the AUROC-selected checkpoint at step 1,302 of 11,760 scores 0.9945 balanced AUROC vs 0.9910).

**Conclusion:** an encoder LR selected for the SSL init at 5k is too small to train a random encoder at >= 100k inside the ladder budget, so the stable arm's random init is a fair from-scratch comparison only at <= 10k. The main figures keep the early-stopped from scratch (the stronger baseline at >= 100k and within 0.01 of the best of 200 recipes at 5k); the stable random init goes to the supplement as the early-stop-cost check (0.01-0.025 at 1k, about 0 at 5k / 10k). Any sentence about where from scratch overtakes the frozen readout names the baseline recipe. The frozen-beats-from-scratch statement at <= 10k is unaffected: 51/52 paired cells positive against either baseline.

## 2026-09-10: The Stable Recipe Transfers to m6A Except at d768@1k; Its 120-Step 1k Budget Under-Trains on m6A

**Hypothesis:** (m6a_stable_joint log row 2026-09-08) selected on 5mC val2 at n=5k only, the stable recipe would keep its 5mC properties on m6A (paired lift positive at every rung, no negative cells) and stay within ~0.01 AUPR of the early-stopped SSL fine-tuned series at 1k, removing the early-stop caveat from the m6A end-to-end series at no cost.

**Experimental Setup:** m6a_stable_joint vs m6a_grid_2_2 and m6a_frozen_full, natural-prevalence val3 AUPR per replicate dump (pred_metrics.parquet, 120 dumps per arm), paired on chunk + seed; still_rising and selection steps from m6a_stable_joint_runs.parquet (analysis/m6a_stable_joint_eval).

**Observation:** within 0.01 of the early-stopped SSL fine-tuned at 1k for d128 / d256 / d512 (-0.002 / +0.001 / -0.007) but -0.022 at d768 (1/5 reps ahead; rep 0 0.831 vs 0.906, below the 0.864 floor; val2 AUROC 0.977 vs 0.987), and within 0.01 at every cell from 5k up. 15 of the 40 runs at 1k were still rising at the final step 120 (11 random, 4 ssl). Stable paired lift at 1k +0.053 / +0.036 / +0.024 / +0.013 (20/20 positive) with the capacity order reversed relative to the early-stopped arm (+0.027 .. +0.042, d768 largest), because the from-scratch side is under-trained most at d128. Two stable-SSL cells at 1k sit below the floor (d128 and d768, both rep 0); the early-stopped SSL series had none.

**Conclusion:** the shortfall has one cell and one cause: 120 steps at encoder 3e-5 are not enough for the largest model, nor for a random encoder, on m6A at 1k, and the 60-epoch budget rule was set on 5mC. Not rerun (no new arms before the hand-in). The m6A end-to-end SSL series can be drawn from either recipe: the stable one buys the no-early-stop caveat at the cost of 0.02 at d768@1k and the floor sentence. The m6A lift at 1k is quoted per arch and never as capacity-ordered; the 5mC capacity ordering (frozen and stable, d768 largest) is the SimCLRv2 statement.

## 2026-09-11: The Capacity Plateau at d768 Is Withdrawn; the d1024 Run Cannot Test It

**Hypothesis:** (log rows 2026-05-08 and 2026-05-11, ssl_58 d1024_L8 and its continuation) one tier wider than d768 would show whether representation quality keeps improving with width; the 09-07 figure set read its probe number (0.784 vs 0.791 for d768) as a plateau at d768 (claims ledger C5).

**Experimental Setup:** d1024_L8 was a 1M-step cosine base run followed by a min-LR continuation; the first two continuation attempts trained a fresh warmup and cosine because of the scheduler-reset bug (negative_results 2026-05-11) and were killed, the third ran the tail to 3.1M steps. The other four sizes are single cosine runs of 2.4M to 5.7M steps. Probe numbers from ssl_runs / ssl_probe_curves.parquet.

**Observation:** the selected d1024 checkpoint (step 2.93M, in the tail) scores 0.784 val1 probe AUROC and 0.709 top-1, below d768 (0.791 / 0.713) by about the probe's own run-to-run noise (0.01, unseeded fit). The tail added nothing over the base run's end.

**Conclusion:** the comparison confounds width with schedule, so the plateau claim is withdrawn rather than rejected: the run cannot say whether d1024 pays. d1024 is excluded from every figure and claim (methodology 2026-09-11) and kept only as an excluded column of ST2. The capacity claim is now made from the downstream endpoints over d128 to d768 (Fig 3), where the lift rises monotonically with width and the rise flattens as labels are added. A comparable d1024 run (single cosine, same horizon rule) would be a new pretraining job of about 400 to 700 GPU-hours and is not scheduled.

## 2026-09-17: Trained From Scratch, the Networks Do Not Beat Logistic Regression on the Raw Window up to 10k Labels

**Hypothesis:** (implicit in how the from-scratch series has been read since 09-10, tested by the analysis/5mc_raw_logistic log row 2026-09-17) a transformer trained from scratch contains the linear model as a special case, so it sits above a linear baseline at every rung, and the from-scratch series measures what a deep model learns from the labels alone.

**Experimental Setup:** logistic regression on the normalised 32-base window (kinetics + one-hot sequence, 192 features), trained on the same label chunks as finetune_stable_joint (offset rep x n, replicates 5 / 5 / 3 / 1 / 1), normalised as KineticsNorm on the chunk, C selected on val2 AUROC, scored on the same 1M balanced val3 rows as ft_eval; paired per chunk against the random-init runs of all four widths from ft_metrics.parquet.

**Observation:** logistic 0.609 / 0.663 / 0.674 / 0.703 / 0.707 at 1k / 5k / 10k / 100k / 8M against from scratch d768 0.609 / 0.666 / 0.681 / 0.784 / 0.886. From scratch minus logistic at <= 10k lies between -0.011 (d128, 5k) and +0.007 (d768, 10k) over all widths, 26 of 52 paired cells positive; at 100k the networks lead by 0.058 to 0.081 and at 8M by 0.18. The result does not depend on the regulariser (val3 moves by at most 0.001 between C = 1 and C = 10). The other from-scratch recipes in hand do not change this: the early-stopped recipe is 0.013 to 0.025 below the stable one at 1k and at most 0.004 above it in any cell at 5k / 10k (log row 2026-09-08, stable minus early-stopped), and the best of 200 from-scratch recipes at 5k reached 0.680 on val2 (rep 0, 200k rows; log row 2026-09-04) against 0.660 for logistic on the same chunk (val2, 1M rows), so the most any recipe buys over the linear model at 5k is about 0.02.

**Conclusion:** at <= 10k labels the from-scratch networks have learned nothing a linear model on the raw window does not, which is also why they are flat in width at 1k (0.605 to 0.609). This does not weaken the pretraining claim: frozen SSL is above logistic in 48 of 52 paired cells at <= 10k and SSL fine-tuned in 50 of 52 (all exceptions d128), by 0.08 to 0.10 at 1k for d512 / d768, and the pretrained d768 at 1k (0.713) is above what the linear model reaches with 8M labels (0.707). It changes two descriptions. The from-scratch baseline at <= 10k is "no better than logistic regression", and should be stated so wherever the lift is quoted, because a reader will otherwise assume the baseline is a working deep model. And d128's pretrained features at 1k are worth about a linear model (+0.009 frozen, +0.003 fine-tuned, 3 of 5 each), so the capacity ordering of the lift at 1k is partly "the smallest encoder adds nothing over linear". Open: whether the linear baseline enters the manuscript (one sentence in Results or a row in ST1); not decided.

## 2026-09-17: The Reverse-Strand View Is Misbuilt in Both Stores (Mirrored Kinetics in the CpG Windows; One Uninformative View per Read in the Pretraining Corpus)

**Hypothesis:** (implicit in scripts/zarr_to_methyl_memmap_v2.py, scripts/zarr_to_memmap_instanceNorm.py and the Methods sentence "an additional step was needed to align the reverse strand to the correct kinetics"; tested by the analysis/strand_view_alignment log row 2026-09-17) every stored row pairs each base with its own kinetics, so the forward and the reverse-complement view of a site are two equivalent presentations of the same kind of object.

**Experimental Setup:** no model in the core test. IPD depends on the local sequence, so alignment is read off the association between IPD[t] and the base at t + d (eta2 over the 4 bases; per read segment, R2 of log1p IPD on one-hot bases at six offsets). CpG: unmethylated library, first 400k train rows, even = forward view, odd = reverse view. Pretraining: shard_00000, first 1,024 / 1,600 rows, odd row = reverse complement of the even row before it (100 of 100 pairs). Downstream cost from the rep-0 val3 dumps of five d768 cells, split by row parity. Found through analysis/5mc_latent_pca, where PC1 of the pretrained readout turned out to be the view (r +0.89; +0.03 for a random encoder).

**Observation:** CpG forward rows: IPD[k] is best explained by the base at k + 1 (5 of 6 positions). CpG reverse rows: by the base at 32 - k (5 of 6), the same rule applied to the mirror position 31 - k. Pretraining: forward rows show association at d = -4 .. +1 and none at d >= +2, reverse rows the mirror image at the same diluted strength; per read segment, correspondence in the even view only 51.9 percent, odd view only 44.2 percent, both 0.3 percent, neither 3.6 percent, r = -0.70 between the two R2. Downstream, val3 AUROC forward view / reverse view: from scratch 1k 0.613 / 0.612; frozen SSL 1k 0.784 / 0.599; SSL fine-tuned 1k 0.792 / 0.591; from scratch 8M 0.893 / 0.873; SSL fine-tuned 8M 0.905 / 0.874. Unsupervised, PC2 of the pretrained readout: 0.795 / 0.542.

**Conclusion:** two defects. (1) CpG v2 reverse view: the zarr keeps ri in BAM order (ri[j] belongs to forward position L - 1 - j), so ri[L - end : L - start] is already in the order of the reverse-complemented window and the second flip (lines 138-139) mirrors the kinetics inside the window. The fidelity tests pass because they test this definition. (2) Pretraining reverse view: the writer flips seq and ri by the same index (line 155), and each read ends up with exactly one view in which sequence and kinetics correspond. The cause of the 52 / 44 split is inferred, not verified: it fits a coordinate-sorted BAM whose reverse-mapped reads carry a reverse-complemented SEQ with native-orientation tags; is_reverse per read against the view with correspondence would settle it. What stands: every arm saw the same data, so SSL against from scratch is a fair comparison as measured, and from scratch is symmetric over views because a fixed mirrored convention is learnable from labels. What changes: every endpoint is an average of a view where the pretrained encoder transfers (0.78 to 0.79 at 1k) and one where it is below from scratch (0.59 to 0.60 vs 0.61), so the reported lift understates what the encoder does on correctly built input, by an amount no rebuild has measured; the encoder itself learned the sequence-to-kinetics relation from about half of its rows; the Methods sentence is wrong as implemented; the two-view step of analysis/5mc_aggregation_assumptions compared non-equivalent views; and the IPD floor's per-parity split (centre C 0.514 forward, 0.574 reverse) was the first symptom, read at the time as chemistry. Not examined: the m6A windows, which come pre-aligned from fibertools through a different writer. Nothing rebuilt or rerun. Cheapest informative experiment (hypothesis, not a result): rebuild the CpG reverse view without the second flip and rerun the frozen arm at 1k to 10k with the existing encoder; if the chemistry is strand-symmetric a correct reverse-view window looks like a forward-view window to the encoder and the reverse rows should move toward 0.78.

## 2026-09-17 (addendum): Cause of the Pretraining Defect Verified; a Third Defect Named

**Hypothesis:** (left open in the entry above) the one-view-per-read pattern of the pretraining corpus comes from an aligned BAM whose reverse-mapped reads carry a reverse-complemented SEQ next to native-orientation tags.

**Experimental Setup:** analysis/strand_view_alignment/check.py part 5: BAM headers and flags; 723 yoran reads matched to their shard row by the first 80 stored bases, mapping strand against the view with correspondence.

**Observation:** every unlabelled BAM is coordinate-sorted with 47 to 51 percent reverse-mapped reads, the 5mC BAMs are unaligned. Forward-mapped reads have correspondence in the even view (0.933) and not the odd (0.008); reverse-mapped reads the opposite (0.003 / 0.968).

**Conclusion:** verified, and it is two defects acting together: scripts/bam_to_zarr.py:51-52 takes query_sequence without restoring native orientation (B), and scripts/zarr_to_memmap_instanceNorm.py:155 still carries v1's same-index flip (C). With the CpG writer's second flip (A, zarr_to_methyl_memmap_v2.py:136-139, inherited from LegacyMethylDataset) that makes three. The 2026-02 conclusion of the first entry in this file ("traced to reverse kinetics misalignment in v1") stands for v1 and was incomplete for v2. Full record: docs/indexing_bug_v3.md.

## 2026-09-28: An Oblique Class Axis Does Not Cost the Few-Label Linear Readout; the Best-Single-Component PCA Score Is Not a Readout Gate

**Hypothesis:** the ssl_64 d768 readout spreads its methylation axis over several principal components (best single component 0.738 against 0.801 for ssl_58 on the same rows, analysis/5mc_pca_raw_vs_readout_ssl64), and a few-label linear head learns high-variance input directions first, so the 1k-label readout of ssl_64 would fall below ssl_58's 0.802 while the 500k-label probe (0.874) stays above.

**Experimental Setup:** analysis/5mc_readout_ladder: the same logistic head with C selected on val2 on both readouts, the fine-tune arms' chunks, five replicates at 1k, val3 endpoint on cpg_*_v3.

**Observation:** ssl_64 0.815 against ssl_58 0.801 at 1k, positive in 5 of 5 chunks and in all 14 paired chunks up to 100k; the selected C sits at the bottom of the grid, where the head approaches the class-centroid direction.

**Conclusion:** rejected. The centroid direction of the ssl_64 readout separates the classes better than ssl_58's although it is not a principal axis, and a ridge-regularised head finds it with 500 labels per class. The single-component score of the PCA figures measures the alignment of the class axis with the variance axes, not readout quality, and is not a gate for the Phase 4 arm; the logistic ladder is the proxy (methodology 2026-09-28).

## 2026-09-29: On the Corrected Store the Frozen Readout Does Not Beat From Scratch at d128, and the IPD Floor Is 0.623

**Hypothesis:** (pre-registered in the log row 2026-09-28) with correctly built windows the frozen and fine-tuned lifts at 1k to 10k are positive in every paired cell, with larger margins than on v2, and the no-model IPD floor stays near 0.571 because the forward rows are unchanged.

**Experimental Setup:** the report chain of 2026-09-28/29: finetune_frozen_full_cpgv3 and finetune_stable_joint_cpgv3 on cpg_{pos,neg}_v3.memmap with the ssl_58 encoders, replicates 5 / 5 / 3 / 1 / 1, val3 AUROC on 1M balanced rows, pairs on chunk and seed (report/5mc_lift/stats.json, report/5mc_ladder/stats.json); floor from anchor_5mc_ipd_floor_v3 on full val3 (analysis/5mc_ipd_floor_v3/stats.json).

**Observation:** d128 frozen minus from scratch is -0.003 / -0.004 / -0.002 at 1k / 5k / 10k (2/5, 2/5, 2/3 positive) and negative at 100k and 8M; d128 fine-tuned minus from scratch is +0.008 at 1k (3/5). Levels at 1k for d128: frozen 0.676, fine-tuned 0.687, from scratch 0.679 (v2: 0.618, 0.611, 0.605). For d256 to d768 the frozen lift is positive in all 42 pairs up to 100k and the fine-tuned lift in every pair. Floor: 0.6233 at position 18 (v2 0.5708 at the same position); position 13 falls from 0.5648 to 0.5119; the two best positions are 18 and 13 on v2, 18 and 16 on v3.

**Conclusion:** both parts rejected. (1) On correct data the 1.2M-parameter, four-layer encoder adds nothing over what the labels alone teach the same architecture: from scratch gained 0.07 at 1k from the corrected store, the d128 readout 0.06. On v2 its small positive lift was the from-scratch arm's handicap of learning two conventions at once, not a property of the encoder. This agrees with the 2026-09-17 finding that the d128 features were worth about a linear model. The frozen claim is restricted to d256 and wider, and the capacity ordering of the lift at 1k now starts at zero. (2) The v2 floor was itself an artifact of the mirror: 13 = 31 - 18, so the reverse rows stored the informative position's IPD at index 13 and each of the two indices carried the signal in half the rows. The floor of the benchmark is 0.623, and from scratch at 1k (0.68) sits 0.06 above it, not 0.035.

## 2026-09-29: The Low m6A Cells Were Mostly Ties in the Stored Probability, Not the Models (corrects 2026-09-10)

**Hypothesis:** (the reading of 2026-09-10 and 2026-09-11) the stable recipe fails to adapt the largest encoder on m6A at 1k (SSL fine-tuned d768 0.910 against 0.926 for d256 and d512, rep 0 at 0.831 below the floor), and the from-scratch d512 cell at 100k (0.911) is what selecting on accuracy costs when the model memorises.

**Experimental Setup:** analysis/m6a_prob_saturation (gwf target, 2026-09-29): the same 240 natural-prevalence val3 dumps ranked by the stored float32 prob column, as the collector did, and by the logit column.

**Observation:** ranked by logit the SSL fine-tuned series at 1k is 0.908 / 0.929 / 0.933 / 0.938 for d128 .. d768, monotone in width; d768 rep 0 is 0.907 (85.0 percent of its positives were tied at prob = 1.0). The from-scratch d512 cell at 100k is 0.950 (90.6 percent tied) against 0.955 to 0.959 for the other widths. SSL fine-tuned minus from scratch is positive in 60 of 60 pairs (56 by prob), SSL fine-tuned minus frozen SSL in 60 of 60 (52); frozen SSL minus from scratch 34 of 60 (35). Runs of the SSL fine-tuned series below the floor at 1k: 1 of 20 (d128 rep 0), not 2.

**Conclusion:** both readings rejected as stated. The d768 dip at 1k was the metric: the fine-tuned encoder is confident, not wrong, and the paired lift at d768 and 1k is +0.041, not +0.013, so the capacity order of the fine-tuned lift on m6A is not reversed by the recipe. Of the 0.047 deficit of the hollow cell, 0.040 was ties and about 0.007 is the memorised checkpoint; the cost of selecting on accuracy on this benchmark is therefore small, in line with its cost on 5mC. What stands from 2026-09-10: the 120-step budget at 1k under-trains the from-scratch side on m6A (those runs were not confident and do not move), and the frozen readout does not beat from scratch beyond 10k. The numbers in the log rows of 2026-09-08 to 2026-09-11 are the prob-ranked values and are kept as recorded.
