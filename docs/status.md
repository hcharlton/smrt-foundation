# Research Status

*Last updated: 2026-07-07*

## Active objective

**CpG methylation foundation model.** Current focus: a clean, modifiable fine-tune
harness to continue transfer experiments from the ssl_58 autoencoder encoders,
now that fine-tuning has been consolidated and the F-series has been analysed.

Tissue provenance remains **paused** (sklearn probe sweep falsified the premise on
50k labelled yoran reads; kinetics carry no generalisable tissue signal at that
size -- see `docs/negative_results.md` 2026-05-07).

## Compute

Gefion grant expired ~2026-05-14 (the 64x H100 window is gone). Work is now on
**GenomeDK: 2 nodes x 4 H200** (`gpu-h200` partition; single-node = 4 GPUs). gwf is
native here and now orchestrates the data pipeline, fine-tuning, and SSL reruns from
one `workflow.py` (scope with `gwf status -g <group>` / `gwf run -g <group>`).
**Adding experiments: `docs/adding_experiments.md`.** GenomeDK reclaims
poorly-utilized GPU jobs, so SSL runs must stage data to `$TMPDIR`.

## Established CpG results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | DirectClassifier d=128/L=4, full ds |
| Autoencoder is the only SSL family with positive transfer | ssl_24/25/29/30/58 | 62-71% probe; every contrastive variant (ssl_50-57) failed or collapsed |
| ssl_58 autoencoder grid, best probe ~0.71 at d768 | ssl_58_*_long | small-RF (r0=27) masked autoencoder; `auto_best` picks best-probe milestone |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl_58 init ~= random at full data; = from-scratch baseline |

## Fine-tuning: consolidated (2026-07-07)

### The rewrite

Fine-tuning is now `scripts/finetune.py` (clean single-combo trainer) + a gwf sweep
(`scripts/finetune_workflow.py`, per-experiment `workflow.py`). This replaces the
`ds_grid_v3.py` treatment registry + `mp.spawn` dispatch (left as legacy; old
supervised_47-55 wrappers still work). Template experiment:
`scripts/experiments/finetune_example/`.

- One path: resolve SSL checkpoint -> `DirectClassifierSmallRF` -> fine-tune ->
  save best-val `best_ckpt.pt`. `readout_layer` / `label_smoothing` /
  `freeze_encoder` / decoupled `head_lr`/`encoder_lr` / `select_metric` are config
  knobs, not treatments.
- gwf expands `arch x init x train_size` into one single-GPU target per combo;
  `auto_best` resolves at graph-build (resolved `step_*.pt` = target input).
- Verified: CPU smoke test green; gwf renders correct `--gpus 1 -p gpu-h200`
  sbatch; `auto_best` resolves (d768 -> step_3520000).

### What the F-series CSVs actually showed (log was `[pending]`; now filled)

Analysis: `report/finetune_analysis/` (run `analyze.py`; result CSVs in `results/`).

- **`lpft_lldr`'s 0.50-everywhere was a bug, not a result.** ds_grid_v3 built the
  optimizer AFTER `torch.compile`, whose `named_parameters()` prefixes `_orig_mod.`,
  so name-based param groups matched 0 params -> nothing trained. Same bug made
  supervised_54's "decoupled LR" a no-op (ran at a single uniform LR).
  `finetune.py` builds the optimizer before compile. See negative_results 2026-07-07.
- **Recipe finding (valid):** uniform LR 3e-4 + short schedule (bs=512, 20ep) beats
  3e-3 at d768 -- lower LR = less late-run overfitting. The genuinely-decoupled
  recipe (head 3e-3 / enc 3e-4) is now first testable and is the example default.
- **Methods don't differentiate:** midlayer ~= decoder_init ~= big_head; all
  converge ~0.80 acc / 0.89 AUROC at n=8M. Top-layer-saturation (F1) and
  decoder-reuse (F3) unsupported.
- **SSL lift is low-n only:** +7pp AUROC at n=10k (d512/d768), +3-4pp at 100k,
  ~0 at 8M.
- **Best-val-checkpoint selection is load-bearing:** acc collapses toward 0.50 late
  while AUROC holds (threshold miscalibration) -- the ArgMax salvages the model.
- **supervised_55 never ran** (scaffolded, no CSVs; compute window closed).

## Diagram status (report/finetuning.jpg)

- SSL probe -> ArgMax over top1: `select_best_ssl_checkpoint.py`, fed by a
  `reprobe` gwf target now wired UPSTREAM of finetune (`ft_eval reprobe` regenerates
  `probe_history_val1.csv` on val1). Already done for the ssl_58 `*_long` dirs, so
  gwf skips it there; it auto-runs for any new/un-reprobed SSL dir. finetune resolves
  the winner at run time (`auto_best:<dir>`).
- Finetune exp_i + best-ckpt ArgMax: `scripts/finetune.py` (done, this session).
- Inter-SSL eval on Val3: `scripts/ft_eval.py evaluate` (exists; output layout kept
  compatible). val1 confirmed present on the cluster (reprobe ran -> the val1 CSVs
  exist); val2 confirmed (s53/s54 used it). **Remaining:** confirm val3 memmaps on
  GenomeDK before running the eval half. (This faststorage snapshot has only
  train/val locally; the cluster carries the four-way split.)

## Next steps

1. Run `finetune_example` on GenomeDK as the first real gwf GPU sweep. It is registered on the main workflow (`FINETUNE_EXPERIMENTS` in `workflow.py`), so: `gwf status -g finetune` to inspect, then `gwf run ft_finetune_example_ssl_58_best_d768_L8_n100000` (one target first to validate the h200 spec), then `gwf run -g finetune` for the sweep. reprobe is skipped for the already-reprobed `*_long` dirs.
2. Test the genuinely-decoupled LR recipe (head 3e-3 / enc 3e-4) now that it works -- does it beat the uniform-3e-4 result at d768?
3. Confirm val3 memmaps on GenomeDK, then run `ft_eval evaluate` for the inter-SSL "Best" artifact (SSL selection on val1 and FT selection on val2 are already wired).
4. Optional: re-run the LP-FT + LLDR method now that its optimizer isn't empty, if the method axis is still of interest.

## Pending / in-flight (SSL side)

| Experiment | Status |
|-----------|--------|
| ssl_58_autoencoder_grid/{d128_L4, d256_L8, d512_L8, d768_L8, d1024_L8}_long | Long runs; `auto_best` reads their probe histories |
| ssl_59_mae, ssl_60_ctx1024, ssl_61_dual_sample | Built pre-expiry; status unverified on GenomeDK |
| supervised_55_d768_ft | Not run (superseded by finetune.py) |
