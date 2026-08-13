# Research Status

*Last updated: 2026-08-12*

## Active objective

**Part A report.** Hand-in **2026-10-09**, defense **2026-10-22**. The compute phase
is over; the remaining work is consolidation, a small number of careful training
runs, and the analysis that backs the report.

The headline result to defend: **fine-tuning an ssl_58 autoencoder encoder buys
~+0.1 AUROC at n=10k labelled samples over pure supervision**, with the lift
decaying to ~0 at n=8M.

Tissue provenance remains **paused** (sklearn probe sweep falsified the premise on
50k labelled yoran reads; kinetics carry no generalisable tissue signal at that
size -- see `docs/negative_results.md` 2026-05-07).

## Compute

Gefion grant expired ~2026-05-14 (the 64x H100 window is gone). Work is on
**GenomeDK: 2 nodes x 4 H200** (`gpu-h200` partition; single-node = 4 GPUs), plus
16 L40S. GenomeDK reclaims poorly-utilized GPU jobs, so SSL runs must stage data to
`$TMPDIR`.

gwf is native here and orchestrates the data pipeline, fine-tuning, and SSL reruns
from one DAG. **Adding experiments: `docs/adding_experiments.md`.**

## Workflow layout (consolidated 2026-08-12)

Two files at the project root, split by role:

- **`workflow.py`** -- the registry and wiring. `CONFIG` (datasets),
  `FINETUNE_EXPERIMENTS`, `SSL_EXPERIMENTS`, and the `register_*` functions.
  Edit this to change *which* jobs exist.
- **`templates.py`** -- resource profiles, spec preludes, and one template per kind
  of job. Edit this to change *how* a job runs.

`scripts/ssl_workflow.py` and `scripts/finetune_workflow.py` are gone (they were not
runnable scripts and duplicated helpers). Gefion support is removed; the workflow is
single-cluster. Groups are now explicit: `data` / `ssl` / `finetune`, with `analysis`
reserved.

```bash
conda activate smrt-foundation
gwf status -f grouped
gwf run -g finetune
```

Verified no-op on the DAG: 47 targets, inputs/outputs/options byte-identical before
and after, and `gwf status` output identical (same states, same job ids). Details in
`docs/methodology.md` 2026-08-12. Note that entry's **walltime guard**: an unquoted
`walltime: 12:00:00` in a config used to reach sbatch as `-t 43200` (30 days);
`templates.walltime()` now coerces it back.

`run.sh` is untouched and remains the launch path for the ~50 pre-gwf experiment
dirs (supervised_47-55, ssl_21-61).

## Established CpG results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | DirectClassifier d=128/L=4, full ds |
| Autoencoder is the only SSL family with positive transfer | ssl_24/25/29/30/58 | 62-71% probe; every contrastive variant (ssl_50-57) failed or collapsed |
| ssl_58 autoencoder grid, best probe ~0.71 at d768 | ssl_58_*_long | small-RF (r0=27) masked autoencoder; `auto_best` picks best-probe milestone |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl_58 init ~= random at full data; = from-scratch baseline |

## Fine-tuning: consolidated (2026-07-07)

Fine-tuning is `scripts/finetune.py` (clean single-combo trainer) + the gwf sweep
(`workflow.py:register_finetune`). This replaced the `ds_grid_v3.py` treatment
registry + `mp.spawn` dispatch (left as legacy; old supervised_47-55 wrappers still
work). Template experiment: `scripts/experiments/finetune_example/`.

- One path: resolve SSL checkpoint -> `DirectClassifierSmallRF` -> fine-tune ->
  save best-val `best_ckpt.pt`. `readout_layer` / `label_smoothing` /
  `freeze_encoder` / decoupled `head_lr`/`encoder_lr` / `select_metric` are config
  knobs, not treatments.
- gwf expands `arch x init x train_size` into one single-GPU target per combo;
  `auto_best` resolves at run time against the reprobe-refreshed val1 curve.

### What the F-series CSVs showed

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
  ~0 at 8M. This is the headline result.
- **Best-val-checkpoint selection is load-bearing:** acc collapses toward 0.50 late
  while AUROC holds (threshold miscalibration) -- the ArgMax salvages the model.
- **supervised_55 never ran** (scaffolded, no CSVs; compute window closed).

## Diagram status (report/finetuning.jpg)

- SSL probe -> ArgMax over top1: `select_best_ssl_checkpoint.py`, fed by a `reprobe`
  gwf target wired UPSTREAM of finetune. Already done for the ssl_58 `*_long` dirs,
  so gwf skips it there; auto-runs for any new SSL dir.
- Finetune exp_i + best-ckpt ArgMax: `scripts/finetune.py` (done).
- Inter-SSL eval on Val3: `scripts/ft_eval.py evaluate` (exists, run by hand).
  val1 and val2 confirmed on the cluster. **Remaining:** confirm val3 memmaps on
  GenomeDK before running the eval half.

## Next steps

1. Run `finetune_example` on GenomeDK as the first real gwf GPU sweep. Registered in
   `FINETUNE_EXPERIMENTS`: `gwf status -g finetune` to inspect, then
   `gwf run ft_finetune_example_ssl_58_best_d768_L8_n100000` (one target first to
   validate the h200 spec), then `gwf run -g finetune`. 12 combos are `shouldrun`;
   the 2 reprobe targets are already `completed`.
2. Test the genuinely-decoupled LR recipe (head 3e-3 / enc 3e-4) -- does it beat the
   uniform-3e-4 result at d768?
3. Confirm val3 memmaps on GenomeDK, then run `ft_eval evaluate` for the inter-SSL
   "Best" artifact.
4. Wire the `analysis` group (`ft_eval evaluate` + `report/finetune_analysis/analyze.py`)
   into the DAG so `gwf run -g analysis` regenerates every report number from the
   checkpoints. The seam is documented at the bottom of `templates.py`.

## Pending / in-flight (SSL side)

| Experiment | Status |
|-----------|--------|
| ssl_58_autoencoder_grid/{d128_L4, d256_L8, d512_L8, d768_L8, d1024_L8}_long | Long runs; `auto_best` reads their probe histories |
| ssl_size_d768_L8_long_gdk | gwf-driven GenomeDK rerun; last submission shows `cancelled` in `gwf status` -- needs re-submission or a look at `.gwf/logs/` |
| ssl_59_mae, ssl_60_ctx1024, ssl_61_dual_sample | Built pre-expiry; status unverified on GenomeDK |
| supervised_55_d768_ft | Not run (superseded by finetune.py) |
