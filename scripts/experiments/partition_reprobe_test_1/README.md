# partition_reprobe_test_1

Diagnostic for the 2026-08-14 four-way CpG memmap rebuild. Re-probes one frozen
ssl_58 milestone against the regenerated train/val1 partition and compares the
result with the milestone's row in the historical probe curve.

## Setup

`checkpoints/step_3520000.pt` is a symlink (gitignored, recreate on a fresh
clone) to the ssl_58 d768 auto_best winner:

    ln -s <root>/scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt checkpoints/

## Run

    conda activate smrt-foundation
    gwf run partition_reprobe_test_1

Registered in `workflow.py` (PARTITION RE-CHECK section). Output: `probe_recheck.csv`
in this directory. Probe recipe is the `ft_eval reprobe` default (3 epochs,
lr 3e-3, ds_limit 500k, batch 512), identical to how the historical curves were built.
The target requests partition gpu-short (L40S): the probe underuses a GPU, so it
should not occupy an H200.

## Result (2026-08-14)

PASS. step 3520000: top1 0.713042 / auroc 0.790462 (job 55163533, ran on gpu-h200
in 2m07s, before the gpu-short repoint). Deltas vs reference: -0.0002 / -0.0005,
far inside tolerance. Full record: docs/experiment_log.md.

## Pass criterion

Compare `probe_recheck.csv` against `size_d768_L8_long/probe_history_val1.csv`
at step 3520000: reference top1 0.713256, auroc 0.790928. The probe fit is
unseeded (fresh linear head, shuffled loader), so top1 within about +/-0.01 is
a pass. A gap of several points means the regenerated partition or data path
differs materially from the one the historical curves were computed on.
