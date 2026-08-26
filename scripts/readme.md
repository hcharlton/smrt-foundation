# Scripts

Live entry points, invoked as modules from the repo root (`python -m scripts.<name>`) or through the gwf targets in `workflow.py` (`gwf run -g data|ssl|finetune|analysis`; see `docs/adding_experiments.md`).

- Data pipeline: `bam_to_zarr.py`, `zarr_to_memmap_instanceNorm.py` (SSL shards, `_fwdrev` variant), `zarr_to_methyl_memmap_v2.py` (CpG windows, four-way split, `_fwdrev` variant), `npy_to_m6a_memmap.py` + `audit_m6a_memmap.py` (fiberseq m6A windows from the unpacked fibertools npy dirs: fiber-level split with persisted partition.csv, plus a reverse-translation audit of every shard row against the source arrays; see `docs/fiberseq_m6a_dataset.md`), `bam_to_labeled_memmap.py` + `make_tissue_partition.py` (tissue task), `build_ssl_pair_val.py`, `inject_norm_stats.py`, `validate_memmap_instanceNorm.py`, `validate_zarr.py`.
- Training and analysis: `finetune.py` (one fine-tune combo per config in `scripts/experiments/<name>/`), `predict.py` (parquet prediction dumps), `ft_eval.py` (probe sweeps + held-out val3 eval), `utils/` (checkpoint loading and selection), `stage_ssl_to_tmpdir.sh` (SSL data staging).
- Profiling: `profile_dataset.py`, `benchmark_epoch.py`.
- Legacy, kept because tests and old checkpoints import them: `ds_grid.py`, `ds_grid_v3.py`. Other Gefion-era scripts live in `archive/`; archived experiments still launch with `bash run.sh archive/experiments/<dir>`.
