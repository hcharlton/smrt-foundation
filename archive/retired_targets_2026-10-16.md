# Targets retired from workflow.py on 2026-10-16 (modules C3 / C4 of the 2026-10 cleanup)

The v1 and v2 stores, the smoke scaffolding and the partition re-check are frozen artifacts
on disk with no producer in the DAG; their writers moved to archive/scripts/. This file is the
record of how each was built: the exact gwf spec of every retired target, copied from the
target dump taken before the edit (tracking/cleanup_2026-10/info_D1b.json).

## cpg_neg_subset_to_memmap

outputs: data/01_processed/val_sets/cpg_neg_subset.memmap
inputs: data/01_processed/ssl_sets/cpg_neg_subset.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_v2     --input_path data/01_processed/ssl_sets/cpg_neg_subset.zarr     --output_path data/01_processed/val_sets/cpg_neg_subset.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## cpg_neg_subset_to_zarr

outputs: data/01_processed/ssl_sets/cpg_neg_subset.zarr
inputs: data/00_raw/labeled/unmethylated_subset.bam

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
TimeLINE_PROFILE=1 python -m scripts.bam_to_zarr     --input data/00_raw/labeled/unmethylated_subset.bam     --n_reads 0     --output_path data/01_processed/ssl_sets/cpg_neg_subset.zarr     --optional_tags      --config configs/data.yaml
```

## cpg_neg_to_memmap

outputs: data/01_processed/val_sets/cpg_neg_v2.memmap
inputs: data/01_processed/ssl_sets/cpg_neg.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_v2     --input_path data/01_processed/ssl_sets/cpg_neg.zarr     --output_path data/01_processed/val_sets/cpg_neg_v2.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## cpg_neg_to_memmap_fwdrev

outputs: data/01_processed/val_sets/cpg_neg_fwdrev.memmap
inputs: data/01_processed/ssl_sets/cpg_neg.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_fwdrev     --input_path data/01_processed/ssl_sets/cpg_neg.zarr     --output_path data/01_processed/val_sets/cpg_neg_fwdrev.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## cpg_pos_subset_to_memmap

outputs: data/01_processed/val_sets/cpg_pos_subset.memmap
inputs: data/01_processed/ssl_sets/cpg_pos_subset.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_v2     --input_path data/01_processed/ssl_sets/cpg_pos_subset.zarr     --output_path data/01_processed/val_sets/cpg_pos_subset.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## cpg_pos_subset_to_zarr

outputs: data/01_processed/ssl_sets/cpg_pos_subset.zarr
inputs: data/00_raw/labeled/methylated_subset.bam

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
TimeLINE_PROFILE=1 python -m scripts.bam_to_zarr     --input data/00_raw/labeled/methylated_subset.bam     --n_reads 0     --output_path data/01_processed/ssl_sets/cpg_pos_subset.zarr     --optional_tags      --config configs/data.yaml
```

## cpg_pos_to_memmap

outputs: data/01_processed/val_sets/cpg_pos_v2.memmap
inputs: data/01_processed/ssl_sets/cpg_pos.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_v2     --input_path data/01_processed/ssl_sets/cpg_pos.zarr     --output_path data/01_processed/val_sets/cpg_pos_v2.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## cpg_pos_to_memmap_fwdrev

outputs: data/01_processed/val_sets/cpg_pos_fwdrev.memmap
inputs: data/01_processed/ssl_sets/cpg_pos.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

 python -m scripts.zarr_to_methyl_memmap_fwdrev     --input_path data/01_processed/ssl_sets/cpg_pos.zarr     --output_path data/01_processed/val_sets/cpg_pos_fwdrev.memmap     --config_path configs/data.yaml     --shard_size 4194304     --max_shards 0     --context 32     --val1_pct 0.1     --val2_pct 0.1     --val3_pct 0.1     --seed 42
```

## da1_to_memmap_raw

outputs: data/01_processed/ssl_sets/da1_raw.memmap
inputs: data/01_processed/ssl_sets/da1.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/da1.zarr     --output_path data/01_processed/ssl_sets/da1_raw.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement
```

## da1_to_zarr

outputs: data/01_processed/ssl_sets/da1.zarr
inputs: data/00_raw/unlabeled/da1_kinetics_diploid.bam

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
TimeLINE_PROFILE=1 python -m scripts.bam_to_zarr     --input data/00_raw/unlabeled/da1_kinetics_diploid.bam     --n_reads 0     --output_path data/01_processed/ssl_sets/da1.zarr     --optional_tags      --config configs/data.yaml
```

## m6a_2_2_cell2

outputs: data/01_processed/val_sets/m6a_2_2_cell2.memmap/partition.csv, data/01_processed/val_sets/m6a_2_2_cell2.memmap/pos, data/01_processed/val_sets/m6a_2_2_cell2.memmap/neg
inputs: data/00_raw/labeled/m6a/PS00109_3_val_npy/features.npy

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.npy_to_m6a_memmap     --input_path data/00_raw/labeled/m6a/PS00109_3_val_npy     --output_path data/01_processed/val_sets/m6a_2_2_cell2.memmap     --config_path configs/data.yaml     --context 32     --shard_size 16384     --seed 42     --split_spec "test:1.0"     --chemistry sequel_ii_2.2     --label_provenance "ipdSummary GMM MM/ML tags, min_ml 200 presumed (m6adata defaults); not semi-supervised-refined (verified 2026-08-26)"     --overwrite
```

## m6a_2_2_cell2_audit

outputs: data/01_processed/val_sets/m6a_2_2_cell2.memmap/audit_report.json
inputs: data/01_processed/val_sets/m6a_2_2_cell2.memmap/partition.csv, data/00_raw/labeled/m6a/PS00109_3_val_npy/features.npy

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.audit_m6a_memmap     --memmap_root data/01_processed/val_sets/m6a_2_2_cell2.memmap     --source_dir data/00_raw/labeled/m6a/PS00109_3_val_npy     --config_path configs/data.yaml     --sample 0
```

## m6a_2_2_cell2_refscores

outputs: data/01_processed/val_sets/m6a_2_2_cell2.memmap/reference_scores.parquet
inputs: data/01_processed/val_sets/m6a_2_2_cell2.memmap/partition.csv, data/00_raw/labeled/m6a/PS00109_3_val_npy/features.npy, /faststorage/project/mutationalscanning/Workspaces/chcharlton/train-m6A-calling/paper_v1/models/m6A_2_2_semi_supervised_cnn.best.torch.pickle.pt

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.score_m6a_reference     --source_dir data/00_raw/labeled/m6a/PS00109_3_val_npy     --memmap_root data/01_processed/val_sets/m6a_2_2_cell2.memmap     --model_pt /faststorage/project/mutationalscanning/Workspaces/chcharlton/train-m6A-calling/paper_v1/models/m6A_2_2_semi_supervised_cnn.best.torch.pickle.pt     --precision_table /faststorage/project/mutationalscanning/Workspaces/chcharlton/train-m6A-calling/paper_v1/results/semi_2_2_score_precision.tsv     --batch 8192     --device cpu
```

## m6a_revio

outputs: data/01_processed/val_sets/m6a_revio.memmap/partition.csv, data/01_processed/val_sets/m6a_revio.memmap/pos, data/01_processed/val_sets/m6a_revio.memmap/neg
inputs: data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy/features.npy

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.npy_to_m6a_memmap     --input_path data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy     --output_path data/01_processed/val_sets/m6a_revio.memmap     --config_path configs/data.yaml     --context 32     --shard_size 16384     --seed 42     --split_spec "train:0.70,val1:0.10,val2:0.10,val3:0.10"     --chemistry revio     --label_provenance "ipdSummary GMM MM/ML tags, min_ml 244 / ec 6 (encoded in source filename); not semi-supervised-refined (verified 2026-08-26)"     --overwrite
```

## m6a_revio_audit

outputs: data/01_processed/val_sets/m6a_revio.memmap/audit_report.json
inputs: data/01_processed/val_sets/m6a_revio.memmap/partition.csv, data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy/features.npy

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.audit_m6a_memmap     --memmap_root data/01_processed/val_sets/m6a_revio.memmap     --source_dir data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy     --config_path configs/data.yaml     --sample 0
```

## ob007_to_memmap

outputs: data/01_processed/ssl_sets/ob007.memmap
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007.zarr     --output_path data/01_processed/ssl_sets/ob007.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement     --normalize
```

## ob007_to_memmap_filter_qual

outputs: data/01_processed/ssl_sets/ob007_filter_qual.memmap
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007.zarr     --output_path data/01_processed/ssl_sets/ob007_filter_qual.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 500     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement          --filter_qual
```

## ob007_to_memmap_fwdrev

outputs: data/01_processed/ssl_sets/ob007_fwdrev.memmap
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_fwdrev     --input_path data/01_processed/ssl_sets/ob007.zarr     --output_path data/01_processed/ssl_sets/ob007_fwdrev.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096
```

## ob007_to_memmap_raw

outputs: data/01_processed/ssl_sets/ob007_raw.memmap
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007.zarr     --output_path data/01_processed/ssl_sets/ob007_raw.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement
```

## ob007_to_ssl_pair_val

outputs: data/01_processed/val_sets/ssl_pair_val_ob007_v1.memmap
inputs: data/01_processed/ssl_sets/ob007_raw.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.build_ssl_pair_val     --source_memmap data/01_processed/ssl_sets/ob007_raw.memmap     --output_path data/01_processed/val_sets/ssl_pair_val_ob007_v1.memmap     --target_len 32     --total_cap 10000000     --shard_size 100000     --seed 42
```

## ob007_to_ssl_pair_val_fwdrev

outputs: data/01_processed/val_sets/ssl_pair_val_ob007_fwdrev.memmap
inputs: data/01_processed/ssl_sets/ob007_fwdrev.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.build_ssl_pair_val     --source_memmap data/01_processed/ssl_sets/ob007_fwdrev.memmap     --output_path data/01_processed/val_sets/ssl_pair_val_ob007_fwdrev.memmap     --target_len 32     --total_cap 10000000     --shard_size 100000     --seed 42
```

## ob007_to_zarr

outputs: data/01_processed/ssl_sets/ob007.zarr
inputs: data/00_raw/unlabeled/ob007_kinetics_diploid.bam

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
TimeLINE_PROFILE=1 python -m scripts.bam_to_zarr     --input data/00_raw/unlabeled/ob007_kinetics_diploid.bam     --n_reads 0     --output_path data/01_processed/ssl_sets/ob007.zarr     --optional_tags sm sx     --config configs/data.yaml
```

## ob007_validation

outputs: data/01_processed/ssl_sets/ob007.memmap/validation.log
inputs: data/01_processed/ssl_sets/ob007.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.validate_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007.memmap    --config_path configs/data.yaml
```

## partition_reprobe_test_1

outputs: /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation/scripts/experiments/partition_reprobe_test_1/probe_recheck.csv
inputs: data/01_processed/val_sets/cpg_pos_v2.memmap, data/01_processed/val_sets/cpg_neg_v2.memmap

```sh
source /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation/.venv/bin/activate
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
python -m scripts.ft_eval reprobe \
    --exp_dir /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation/scripts/experiments/partition_reprobe_test_1 \
    --probe_pos_train data/01_processed/val_sets/cpg_pos_v2.memmap/train --probe_neg_train data/01_processed/val_sets/cpg_neg_v2.memmap/train \
    --probe_pos_val data/01_processed/val_sets/cpg_pos_v2.memmap/val1 --probe_neg_val data/01_processed/val_sets/cpg_neg_v2.memmap/val1 \
    --out_csv probe_recheck.csv
```

## stats_test

outputs: data/01_processed/ssl_sets/ob007.zarr.stats_added
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
python -m scripts.inject_norm_stats     --input_path data/01_processed/ssl_sets/ob007.zarr     --chunk_stride 5     --idx_stride 20     --num_threads 12
touch data/01_processed/ssl_sets/ob007.zarr.stats_added
```

## validate_memmap_test

outputs: data/01_processed/ssl_sets/ob007_test.memmap/validation.log
inputs: data/01_processed/ssl_sets/ob007_test.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.validate_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007_test.memmap    --config_path configs/data.yaml
```

## yoran_to_memmap

outputs: data/01_processed/ssl_sets/yoran.memmap
inputs: data/01_processed/ssl_sets/yoran.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/yoran.zarr     --output_path data/01_processed/ssl_sets/yoran.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement     --normalize
```

## yoran_to_memmap_filter_qual

outputs: data/01_processed/ssl_sets/yoran_filter_qual.memmap
inputs: data/01_processed/ssl_sets/yoran.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/yoran.zarr     --output_path data/01_processed/ssl_sets/yoran_filter_qual.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 500     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement          --filter_qual
```

## yoran_to_memmap_fwdrev

outputs: data/01_processed/ssl_sets/yoran_fwdrev.memmap
inputs: data/01_processed/ssl_sets/yoran.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_fwdrev     --input_path data/01_processed/ssl_sets/yoran.zarr     --output_path data/01_processed/ssl_sets/yoran_fwdrev.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096
```

## yoran_to_memmap_raw

outputs: data/01_processed/ssl_sets/yoran_raw.memmap
inputs: data/01_processed/ssl_sets/yoran.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/yoran.zarr     --output_path data/01_processed/ssl_sets/yoran_raw.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 0     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement
```

## yoran_to_ssl_pair_val

outputs: data/01_processed/val_sets/ssl_pair_val_yoran_v1.memmap
inputs: data/01_processed/ssl_sets/yoran_raw.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.build_ssl_pair_val     --source_memmap data/01_processed/ssl_sets/yoran_raw.memmap     --output_path data/01_processed/val_sets/ssl_pair_val_yoran_v1.memmap     --target_len 32     --total_cap 10000000     --shard_size 100000     --seed 42
```

## yoran_to_ssl_pair_val_fwdrev

outputs: data/01_processed/val_sets/ssl_pair_val_yoran_fwdrev.memmap
inputs: data/01_processed/ssl_sets/yoran_fwdrev.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.build_ssl_pair_val     --source_memmap data/01_processed/ssl_sets/yoran_fwdrev.memmap     --output_path data/01_processed/val_sets/ssl_pair_val_yoran_fwdrev.memmap     --target_len 32     --total_cap 10000000     --shard_size 100000     --seed 42
```

## yoran_to_zarr

outputs: data/01_processed/ssl_sets/yoran.zarr
inputs: data/00_raw/unlabeled/yoran_kinetics_diploid.bam

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation
TimeLINE_PROFILE=1 python -m scripts.bam_to_zarr     --input data/00_raw/unlabeled/yoran_kinetics_diploid.bam     --n_reads 0     --output_path data/01_processed/ssl_sets/yoran.zarr     --optional_tags sm sx     --config configs/data.yaml
```

## yoran_validation

outputs: data/01_processed/ssl_sets/yoran.memmap/validation.log
inputs: data/01_processed/ssl_sets/yoran.memmap

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

python -m scripts.validate_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/yoran.memmap    --config_path configs/data.yaml
```

## zarr_to_memmap_test

outputs: data/01_processed/ssl_sets/ob007_test.memmap
inputs: data/01_processed/ssl_sets/ob007.zarr

```sh
source $(conda info --base)/etc/profile.d/conda.sh
conda activate data_prep
cd /faststorage/project/mutationalscanning/Workspaces/chcharlton/smrt-foundation

TimeLINE_PROFILE=1 python -m scripts.zarr_to_memmap_instanceNorm     --input_path data/01_processed/ssl_sets/ob007.zarr     --output_path data/01_processed/ssl_sets/ob007_test.memmap     --config_path configs/data.yaml     --shard_size 16384     --max_shards 30     --context 4096     --fwd_features seq fi fp     --rev_features seq ri rp     --reverse_complement     --normalize
```
