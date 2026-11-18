"""The two persisted tables every run checks its rows against before it reads data: partitions.parquet,
the label blocks of the train pool per (benchmark, rung, replicate), and endpoints.parquet, the val3
subsets. Reads shard headers only. Run once before the first run and not again while runs are in flight.

    python -m scripts.partitions
"""
import polars as pl

from smrt_foundation import chunks, config

experiments = list(config.EXPERIMENTS.values())
benchmarks = list({e.benchmark.name: e.benchmark for e in experiments}.values())
pools = {split: {b.name: {'pos': chunks.pool_rows(f'{b.pos_root}/{split}'), 'neg': chunks.pool_rows(f'{b.neg_root}/{split}')}
                 for b in benchmarks} for split in ('train', 'val3')}

for experiment in experiments:
    chunks.check_pool(experiment.ladder, *pools['train'][experiment.benchmark.name].values())
df_partitions = pl.DataFrame(chunks.partition_table(experiments, pools['train']))
chunks.check_disjoint(df_partitions.to_dicts())
df_endpoints = pl.DataFrame(chunks.endpoint_table(benchmarks, pools['val3']))

df_partitions.write_parquet(config.PARTITIONS)
df_endpoints.write_parquet(config.ENDPOINTS)
print(f'{config.PARTITIONS}: {df_partitions.height} rows, {df_partitions["partition"].n_unique()} partitions')
print(f'{config.ENDPOINTS}: {df_endpoints.height} rows')
print(df_endpoints)
