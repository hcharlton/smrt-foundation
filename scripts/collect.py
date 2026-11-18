"""ft_collect: the four tables of every run folder, each written to one file for the report.
The same frames are available at any time by hand: pl.scan_parquet(tables.GLOB.format(table='result')).

    python -m scripts.collect
"""
import polars as pl

from smrt_foundation import config, tables

OUT = {'result': 'ft_results', 'run': 'ft_runs', 'records': 'ft_records', 'probe': 'ft_probe'}
for table, name in OUT.items():
    pl.scan_parquet(tables.GLOB.format(table=table)).sink_parquet(f'data/02_analysis/{name}.parquet')

n_runs = pl.scan_parquet('data/02_analysis/ft_runs.parquet').select(pl.len()).collect().item()
assert n_runs == config.n_runs(), 'run folders on disk and the registry differ'
