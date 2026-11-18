"""The oracle milestone of each width: the first maximum of top-1 accuracy on the in-training probe curve
(500,000 windows at every saved milestone). A reference rule for the ssl_oracle init: it reads far more
labels than any budget of the ladder.

    python -m scripts.encoder_oracle
"""
import json

import polars as pl

from smrt_foundation import config, selection

df_curve = pl.read_parquet(config.PROBE_CURVES)
oracle = {}
for name in config.ARCHS:
    df_arch = df_curve.filter(pl.col('arch') == name).sort('step')
    step = selection.oracle_step(df_arch)
    oracle[name] = {'step': step, 'probe_top1': df_arch.filter(pl.col('step') == step)['probe_top1'][0],
                    'n_milestones': df_arch.height, 'rule': 'first maximum of probe_top1 on the in-training probe'}

with open(config.ORACLE, 'w') as handle:
    json.dump(oracle, handle, indent=2)
print(json.dumps(oracle, indent=2))
