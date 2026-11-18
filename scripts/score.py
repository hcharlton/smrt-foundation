"""Score the saved checkpoint of one run again on a val3 subset and print the row as json. A tool, not
a gwf target: every run scores itself. It keeps a later rescoring of the selected state possible
(another subset, a scoring fix).

    python -m scripts.score --experiment cpg_finetune --arch d768_L8 --init ssl --rung 1k --rep 0
"""
import argparse
import json

import numpy as np

from smrt_foundation import chunks, config, scoring

parser = argparse.ArgumentParser(description='Score the selected checkpoint of one run on a val3 subset.')
parser.add_argument('--experiment', required=True)
parser.add_argument('--arch', required=True)
parser.add_argument('--init', required=True)
parser.add_argument('--rung', required=True)
parser.add_argument('--rep', required=True, type=int)
parser.add_argument('--subset', default=None, choices=('balanced_1m', 'natural_1m'), help="default: the benchmark's endpoint")
args = parser.parse_args()

named = (args.arch, args.init, args.rung, args.rep)
run = next((r for r in config.runs(config.EXPERIMENTS[args.experiment])
            if (r.arch.name, r.init.name, r.rung, r.rep) == named), None)
if run is None:
    parser.error(f'{named} is not a run of {args.experiment}')
benchmark = run.experiment.benchmark
subset = args.subset or benchmark.endpoint
pos_dir, neg_dir = f'{benchmark.pos_root}/val3', f'{benchmark.neg_root}/val3'
pos, neg = chunks.endpoint_blocks(benchmark, subset, chunks.pool_rows(pos_dir), chunks.pool_rows(neg_dir))
x = np.concatenate([chunks.read_rows(pos_dir, pos), chunks.read_rows(neg_dir, neg)])
labels = np.r_[np.ones(pos.length), np.zeros(neg.length)]
row = scoring.score(f'{config.run_dir(run)}/ckpt_selected.pt', x, labels, 'val3')
print(json.dumps({'subset': subset, **row}))
