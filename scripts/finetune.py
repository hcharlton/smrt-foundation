"""One fine-tuning run of the registry (smrt_foundation/config.py), named as its gwf target names it.
The run itself is training.run_one; this file only resolves the names.

    python -m scripts.finetune --experiment cpg_finetune --arch d768_L8 --init ssl --rung 1k --rep 0
"""
import argparse

from smrt_foundation import config, training

parser = argparse.ArgumentParser(description='One fine-tuning run of the registry.')
parser.add_argument('--experiment', required=True)
parser.add_argument('--arch', required=True)
parser.add_argument('--init', required=True)
parser.add_argument('--rung', required=True)
parser.add_argument('--rep', required=True, type=int)
parser.add_argument('--recipe', default=None, help='the cell of a search experiment, by name')
args = parser.parse_args()

named = (args.arch, args.init, args.rung, args.rep, args.recipe)
run = next((r for r in config.runs(config.EXPERIMENTS[args.experiment])
            if (r.arch.name, r.init.name, r.rung, r.rep, r.recipe if r.experiment.search else None) == named), None)
if run is None:
    parser.error(f'{named} is not a run of {args.experiment}')
training.run_one(run, config.run_dir(run), config.PARTITIONS, config.ENDPOINTS)
