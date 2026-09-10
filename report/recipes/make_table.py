"""Supplementary Table 5: the fine-tune recipes, one column per arm, read from
the experiment configs. Fields that differ from the early-stopped end-to-end arm of the
same benchmark are marked with *. Step budgets are derived with the trainer's
rule (batch = min(512, n); steps = min(max(max_epochs * ceil(n / batch),
min_steps), max_steps)); trainable parameters combine the head size
(Linear(d, d/2), GELU, Linear(d/2, 1) = d^2/2 + d + 1) with the encoder counts
of the selected ssl_58 checkpoints (data/02_analysis/ssl_runs.parquet, from
scripts/ssl_collect.py). Outputs st5_recipes.md and st5_recipes.csv beside this script.

  python report/recipes/make_table.py
"""

import math
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ARMS = {  # column label -> (config, early-stopped arm of the same benchmark)
    "5mC end-to-end (early-stopped)": ("finetune_example", None),
    "5mC frozen readout": ("finetune_frozen_full", "5mC end-to-end (early-stopped)"),
    "5mC end-to-end (stable)": ("finetune_stable_joint", "5mC end-to-end (early-stopped)"),
    "m6A end-to-end (early-stopped)": ("m6a_grid_2_2", None),
    "m6A frozen readout": ("m6a_frozen_full", "m6A end-to-end (early-stopped)"),
    "m6A end-to-end (stable)": ("m6a_stable_joint", "m6A end-to-end (early-stopped)"),
}
ENCODER_PARAMS = {r["arch"]: int(r["params_encoder"])  # PE buffer excluded, at the selected checkpoint
                  for r in pl.read_parquet(ROOT / "data/02_analysis/ssl_runs.parquet").filter(pl.col("selected")).iter_rows(named=True)}


def budget(n, sc):
    bs = min(512, n)
    return min(max(sc["max_epochs"] * math.ceil(n / bs), sc["min_steps"]), sc["max_steps"])


def describe(exp):
    c = yaml.safe_load((ROOT / "scripts/experiments" / exp / "config.yaml").read_text())
    cl, sc = c["classifier"], c["scaling"]
    sizes = c["train_sizes"]
    reps = c.get("replicates_by_train_size", {})
    routing = {n: {**c["resources"], **c.get("resources_by_train_size", {}).get(n, {})} for n in sizes}
    archs = c["architectures"]
    head = {a: v["d_model"] ** 2 // 2 + v["d_model"] + 1 for a, v in archs.items()}
    trainable = ({a: f"{head[a]:,}" for a in archs} if cl["freeze_encoder"]
                 else {a: f"{ENCODER_PARAMS[a] + head[a]:,}" for a in archs})
    return {
        "experiment": exp,
        "gwf group": c.get("group", "finetune"),
        "benchmark data": Path(c["pos_data_train"]).parts[-2] if "m6a" in c["pos_data_train"] else Path(c["pos_data_train"]).parts[-2].replace("_v2.memmap", ""),
        "architectures": ", ".join(f"{a} (h{v['n_head']})" for a, v in archs.items()),
        "inits": ", ".join(f"{k}: {v['checkpoint'] or 'none'}" for k, v in c["inits"].items()),
        "encoder trained": "no (frozen)" if cl["freeze_encoder"] else "yes",
        "head": "Linear(d, d/2), GELU, Linear(d/2, 1) on the readout latent",
        "trainable parameters d128 / d256 / d512 / d768": " / ".join(trainable[a] for a in archs),
        "optimizer": f"AdamW, weight decay {cl['weight_decay']}",
        "head LR": f"{float(cl['head_lr']):.0e}".replace("e-0", "e-"),
        "encoder LR": "n/a" if cl["freeze_encoder"] else f"{float(cl['encoder_lr']):.0e}".replace("e-0", "e-"),
        "schedule": f"cosine, warmup {cl['pct_start']:.0%} of the budget, floor 5% of peak",
        "batch": f"{cl['batch_size']} windows sampled with replacement (min(512, n))",
        "budget rule": f"{sc['max_epochs']} passes, min {sc['min_steps']} steps, max {sc['max_steps']:,}",
        "steps at 1k / 5k / 10k / 100k / 8M": " / ".join(f"{budget(n, sc):,}" for n in sizes),
        "evaluation": f"{sc['n_evals']} log-spaced points from step {sc['first_eval_step']} on val2 ({sc['val_limit']:,} balanced rows)",
        "early stop": "none (full budget)" if sc["early_stop_patience"] == 0 else f"val loss, patience {sc['early_stop_patience']} evals, after {sc['early_stop_min_evals']} evals",
        "checkpoint": f"best val2 {cl['select_metric']}",
        "label smoothing": cl["label_smoothing"],
        "normalisation": "log1p + global z-score, statistics refit on each training set",
        "replicates 1k / 5k / 10k / 100k / 8M": " / ".join(str(reps.get(n, 1)) for n in sizes),
        "partition 1k / 5k / 10k / 100k / 8M": " / ".join(routing[n]["partition"] for n in sizes),
        "walltime 1k / 5k / 10k / 100k / 8M": " / ".join(routing[n]["walltime"] for n in sizes),
        "analysis dumps": ", ".join(f"{k}={v}" for k, v in c.get("analysis", {}).items() if k != "collect") or "rep-0 val3 preds, fteval",  # collect is a parquet, not a dump
    }


table = {label: describe(exp) for label, (exp, _) in ARMS.items()}
fields = list(next(iter(table.values())).keys())
lines = ["| | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
for f in fields:
    cells = []
    for label, (exp, base) in ARMS.items():
        v = str(table[label][f])
        cells.append(v + (" *" if base and v != str(table[base][f]) and f not in ("experiment", "gwf group") else ""))
    lines.append(f"| {f} | " + " | ".join(cells) + " |")
lines += ["", "* differs from the early-stopped end-to-end arm of the same benchmark. Sources: scripts/experiments/<experiment>/config.yaml; "
          "encoder parameter counts from data/02_analysis/ssl_runs.parquet; step budgets by the trainer's rule (scripts/finetune.py compute_step_budget)."]
(OUT / "st5_recipes.md").write_text("\n".join(lines) + "\n")
pl.DataFrame([{"arm": label, "field": f, "value": str(table[label][f])} for label in ARMS for f in fields]).write_csv(OUT / "st5_recipes.csv")
print("\n".join(l for l in lines if l.startswith(("| encoder LR", "| steps", "| early", "| trainable", "| partition", "| head LR", "| schedule"))))
