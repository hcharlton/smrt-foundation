"""Budgeted checkpoint selection, pilot at d768 and 1,000 labels: one (series, replicate) run.

Every reported fine-tune run keeps the checkpoint with the best val2 accuracy over its eval schedule, scored
on 1,000,000 held-out rows. A run that trains on 1,000 labelled windows then spends a million more to stop.
The budgeted rule of ~/.claude/plans/ameliorate-pretraining-budget.md selects instead on a val2 chunk the
size of the train chunk, drawn as the train chunk is drawn (the next consecutive rows of val2 at the
replicate's per-class offset, about 3 molecules per class at 1,000), so the stated budget is 2n labels.

This script trains the main arm's run once (same config, chunk, seed, head init and batch stream as
finetune.py: data before model, set_seed before both, torch.randint on the CUDA generator) and evaluates
every eval point on both val2 sets, so one trajectory yields the checkpoint of each rule:

  reported   argmax of accuracy on the 1,000,000 val2 rows   (the rule of every reported run)
  auroc_1m   argmax of AUROC on the same rows                (the saved sibling of every reported run)
  budgeted   argmax of AUROC on the 1,000-row mirror chunk   (the rule under test)
  last       the last step of the budget                     (the pessimistic floor of selection_cost)

Each checkpoint (a CPU copy of the state at its first argmax) is scored on the 1,000,000 balanced val3 rows
that scripts/ft_eval.py scores, so the reported rule's val3 here must reproduce ft_metrics.parquet up to
torch.compile / bf16 noise, and the budgeted rule's val3 is the new number. No checkpoint file, no
results.csv: runs/<series>_r<rep>.json holds the curves and the four rules.

Series: stable_random = from scratch, stable_ssl = SSL fine-tuned (finetune_stable_joint_cpgv3), frozen_ssl =
frozen SSL (finetune_frozen_full_cpgv3); init ssl_58_best resolved as the workflow does (auto_best).
One L40S, about 15 minutes. gwf targets analysis_5mc_budgeted_selection_pilot_<series>_r<rep>.

  python analysis/5mc_budgeted_selection_pilot/run.py stable_ssl_r0

PILOT_SMOKE=1 runs the same code on the CPU with d128 and 2,000-row val sets into PILOT_OUT_DIR (a syntax
check, not a result).
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the configs name their stores relative to the repository root

import torch
import torch.nn as nn

from smrt_foundation.dataset import LabeledMemmapDataset
from scripts.finetune import (
    build_metrics, build_model, build_optimizer, compute_step_budget, evaluate, load_config, load_encoder,
    plan_batch_size, preload_to_gpu, prepare_data, resolve_arch, resolve_checkpoint, set_seed, smooth_targets,
)

SMOKE = os.environ.get("PILOT_SMOKE") == "1"
OUT = Path(os.environ.get("PILOT_OUT_DIR", Path(__file__).resolve().parent)) / "runs"
ARCH = "d128_L4" if SMOKE else "d768_L8"
N = 1_000                                   # labelled windows to fit, and as many to select on
VAL3_LIMIT = 2_000 if SMOKE else 1_000_000  # ft_eval's default: balanced val3 rows the reported scores are on
SSL_DIR = f"scripts/experiments/ssl_58_autoencoder_grid/size_{ARCH}_long"
SERIES = {  # name: (experiment config, checkpoint spec as the workflow passes it)
    "stable_random": ("scripts/experiments/finetune_stable_joint_cpgv3/config.yaml", None),
    "stable_ssl": ("scripts/experiments/finetune_stable_joint_cpgv3/config.yaml", f"auto_best:{SSL_DIR}"),
    "frozen_ssl": ("scripts/experiments/finetune_frozen_full_cpgv3/config.yaml", f"auto_best:{SSL_DIR}"),
}
RULES = {  # rule: (metric, val set) of the argmax
    "reported": ("accuracy", "val2_1m"),
    "auroc_1m": ("auroc", "val2_1m"),
    "budgeted": ("auroc", "mirror"),
}

series, rep = sys.argv[1].rsplit("_r", 1)
rep = int(rep)
config_path, ckpt_spec = SERIES[series]
tag = f"[pilot {series} r{rep}]"
t0 = time.time()

config = load_config(config_path)
if SMOKE:
    config["scaling"]["val_limit"] = 2_000
arch = resolve_arch(config, ARCH)
c = config["classifier"]
device = torch.device("cuda:0") if torch.cuda.is_available() and not SMOKE else torch.device("cpu")
checkpoint = resolve_checkpoint(ckpt_spec)
seed, offset = 42 + rep, rep * N  # finetune.py's replicate mapping; the mirror chunk takes the same offset in val2
print(f"{tag} arch={ARCH} config={config_path} init={checkpoint or 'random'} seed={seed} offset={offset} device={device}")

# The production order, so the head init and the batch stream are the twin's: seed, data, model.
set_seed(seed)
train_x, train_y, val_x, val_y, norm_fn = prepare_data(config, N, device, tag, offset)
n_train = len(train_x)
train_bs = plan_batch_size(c, n_train)
total_steps, steps_per_epoch, eval_steps = compute_step_budget(n_train, train_bs, config["scaling"])
model = build_model(arch)
if checkpoint is not None:
    load_encoder(model, checkpoint)
model = model.to(device)
optimizer, scheduler, head_lr, encoder_lr = build_optimizer(model, c, total_steps)
if device.type == "cuda":
    model = torch.compile(model)
unwrapped = model._orig_mod if hasattr(model, "_orig_mod") else model

# The two extra sets are loaded after the model is built: their loaders draw from the CPU generator,
# which the twin never consulted at this point, and the step loop samples on the device generator.
mirror_ds = LabeledMemmapDataset(config["pos_data_val"], config["neg_data_val"], limit=N, norm_fn=norm_fn,
                                 balance=True, offset=offset)
mirror_x, mirror_y = preload_to_gpu(mirror_ds, device)
val3_ds = LabeledMemmapDataset(str(Path(config["pos_data_train"]).parent / "val3"),
                               str(Path(config["neg_data_train"]).parent / "val3"),
                               limit=VAL3_LIMIT, norm_fn=norm_fn, balance=True)
val3_x, val3_y = preload_to_gpu(val3_ds, device)
print(f"{tag} rows: train {n_train:,} val2 {len(val_x):,} mirror {len(mirror_x):,} val3 {len(val3_x):,}; "
      f"bs={train_bs} total_steps={total_steps} eval points={len(eval_steps)}; loaded in {time.time() - t0:.0f} s")

criterion = nn.BCEWithLogitsLoss()
metrics = build_metrics(device)
eval_bs = c["batch_size"]
ls = float(c.get("label_smoothing", 0.0))
eval_set = set(eval_steps)


def snapshot():
    return {k: v.detach().to("cpu", copy=True) for k, v in unwrapped.state_dict().items()}


best = {rule: float("-inf") for rule in RULES}
kept, kept_step, kept_at = {}, {}, {}
curve = []
interval_loss, since = 0.0, 0
for step in range(1, total_steps + 1):  # the step loop of finetune.py, minus the writers
    model.train()
    idx = torch.randint(0, n_train, (train_bs,), device=train_x.device)
    x, y = train_x[idx], train_y[idx]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
        loss = criterion(logits, smooth_targets(y.unsqueeze(1), ls))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    interval_loss += loss.item()
    since += 1
    if step in eval_set:
        avg_train = interval_loss / max(since, 1)
        interval_loss, since = 0.0, 0
        on = {"val2_1m": evaluate(model, val_x, val_y, eval_bs, metrics, criterion),
              "mirror": evaluate(model, mirror_x, mirror_y, eval_bs, metrics, criterion)}
        point = {"step": step, "epochs": step / max(steps_per_epoch, 1), "train_loss": avg_train}
        for name, (results, avg_loss) in on.items():
            point[f"{name}_loss"] = avg_loss
            point[f"{name}_accuracy"] = results["accuracy"]
            point[f"{name}_auroc"] = results["auroc"]
        curve.append(point)
        for rule, (metric, which) in RULES.items():
            score = on[which][0][metric]
            if score > best[rule]:  # strict: the first argmax, as finetune.py keeps it
                best[rule] = score
                kept[rule], kept_step[rule], kept_at[rule] = snapshot(), step, dict(point)
        print(f"{tag} [{len(curve)}/{len(eval_steps)}] step={step} loss={avg_train:.4f} "
              f"val2 acc={point['val2_1m_accuracy']:.4f} auroc={point['val2_1m_auroc']:.4f} "
              f"mirror auroc={point['mirror_auroc']:.4f}")
kept["last"], kept_step["last"], kept_at["last"] = snapshot(), total_steps, dict(curve[-1])

rules = {}
for rule, state in kept.items():
    unwrapped.load_state_dict(state)
    results, avg_loss = evaluate(model, val3_x, val3_y, eval_bs, metrics, criterion)
    at = kept_at[rule]
    rules[rule] = {"step": kept_step[rule], "share_of_budget": kept_step[rule] / total_steps,
                   "val2_1m_accuracy": at["val2_1m_accuracy"], "val2_1m_auroc": at["val2_1m_auroc"],
                   "mirror_auroc": at["mirror_auroc"], "val3_auroc": results["auroc"],
                   "val3_top1": results["accuracy"], "val3_loss": avg_loss}
    print(f"{tag} {rule:9s} step {kept_step[rule]:4d}  val2 auroc {at['val2_1m_auroc']:.4f}  "
          f"mirror auroc {at['mirror_auroc']:.4f}  val3 auroc {results['auroc']:.4f}")

OUT.mkdir(parents=True, exist_ok=True)
out = OUT / f"{series}_r{rep}.json"
out.write_text(json.dumps({
    "series": series, "rep": rep, "arch": ARCH, "config": config_path, "git_hash": config["git_hash"],
    "checkpoint": checkpoint, "seed": seed, "train_offset": offset, "mirror_offset": offset,
    "n_train": n_train, "n_val2": len(val_x), "n_mirror": len(mirror_x), "n_val3": len(val3_x),
    "train_bs": train_bs, "total_steps": total_steps, "steps_per_epoch": steps_per_epoch, "eval_steps": eval_steps,
    "head_lr": head_lr, "encoder_lr": encoder_lr, "smoke": SMOKE, "wall_seconds": time.time() - t0,
    "rules": rules, "curve": curve,
}, indent=1))
print(f"{tag} wrote {out} in {time.time() - t0:.0f} s")
