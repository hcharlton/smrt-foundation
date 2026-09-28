"""Supplementary Table 2: the ssl_58 pretraining runs behind the headline figures.

One column per encoder (d128_L4, d256_L8, d512_L8, d768_L8 are the fine-tuned
models of Figs 2-4; d1024_L8 was pretrained but is not an analysis point, see
its column note). Every value is derived from the run's own artifacts, never typed in.
The raw reads happen once in scripts/ssl_collect.py; this script reads its
three parquets under data/02_analysis/:

  ssl_runs.parquet          per run dir: config.yaml fields (architecture, masking,
                            optimizer, schedule, batch, walltime), slurm-log facts
                            (dataset rows, parameter count, steps per epoch, logged
                            it/s), the surviving attempt's start, the auto_best
                            checkpoint's encoder parameter count (positional-encoding
                            buffer excluded) and git hash, and `selected` = the
                            segment holding the arch's auto_best checkpoint
  ssl_probe_curves.parquet  per milestone: val1 probe top-1 / AUROC and the
                            checkpoint's mtime (wall clock per milestone)
  ssl_attempts.parquet      per slurm job: node and start (TensorBoard event-file
                            name), end and reason (the CANCELLED line)

The selection rule is argmax of val1 probe top-1 over all milestones
(scripts/utils/select_best_ssl_checkpoint.py, no smoothing), plus the step-0
random-encoder probe. d1024 was trained as a 1M-step base run and a min-LR
continuation; the first two continuation attempts were killed (scheduler-reset
bug, negative_results 2026-05-11) and their milestones overwritten by the
third, so the timing of the continuation counts the surviving attempt only.
Outputs land beside this script: st2_pretraining_runs.csv,
st2_pretraining_runs.md, provenance.json.

  python report/pretraining_runs/make_table.py
"""

import json
import statistics
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
CURVES = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
ATTEMPTS = ROOT / "data/02_analysis/ssl_attempts.parquet"
ARCHS = {  # arch -> where the manuscript uses it (table column order)
    "d128_L4": "Figs 2-4, S3, S4 (fine-tuned)",
    "d256_L8": "Figs 2-4, S3, S4 (fine-tuned)",
    "d512_L8": "Figs 2-4, S3, S4 (fine-tuned)",
    "d768_L8": "Figs 2-4, S3, S4 (fine-tuned)",
    "d1024_L8": "excluded: base run + min-LR continuation, schedule not comparable (methodology 2026-09-11)",
}

runs_all, curves_all, attempts_all = (pl.read_parquet(p) for p in (RUNS, CURVES, ATTEMPTS))

table, provenance = {}, {}
for arch, used_in in ARCHS.items():
    runs = runs_all.filter(pl.col("arch") == arch).sort("segment").to_dicts()  # segments in training order
    assert runs, f"{arch}: not in {RUNS}"
    final = runs[-1]  # the run whose config and log describe the arch (the continuation for d1024)
    sel = next(r for r in runs if r["selected"])  # the segment holding the auto_best checkpoint
    curves = curves_all.filter(pl.col("arch") == arch).sort("step")
    attempts = attempts_all.filter(pl.col("arch") == arch).sort("segment", "attempt").to_dicts()
    best = curves.filter(pl.col("step") == sel["auto_best_step"]).row(0, named=True)
    best_auroc = curves.row(curves["probe_auroc"].arg_max(), named=True)  # what an AUROC rule would have picked
    step0 = curves.filter(pl.col("step") == 0).row(0, named=True)
    # wall clock: each run from its (surviving) job start to the milestone in question;
    # the selected checkpoint's hours count the segments before it in full
    hours_to_best = sum((r["last_milestone_mtime"] - r["job_start_epoch"]) / 3600 for r in runs if r["segment"] < sel["segment"]) \
        + (best["ckpt_mtime"] - sel["job_start_epoch"]) / 3600
    hours_total = sum((r["last_milestone_mtime"] - r["job_start_epoch"]) / 3600 for r in runs)
    eff = []
    for r in runs:
        ms = curves.filter(pl.col("run") == r["run"]).select("step", "ckpt_mtime").rows()
        eff += [(s1 - s0) / (t1 - t0) for (s0, t0), (s1, t1) in zip(ms, ms[1:])]
    global_batch = final["batch_size"] * final["num_processes"]
    assert final["rows_logged"] // global_batch == final["steps_per_epoch"]
    table[arch] = {
        "used in": used_in,
        "d_model / layers / heads": f'{final["d_model"]} / {final["n_layers"]} / {final["n_head"]}',
        "encoder parameters (PE buffer excluded)": sel["params_encoder"],
        "autoencoder parameters (encoder + decoder)": final["params_total"],
        "pretraining context (bases)": final["context"],
        "masking": f'p = {final["p_mask"]}, span {final["mask_size"]} bases, kinetics zeroed in place',
        "optimizer": f'{final["optimizer"]}, peak LR {final["max_lr"]:.0e}'.replace("e-0", "e-") + f', weight decay {final["weight_decay"]}, grad clip {final["grad_clip"]}',
        "schedule": f'warmup {int(final["pct_start"] * final["schedule_steps"]):,} steps, cosine to step {final["schedule_steps"]:,}, then constant 5% floor ({0.05 * final["max_lr"]:.1e})',
        "per-GPU batch x GPUs = global batch": f'{final["batch_size"]} x {final["num_processes"]} = {global_batch}',
        "training rows (4096-base segments, fwd + revcomp, as logged)": final["rows_logged"],
        "steps per epoch": final["steps_per_epoch"],
        "hardware": f'{final["gpus"]} x H100 (Gefion DGX node)',
        "jobs (node, start, end, reason)": "; ".join(
            f'{a["job"]} ({a["node"]}, {a["job_start"][:16]} to {a["end"][:16]}, {a["end_reason"]})' for a in attempts),
        "walltime requested": " + ".join(r["walltime"] for r in runs),
        "last milestone step": runs[-1]["last_step"],
        "wall-clock hours, all training": round(hours_total, 1),
        "GPU-hours, all training": round(hours_total * final["gpus"]),
        "it/s in the loop (median logged)": round(statistics.median([r["loop_it_s"] for r in runs]), 1),
        "it/s effective, milestone to milestone (median)": round(statistics.median(eff), 1),
        "selected checkpoint step (argmax val1 probe top-1)": sel["auto_best_step"],
        "val1 probe top-1 / AUROC at selection": f'{sel["auto_best_top1"]:.4f} / {sel["auto_best_auroc"]:.4f}',
        "val1 probe top-1 / AUROC at step 0 (random encoder)": f'{step0["probe_top1"]:.4f} / {step0["probe_auroc"]:.4f}',
        "best val1 probe AUROC over all milestones (step)": f'{best_auroc["probe_auroc"]:.4f} (step {best_auroc["step"]:,})',
        "hours from job start to selected checkpoint": round(hours_to_best, 1),
        "GPU-hours to selected checkpoint": round(hours_to_best * final["gpus"]),
        "epochs at selection": round(sel["auto_best_step"] / final["steps_per_epoch"], 2),
        "segments seen at selection (steps x global batch)": sel["auto_best_step"] * global_batch,
        "bases seen at selection": sel["auto_best_step"] * global_batch * final["context"],
        "git hash at selected checkpoint": sel["git_hash"],
    }
    provenance[arch] = {
        "run_dirs": [r["run_dir"] for r in runs],
        "slurm_logs": [a["slurm_log"] for a in attempts],
        "event_dirs": [r["event_dir"] for r in runs],
        "selected_checkpoint": sel["sel_ckpt"],
        "attempts": [{k: a[k] for k in ("job", "node", "job_start", "end", "end_reason")} for a in attempts],
        "milestones": {r["run"]: r["n_milestones"] for r in runs},
        "note": ("wall clock = milestone file mtimes (faststorage write completion) relative to the "
                 "job start encoded in the TensorBoard event-file name; for resumed runs only the "
                 "surviving attempt counts; epochs use the harness's steps-per-epoch (rows / global batch)"),
    }

facts = list(next(iter(table.values())).keys())
pl.DataFrame([{"arch": a, **{k: str(v) for k, v in row.items()}} for a, row in table.items()]).write_csv(OUT / "st2_pretraining_runs.csv")
md = ["| | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
for f in facts:
    md.append(f"| {f} | " + " | ".join(f"{table[a][f]:,}" if isinstance(table[a][f], int) else str(table[a][f]) for a in table) + " |")
md += ["", "Sources per row (collected by scripts/ssl_collect.py into data/02_analysis/ssl_{runs,probe_curves,attempts}.parquet): "
       "architecture, masking, optimizer, schedule, batch and walltime from each run's config.yaml; "
       "rows, parameter total, steps per epoch, it/s and the CANCELLED line from the slurm .out; job start and node from "
       "the TensorBoard event-file name under archive/training_logs/ssl/; wall clock per step from checkpoint mtimes; "
       "encoder parameters and git hash from the selected checkpoint; selection and probe values from probe_history_val1.csv "
       "(argmax top-1 over every milestone, verified one row per milestone). See provenance.json."]
(OUT / "st2_pretraining_runs.md").write_text("\n".join(md) + "\n")
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
print("\n".join(md[:2] + [l for l in md[2:] if l.startswith("| selected") or l.startswith("| hours") or l.startswith("| GPU") or l.startswith("| encoder")]))
print(f"wrote {OUT}/st2_pretraining_runs.csv, st2_pretraining_runs.md, provenance.json")
