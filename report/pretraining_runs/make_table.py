"""Supplementary Table 2: the four pretraining runs behind every pretrained series, one column per encoder. Every value is
derived from the run's own artifacts, collected once by scripts/ssl_collect.py into three parquets: ssl_runs (config, log
facts, the oracle milestone), ssl_probe_curves (the in-training probe and the file time of every milestone) and ssl_attempts
(one row per slurm job). Writes st2_pretraining_runs.csv, st2_pretraining_runs.md and provenance.json beside this script."""

import json
import statistics
from datetime import datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
CURVES = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
ATTEMPTS = ROOT / "data/02_analysis/ssl_attempts.parquet"
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]  # table column order

df_runs, df_curves, df_attempts = (pl.read_parquet(p) for p in (RUNS, CURVES, ATTEMPTS))
assert df_runs.height == 4 and df_runs["selected"].all(), "one run per width, each holding its oracle milestone"

table, provenance = {}, {}
for arch in ARCHS:
    run = df_runs.row(by_predicate=pl.col("arch") == arch, named=True)
    curves = df_curves.filter(pl.col("arch") == arch).sort("step")
    attempts = df_attempts.filter(pl.col("arch") == arch).sort("attempt").to_dicts()  # slurm jobs in the order they ran; a resumed run has two
    oracle = curves.row(by_predicate=pl.col("step") == run["auto_best_step"], named=True)
    best_auroc = curves.row(curves["probe_auroc"].arg_max(), named=True)  # what an AUROC rule would have named
    step0 = curves.row(by_predicate=pl.col("step") == 0, named=True)
    # wall clock: every attempt from its start to its end; the oracle milestone's hours count the attempts before its file was written in full
    spans = [(datetime.fromisoformat(a["job_start"]).timestamp(), datetime.fromisoformat(a["end"]).timestamp()) for a in attempts]
    hours_total = sum(end - start for start, end in spans) / 3600
    hours_to_oracle = sum(min(end, oracle["ckpt_mtime"]) - start for start, end in spans if start < oracle["ckpt_mtime"]) / 3600
    files = curves.select("step", "ckpt_mtime").rows()
    rates = [(s1 - s0) / (t1 - t0) for (s0, t0), (s1, t1) in zip(files, files[1:])]  # steps per second between consecutive milestone files
    global_batch = run["batch_size"] * run["num_processes"]
    assert -(-run["rows_logged"] // global_batch) == run["steps_per_epoch"]  # the last, partial batch counts
    table[arch] = {
        "d_model / layers / heads": f'{run["d_model"]} / {run["n_layers"]} / {run["n_head"]}',
        "encoder parameters (PE buffer excluded)": run["params_encoder"],
        "autoencoder parameters (encoder + decoder)": run["params_total"],
        "pretraining context (bases)": run["context"],
        "masking": f'p = {run["p_mask"]}, span {run["mask_size"]} bases, kinetics zeroed in place',
        "optimizer": f'{run["optimizer"]}, peak LR {run["max_lr"]:.0e}'.replace("e-0", "e-") + f', weight decay {run["weight_decay"]}, grad clip {run["grad_clip"]}',
        "schedule": f'warmup {int(run["pct_start"] * run["schedule_steps"]):,} steps, cosine to step {run["schedule_steps"]:,}, then constant 5% floor ({0.05 * run["max_lr"]:.1e})',
        "per-GPU batch x GPUs = global batch": f'{run["batch_size"]} x {run["num_processes"]} = {global_batch}',
        "training rows (segments of the staged subset, as logged)": run["rows_logged"],
        "steps per epoch": run["steps_per_epoch"],
        "hardware": f'{run["gpus"]} x H200 (one GenomeDK node)',
        "jobs (node, start, end, reason)": "; ".join(
            f'{a["job"]} ({a["node"]}, {a["job_start"][:16]} to {a["end"][:16]}, {a["end_reason"]})' for a in attempts),
        "walltime requested": run["walltime"],
        "last milestone step": run["last_step"],
        "milestones saved (every 10,000 steps, step 0 included)": run["n_milestones"],
        "wall-clock hours, all training": round(hours_total, 1),
        "GPU-hours, all training": round(hours_total * run["gpus"]),
        "it/s in the loop (logged)": round(run["loop_it_s"], 1),
        "it/s effective, milestone to milestone (median)": round(statistics.median(rates), 1),
        "oracle milestone step (first maximum of probe top-1)": run["auto_best_step"],
        "probe top-1 / AUROC at the oracle milestone": f'{run["auto_best_top1"]:.4f} / {run["auto_best_auroc"]:.4f}',
        "probe top-1 / AUROC at step 0 (random encoder)": f'{step0["probe_top1"]:.4f} / {step0["probe_auroc"]:.4f}',
        "best probe AUROC over all milestones (step)": f'{best_auroc["probe_auroc"]:.4f} (step {best_auroc["step"]:,})',
        "hours of training to the oracle milestone": round(hours_to_oracle, 1),
        "epochs at the oracle milestone": round(run["auto_best_step"] / run["steps_per_epoch"], 2),
        "epochs at the last milestone": round(run["last_step"] / run["steps_per_epoch"], 2),
        "segments seen at the last milestone (steps x global batch)": run["last_step"] * global_batch,
        "bases seen at the last milestone": run["last_step"] * global_batch * run["context"],
        "git hash of the run": run["git_hash"],
    }
    provenance[arch] = {
        "run_dir": run["run_dir"],
        "event_dir": run["event_dir"],
        "oracle_checkpoint": run["sel_ckpt"],
        "attempts": [{k: a[k] for k in ("job", "node", "job_start", "end", "end_reason", "slurm_log")} for a in attempts],
        "note": ("wall clock = every attempt from its start to its end; the hours to a milestone stop at the time its file was "
                 "written; epochs use the harness's steps per epoch (rows / global batch)"),
    }

facts = list(table[ARCHS[0]])
pl.DataFrame([{"arch": a, **{k: str(v) for k, v in row.items()}} for a, row in table.items()]).write_csv(OUT / "st2_pretraining_runs.csv")
md = ["| | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
for fact in facts:
    md.append(f"| {fact} | " + " | ".join(f"{table[a][fact]:,}" if isinstance(table[a][fact], int) else str(table[a][fact]) for a in table) + " |")
md += ["", "Sources per row (collected by scripts/ssl_collect.py into data/02_analysis/ssl_{runs,probe_curves,attempts}.parquet): "
       "architecture, masking, optimizer, schedule, batch and walltime from each run's config.yaml; rows, parameter total, steps per "
       "epoch, it/s and each job's node, start and end from the job logs; the time of a milestone from its checkpoint file; encoder "
       "parameters and git hash from the oracle checkpoint; the probe from the in-training linear probe (500k CpG training windows, "
       "scored on val1, every 10,000 steps), its first maximum of top-1 being the oracle milestone. The fine-tuning runs choose "
       "their milestone on their own labels among 16 evenly spaced ones (Fig S11). See provenance.json."]
(OUT / "st2_pretraining_runs.md").write_text("\n".join(md) + "\n")
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
print("\n".join(md[:-2]))
