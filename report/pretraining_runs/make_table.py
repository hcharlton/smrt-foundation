"""Supplementary Table 2: the ssl_58 pretraining runs behind the headline figures.

One column per encoder (d128_L4, d256_L8, d512_L8, d768_L8 are the fine-tuned
models of Figs 2-5; d1024_L8 appears only in the pretraining-probe panel of
Fig 3b). Every value is derived from the run's own artifacts, never typed in:

  config.yaml                 architecture, masking, optimizer, schedule, batch, walltime
  <jobid>.out (slurm log)     dataset rows, parameter count, steps per epoch, the
                              CANCELLED line (node, reason, time), logged it/s
  archive/training_logs/ssl/<run>/events.out.tfevents.<epoch>.<host>.*
                              job start time and node per attempt
  checkpoints/step_<N>.pt     wall clock per milestone (file mtime); the selected
                              checkpoint's encoder tensor count (positional-encoding
                              buffer excluded) and git hash
  probe_history_val1.csv      the selection rule: argmax of val1 probe top-1 over all
                              milestones (scripts/utils/select_best_ssl_checkpoint.py,
                              no smoothing), plus the step-0 random-encoder probe

d1024 was trained as a 1M-step base run and a min-LR continuation; the first
two continuation attempts were killed (scheduler-reset bug, negative_results
2026-05-11) and their milestones overwritten by the third, so the timing of
the continuation counts the surviving attempt only. Outputs land beside this
script: st2_pretraining_runs.csv, st2_pretraining_runs.md, provenance.json.

  python report/pretraining_runs/make_table.py
"""

import datetime as dt
import json
import re
import statistics
from pathlib import Path

import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GRID = ROOT / "scripts/experiments/ssl_58_autoencoder_grid"
LOGS = ROOT / "archive/training_logs/ssl"
RUNS = {  # arch -> (run dirs in training order, where the manuscript uses it)
    "d128_L4": (["size_d128_L4_long"], "Figs 2-5 (fine-tuned)"),
    "d256_L8": (["size_d256_L8_long"], "Figs 2-5 (fine-tuned)"),
    "d512_L8": (["size_d512_L8_long"], "Figs 2-5 (fine-tuned)"),
    "d768_L8": (["size_d768_L8_long"], "Figs 2-5 (fine-tuned)"),
    "d1024_L8": (["size_d1024_L8", "size_d1024_L8_long"], "Fig 3b only (probe)"),
}
PE_BUFFER = "pe.pe"  # the sinusoidal positional-encoding buffer stored in encoder_state_dict
CANCEL = re.compile(r"JOB (\d+) ON (\S+) CANCELLED AT (\S+) DUE (?:TO|to) (.+?) \*\*\*")


def ts(epoch):
    return dt.datetime.fromtimestamp(epoch)


def read_run(name):
    """Facts for one run directory."""
    d = GRID / name
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    s2v, res = cfg["smrt2vec"], cfg["resources"]
    logs = sorted(d.glob("[0-9]*.out"), key=lambda p: int(p.stem))
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    rows_logged = int(re.search(r"SSL dataset: (\d+) reads", text).group(1))
    params_total = int(re.search(r"Model parameters: ([\d,]+)", text).group(1).replace(",", ""))
    steps_per_epoch = int(re.search(r"Steps per epoch: (\d+)", text).group(1))
    loop_rates = [float(x) for x in re.findall(r" ([\d.]+) it/s", text)]
    milestones = sorted((int(m.group(1)), p.stat().st_mtime) for p in (d / "checkpoints").glob("step_*.pt")
                        if (m := re.search(r"step_(\d+)\.pt$", p.name)))
    events = sorted((LOGS / f"58_autoencoder_grid_{name[5:]}").glob("events.out.tfevents.*"),
                    key=lambda p: int(p.name.split(".")[3]))
    assert len(events) == len(logs), f"{name}: {len(events)} event files vs {len(logs)} slurm logs"
    attempts = []
    for ev, log in zip(events, logs):  # one event file and one slurm log per job, both in time order
        epoch, host = ev.name.split(".")[3:5]
        m = CANCEL.search(log.read_text(errors="replace"))
        if m:
            assert m.group(2) == host and int(m.group(1)) == int(log.stem), f"{name}: log/event mismatch"
        attempts.append({"job": int(log.stem), "node": host,
                         "job_start": ts(int(epoch)).isoformat(timespec="seconds"),
                         "end": m.group(3) if m else ts(milestones[-1][1]).isoformat(timespec="seconds"),
                         "end_reason": m.group(4).strip() if m else "completed (total_steps reached)"})
    probe = pl.read_csv(d / "probe_history_val1.csv").sort("step")
    assert probe.height == len(milestones), f"{name}: val1 probe rows != milestones"
    return {
        "name": name, "cfg": s2v, "gpus": int(res["gres"].split(":")[-1]), "walltime": res["walltime"],
        "num_processes": res["num_processes"], "rows_logged": rows_logged, "params_total": params_total,
        "steps_per_epoch": steps_per_epoch, "loop_it_s": statistics.median(loop_rates),
        "attempts": attempts, "milestones": milestones, "probe": probe,
        "job_start": dt.datetime.fromisoformat(attempts[-1]["job_start"]).timestamp(),  # surviving attempt
    }


def encoder_facts(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["encoder_state_dict"]
    return {"params_encoder": sum(v.numel() for k, v in sd.items() if k != PE_BUFFER),
            "git_hash": ck["config"].get("git_hash")}


table, provenance = {}, {}
for arch, (names, used_in) in RUNS.items():
    runs = [read_run(n) for n in names]
    base, final = runs[0], runs[-1]
    cfg = final["cfg"]
    probe = pl.concat([r["probe"] for r in runs]).unique("step").sort("step")
    best = probe.row(probe["probe_top1"].arg_max(), named=True)  # first max = the auto_best rule
    best_auroc = probe.row(probe["probe_auroc"].arg_max(), named=True)  # what an AUROC rule would have picked
    step0 = probe.filter(pl.col("step") == 0).row(0, named=True)
    best_run = next(r for r in runs if any(s == best["step"] for s, _ in r["milestones"]))
    best_mtime = dict(best_run["milestones"])[best["step"]]
    # wall clock: each run from its (surviving) job start to the milestone in question
    hours_to_best = sum((r["milestones"][-1][1] - r["job_start"]) / 3600 for r in runs if r is not best_run) \
        + (best_mtime - best_run["job_start"]) / 3600
    hours_total = sum((r["milestones"][-1][1] - r["job_start"]) / 3600 for r in runs)
    eff = [(s1 - s0) / (t1 - t0) for r in runs for (s0, t0), (s1, t1) in zip(r["milestones"], r["milestones"][1:])]
    global_batch = cfg["batch_size"] * final["num_processes"]
    assert final["rows_logged"] // global_batch == final["steps_per_epoch"]
    enc = encoder_facts(GRID / best_run["name"] / "checkpoints" / f"step_{best['step']}.pt")
    table[arch] = {
        "used in": used_in,
        "d_model / layers / heads": f'{cfg["d_model"]} / {cfg["n_layers"]} / {cfg["n_head"]}',
        "encoder parameters (PE buffer excluded)": enc["params_encoder"],
        "autoencoder parameters (encoder + decoder)": final["params_total"],
        "pretraining context (bases)": cfg["context"],
        "masking": f'p = {cfg["p_mask"]}, span {cfg["mask_size"]} bases, kinetics zeroed in place',
        "optimizer": f'{cfg["optimizer"]}, peak LR {cfg["max_lr"]:.0e}'.replace("e-0", "e-") + f', weight decay {cfg["weight_decay"]}, grad clip {cfg["grad_clip"]}',
        "schedule": f'warmup {int(cfg["pct_start"] * cfg["schedule_steps"]):,} steps, cosine to step {cfg["schedule_steps"]:,}, then constant 5% floor ({0.05 * cfg["max_lr"]:.1e})',
        "per-GPU batch x GPUs = global batch": f'{cfg["batch_size"]} x {final["num_processes"]} = {global_batch}',
        "training rows (4096-base segments, fwd + revcomp, as logged)": final["rows_logged"],
        "steps per epoch": final["steps_per_epoch"],
        "hardware": f'{final["gpus"]} x H100 (Gefion DGX node)',
        "jobs (node, start, end, reason)": "; ".join(
            f'{a["job"]} ({a["node"]}, {a["job_start"][:16]} to {a["end"][:16]}, {a["end_reason"]})'
            for r in runs for a in r["attempts"]),
        "walltime requested": " + ".join(r["walltime"] for r in runs),
        "last milestone step": runs[-1]["milestones"][-1][0],
        "wall-clock hours, all training": round(hours_total, 1),
        "GPU-hours, all training": round(hours_total * final["gpus"]),
        "it/s in the loop (median logged)": round(statistics.median([x for r in runs for x in [r["loop_it_s"]]]), 1),
        "it/s effective, milestone to milestone (median)": round(statistics.median(eff), 1),
        "selected checkpoint step (argmax val1 probe top-1)": best["step"],
        "val1 probe top-1 / AUROC at selection": f'{best["probe_top1"]:.4f} / {best["probe_auroc"]:.4f}',
        "val1 probe top-1 / AUROC at step 0 (random encoder)": f'{step0["probe_top1"]:.4f} / {step0["probe_auroc"]:.4f}',
        "best val1 probe AUROC over all milestones (step)": f'{best_auroc["probe_auroc"]:.4f} (step {best_auroc["step"]:,})',
        "hours from job start to selected checkpoint": round(hours_to_best, 1),
        "GPU-hours to selected checkpoint": round(hours_to_best * final["gpus"]),
        "epochs at selection": round(best["step"] / final["steps_per_epoch"], 2),
        "segments seen at selection (steps x global batch)": best["step"] * global_batch,
        "bases seen at selection": best["step"] * global_batch * cfg["context"],
        "git hash at selected checkpoint": enc["git_hash"],
    }
    provenance[arch] = {
        "run_dirs": [str((GRID / n).relative_to(ROOT)) for n in names],
        "slurm_logs": [str(p.relative_to(ROOT)) for n in names for p in sorted((GRID / n).glob("[0-9]*.out"))],
        "event_dirs": [str((LOGS / f"58_autoencoder_grid_{n[5:]}").relative_to(ROOT)) for n in names],
        "selected_checkpoint": str((GRID / best_run["name"] / "checkpoints" / f"step_{best['step']}.pt").relative_to(ROOT)),
        "attempts": [a for r in runs for a in r["attempts"]],
        "milestones": {r["name"]: len(r["milestones"]) for r in runs},
        "note": ("wall clock = milestone file mtimes (faststorage write completion) relative to the "
                 "job start encoded in the TensorBoard event-file name; for resumed runs only the "
                 "surviving attempt counts; epochs use the harness's steps-per-epoch (rows / global batch)"),
    }

facts = list(next(iter(table.values())).keys())
pl.DataFrame([{"arch": a, **{k: str(v) for k, v in row.items()}} for a, row in table.items()]).write_csv(OUT / "st2_pretraining_runs.csv")
md = ["| | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
for f in facts:
    md.append(f"| {f} | " + " | ".join(f"{table[a][f]:,}" if isinstance(table[a][f], int) else str(table[a][f]) for a in table) + " |")
md += ["", "Sources per row: architecture, masking, optimizer, schedule, batch and walltime from each run's config.yaml; "
       "rows, parameter total, steps per epoch, it/s and the CANCELLED line from the slurm .out; job start and node from "
       "the TensorBoard event-file name under archive/training_logs/ssl/; wall clock per step from checkpoint mtimes; "
       "encoder parameters and git hash from the selected checkpoint; selection and probe values from probe_history_val1.csv "
       "(argmax top-1 over every milestone, verified one row per milestone). See provenance.json."]
(OUT / "st2_pretraining_runs.md").write_text("\n".join(md) + "\n")
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
print("\n".join(md[:2] + [l for l in md[2:] if l.startswith("| selected") or l.startswith("| hours") or l.startswith("| GPU") or l.startswith("| encoder")]))
print(f"wrote {OUT}/st2_pretraining_runs.csv, st2_pretraining_runs.md, provenance.json")
