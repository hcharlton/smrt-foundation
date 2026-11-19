"""Wall time of the fine-tune slurm jobs, from slurm accounting.

One question: how long did each fine-tune target run, per arm, partition
(gpu-short = one L40S, gpu-h200 = one H200) and train size? Elapsed is the
job's run time (staging + training + the in-run val2 evaluations); the
separate pred_* and fteval_* targets are not included. Latest COMPLETED
attempt per target. Writes jobs.csv (one row per job record) and stats.json
beside this script. Run on a GenomeDK node where sacct is available:

    python analysis/ft_walltime/collect.py
"""
import collections
import csv
import json
import re
import statistics
import subprocess
from pathlib import Path

START, END = "2026-08-25", "2026-09-21"
ARMS = ("finetune_example", "m6a_grid_2_2", "finetune_frozen_full", "m6a_frozen_full",
        "finetune_stable_joint", "m6a_stable_joint")
OUT = Path(__file__).resolve().parent

NAME = re.compile(r"^ft_(" + "|".join(ARMS) + r")_(random|ssl_58_best)_(d\d+_L\d)_n(\d+)(?:_r(\d))?$")


def seconds(elapsed):
    days = 0
    if "-" in elapsed:
        days, elapsed = elapsed.split("-")
    h, m, s = (int(x) for x in elapsed.split(":"))
    return int(days) * 86400 + h * 3600 + m * 60 + s


cmd = ["sacct", "-S", START, "-E", END, "-X", "-n", "-P",
       "--format=JobID,JobName%80,Partition,Elapsed,State,Start,End,NodeList"]
records = []
for line in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines():
    jobid, name, part, elapsed, state, start, end, node = line.split("|")
    m = NAME.match(name)
    if not m:
        continue
    arm, init, arch, n, rep = m.groups()
    records.append(dict(jobid=jobid, target=name, arm=arm, init=init, arch=arch, n=int(n),
                        rep=rep, partition=part, state=state, start=start, end=end,
                        node=node, elapsed=elapsed, elapsed_s=seconds(elapsed)))

with open(OUT / "jobs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    w.writeheader()
    w.writerows(records)

latest = {}
for r in records:
    if r["state"] == "COMPLETED" and (r["target"] not in latest or r["start"] > latest[r["target"]]["start"]):
        latest[r["target"]] = r

cells = collections.defaultdict(list)
for r in latest.values():
    cells[(r["arm"], r["partition"], r["n"])].append(r["elapsed_s"])
    cells[(r["arm"], r["partition"], r["n"], r["arch"])].append(r["elapsed_s"])

summary = []
for key in sorted(cells):
    v = cells[key]
    row = dict(arm=key[0], partition=key[1], n=key[2], arch=key[3] if len(key) == 4 else "all",
               jobs=len(v), min_s=min(v), median_s=int(statistics.median(v)), max_s=max(v))
    summary.append(row)

stats = dict(source="sacct, latest COMPLETED attempt per target", window=[START, END],
             partitions=dict(gpu_short="one L40S", gpu_h200="one H200"),
             records=len(records), completed_targets=len(latest), summary=summary)
with open(OUT / "stats.json", "w") as f:
    json.dump(stats, f, indent=1)

print(f"{len(records)} records, {len(latest)} completed targets")
for row in summary:
    if row["arch"] == "all":
        print(f"{row['arm']:22s} {row['partition']:9s} n={row['n']:>8d} jobs={row['jobs']:3d} "
              f"min {row['min_s']//60}:{row['min_s']%60:02d}  median {row['median_s']//60}:{row['median_s']%60:02d}  "
              f"max {row['max_s']//60}:{row['max_s']%60:02d}")
