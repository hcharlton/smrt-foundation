"""Does fixing the CpG reverse view (defect A) move the reverse-view AUROC of the existing ssl_58 encoders toward the
forward view? Hypothesis: a correctly built reverse-view window is the same kind of object as a forward-view window,
which the encoder handles, so the odd rows of finetune_frozen_full_cpgv3 should move from about 0.60 toward 0.78 at 1k
(docs/indexing_bug_v3.md section 11). The random init is the control (from scratch was symmetric before, 0.613 / 0.612).

Reads the rep-0 val3 prediction dumps of the old arm (finetune_frozen_full, cpg_*_v2) and the new arm
(finetune_frozen_full_cpgv3, cpg_*_v3; same rows, same chunks) at their fixed run-dir paths
(scripts/experiments/<arm>/<init>/<arch>/n<size>/preds_val3.parquet, written by the pred_* targets), so it runs as soon as
the 1k / 5k / 10k dumps exist and needs no collector; cells whose dump is missing are listed and skipped. Scores AUROC on
all rows, the even rows (forward view) and the odd rows (reverse view) per (init, arch, size), and pairs the two arms per
cell. Outputs stats.json beside this script. CPU, seconds.

    python analysis/5mc_cpgv3_by_view/check.py
"""

import json
from pathlib import Path

import polars as pl
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ARMS = {"old (cpg_v2)": "finetune_frozen_full", "new (cpg_v3)": "finetune_frozen_full_cpgv3"}
INITS, ARCHS, SIZES = ("random", "ssl_58_best"), ("d128_L4", "d256_L8", "d512_L8", "d768_L8"), (1000, 5000, 10000, 100000, 8000000)

cells, missing = {}, []
for init in INITS:
    for arch in ARCHS:
        for size in SIZES:
            for arm, exp in ARMS.items():
                path = ROOT / "scripts/experiments" / exp / init / arch / f"n{size}" / "preds_val3.parquet"
                if not path.exists():
                    missing.append(str(path.relative_to(ROOT)))
                    continue
                d = pl.read_parquet(path, columns=["label", "row", "logit"])
                y, logit, parity = d["label"].to_numpy(), d["logit"].to_numpy().astype(float), d["row"].to_numpy() % 2
                cells.setdefault((init, arch, size), {})[arm] = {
                    "n": d.height, "all": float(roc_auc_score(y, logit)),
                    "forward_view": float(roc_auc_score(y[parity == 0], logit[parity == 0])),
                    "reverse_view": float(roc_auc_score(y[parity == 1], logit[parity == 1]))}

table = []
for (init, arch, size), arms in sorted(cells.items()):
    entry = {"init": init, "arch": arch, "size": size, **{arm: v for arm, v in arms.items()}}
    if len(arms) == 2:
        entry["new_minus_old"] = {k: arms["new (cpg_v3)"][k] - arms["old (cpg_v2)"][k] for k in ("all", "forward_view", "reverse_view")}
    table.append(entry)
    got = " | ".join(f"{arm}: all {v['all']:.3f} fwd {v['forward_view']:.3f} rev {v['reverse_view']:.3f}" for arm, v in arms.items())
    print(f"{init:12s} {arch:8s} {size:>8d}  {got}")
print(f"{len(missing)} dumps missing (cells skipped)")

(OUT / "stats.json").write_text(json.dumps({"arms": ARMS, "rows": "rep-0 val3 dumps at <arm>/<init>/<arch>/n<size>/preds_val3.parquet",
                                             "views": "even shard rows = forward view, odd = reverse view", "cells": table, "missing": missing}, indent=2))
print(f"wrote {OUT}/stats.json")
