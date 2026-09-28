"""The readout ladder from collect.py's stats.json: val3 AUROC against labelled windows, one line per representation,
mean over replicates with min-max whiskers, the no-model IPD floor as a dashed rule (the report's ladder conventions,
matplotlib instead of altair). Colours: ssl_58 readout takes the frozen-SSL orange of the report, ssl_64 a green not
in the report palette, the raw window and the untrained readout greys.

  python analysis/5mc_readout_ladder/plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
STYLE = {"ssl_58 d768 readout": ("#eb6834", "-"), "ssl_64 d768 readout": ("#1b9e77", "-"),
         "untrained d768 readout": ("#8a8984", "--"), "raw window": ("#52514e", ":")}

stats = json.loads((OUT / "stats.json").read_text())
rows = [r for r in stats["rows"] if r["selected"]]
levels = {}
for r in rows:
    levels.setdefault(r["representation"], {}).setdefault(r["size"], []).append(r["val3_auroc"])

fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
fig.set_facecolor("white"); ax.set_facecolor("white")
ax.axhline(FLOOR, color="#9c9c9c", linestyle=(0, (4, 4)), linewidth=1, label="IPD floor")
summary = []
for name, (colour, ls) in STYLE.items():
    if name not in levels:
        continue
    sizes = sorted(levels[name]); means = [np.mean(levels[name][s]) for s in sizes]
    lo = [min(levels[name][s]) for s in sizes]; hi = [max(levels[name][s]) for s in sizes]
    ax.plot(sizes, means, color=colour, linestyle=ls, marker="o", markersize=4.5, linewidth=2, label=name)
    ax.vlines(sizes, lo, hi, color=colour, linewidth=1.4)
    summary += [{"representation": name, "size": s, "mean": m, "lo": l, "hi": h, "n_reps": len(levels[name][s])} for s, m, l, h in zip(sizes, means, lo, hi)]
    print(name + ": " + "  ".join(f"{s // 1000}k {m:.3f}" for s, m in zip(sizes, means)))
sizes_all = sorted({r["size"] for r in rows})
ax.set_xscale("log"); ax.set_xticks(sizes_all); ax.set_xticklabels([f"{s // 1000}k" for s in sizes_all])
ax.set_xlabel("labelled windows"); ax.set_ylabel("val3 AUROC"); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Logistic readout on the fixed CpG store (cpg_v3), both views\nC selected on val2; mean over replicate chunks, whiskers min-max", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=9)
fig.savefig(OUT / "readout_ladder.png", dpi=200); fig.savefig(OUT / "readout_ladder.svg")
(OUT / "levels.json").write_text(json.dumps({"ipd_floor_auroc": FLOOR, "levels": summary}, indent=2))
print(f"wrote {OUT}/readout_ladder.png/.svg and levels.json")
