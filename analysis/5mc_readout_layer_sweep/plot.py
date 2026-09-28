"""The layer sweep from collect.py's stats.json: val3 AUROC against latent position, one line per layer (viridis from
the stem to the top block), one panel per encoder; the centre position every head reads is marked. The panel title
names the best (layer, position) and the value at the default readout.

  python analysis/5mc_readout_layer_sweep/plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
stats = json.loads((OUT / "stats.json").read_text())
rows = [r for r in stats["rows"] if r["selected"]]
encoders = list(dict.fromkeys(r["encoder"] for r in rows))
layers = sorted({r["layer"] for r in rows}); positions = sorted({r["position"] for r in rows})
centre = stats["centre_position"]
cmap = plt.get_cmap("viridis", len(layers))

fig, axes = plt.subplots(1, len(encoders), figsize=(5.6 * len(encoders), 4.8), constrained_layout=True, sharey=True)
axes = np.atleast_1d(axes)
fig.set_facecolor("white")
summary = {}
for ax, name in zip(axes, encoders):
    table = {(r["layer"], r["position"]): r["val3_auroc"] for r in rows if r["encoder"] == name}
    for layer in layers:
        ys = [table[(layer, p)] for p in positions]
        ax.plot(positions, ys, color=cmap(layer), marker="o", markersize=3.5, linewidth=1.6, label="stem + PE" if layer == 0 else f"block {layer}")
    best = max(table, key=table.get); top = max(layers)
    summary[name] = {"best_layer": best[0], "best_position": best[1], "best_auroc": table[best], "default_readout_auroc": table[(top, centre)]}
    ax.axvline(centre, color="#9c9c9c", linestyle=(0, (4, 4)), linewidth=1)
    ax.set_facecolor("white")
    ax.set_title(f"{name}\nbest: layer {best[0]}, position {best[1]}, AUROC {table[best]:.3f}\ndefault readout (block {top}, position {centre}): {table[(top, centre)]:.3f}",
                 fontsize=9.5, loc="left")
    ax.set_xlabel("latent position (of 8; CpG in 3 and 4)"); ax.set_xticks(positions); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
    print(f"{name}: best layer {best[0]} position {best[1]} {table[best]:.4f} | default {table[(top, centre)]:.4f}")
axes[0].set_ylabel("val3 AUROC, 10k labelled windows"); axes[-1].legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle("Logistic readout per (layer, latent position) on the fixed CpG store (cpg_v3); C selected on val2", fontsize=10.5, x=0.01, ha="left")
fig.savefig(OUT / "layer_sweep.png", dpi=200); fig.savefig(OUT / "layer_sweep.svg")
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"wrote {OUT}/layer_sweep.png/.svg and summary.json")
