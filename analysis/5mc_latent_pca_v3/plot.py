"""The figure that exposed the bug, redone on the fixed store: the pretrained readout's first two PCs coloured by
strand view, old CpG store (analysis/5mc_latent_pca) beside the v3 store (collect.py here). On the old store PC1 was
the view (r +0.89) and the class structure sat in the forward-view rows only; on the v3 store the views overlap and
the best component separates the classes on both views alike. Titles carry r(PC1, view) and the best PC's AUROC per view.

Reading the titles. r(PC1, view) is the correlation of the leading component with row parity (0 = forward view,
1 = reverse view): near 1 the encoder's largest axis of variation is which of the two window constructions it was
shown, which can only happen if the two constructions are different kinds of object; near 0 the two views are
interchangeable to the encoder, as they should be for a strand-symmetric chemistry. The per-view AUROC is the best
single component used as a score, restricted to the rows of one view; equal values mean the class axis is the same
axis on both views. No label enters the PCA, so this is the unsupervised counterpart of the by-view ladder. The
physical evidence that the v3 odd rows are aligned (and the v2 odd rows mirrored) is the eta2 analysis of
analysis/strand_view_alignment/plot.py.

  python analysis/5mc_latent_pca_v3/plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STORES = {"old CpG store (cpg_v2)": ROOT / "analysis/5mc_latent_pca/stats.json", "fixed CpG store (cpg_v3)": OUT / "stats.json"}
VIEW_COLOUR = {"forward": "#2a78d6", "reverse": "#eb6834"}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
for ax, (store, path) in zip(axes, STORES.items()):
    s = json.loads(path.read_text())["encoders"]["ssl_58_best"]["centre"]
    pts, best = s["points"], max(range(len(s["pc_auroc"])), key=s["pc_auroc"].__getitem__)
    for view, colour in VIEW_COLOUR.items():
        xs = [x for x, v in zip(pts["pc1"], pts["view"]) if v == view]; ys = [y for y, v in zip(pts["pc2"], pts["view"]) if v == view]
        ax.scatter(xs, ys, s=7, alpha=0.45, color=colour, label=f"{view} view ({len(xs)} windows)", linewidths=0)
    ax.set_title(f"{store}\nr(PC1, view) = {s['pc_view_corr'][0]:+.2f}; best PC{best + 1} AUROC forward {s['pc_auroc_by_view']['forward'][best]:.3f}, reverse {s['pc_auroc_by_view']['reverse'][best]:.3f}",
                 fontsize=10, loc="left")
    ax.set_xlabel(f"PC1 ({s['explained_variance_ratio'][0]:.1%} of variance)"); ax.set_ylabel(f"PC2 ({s['explained_variance_ratio'][1]:.1%})")
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.set_facecolor("white")
axes[0].legend(frameon=False, fontsize=9, markerscale=3)
fig.suptitle("Pretrained d768 readout (ssl_58, centre latent), 1,500 windows per class, coloured by strand view", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "pca_readout_by_view.png", dpi=200); fig.savefig(OUT / "pca_readout_by_view.svg")
print(f"wrote {OUT}/pca_readout_by_view.png/.svg")
