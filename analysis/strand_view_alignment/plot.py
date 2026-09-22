"""Two pictures of the strand-view defects and their fix, from the real stores.

Left: the dependency profile of the pretraining rows, eta2 of log IPD[t] by base[t + d] for d in -4 .. +4, in the
forward view (even rows) and the reverse view (odd rows) of the old store (yoran_raw.memmap, stats.json) and of the
v3 store (yoran_raw_v3.memmap, stats_v3.json). An aligned view has mass at d = -4 .. +1 and none beyond +2; the old
reverse view is the mirror image because its rows pair native-order sequence with reverse-strand kinetics for the
reverse-mapped half of the reads and noise for the other half (defects B and C).

Right: for the CpG windows (unmethylated library, first 400k train rows of shard_00000), eta2 of log IPD at window
position k by the base at position k', for the even and odd rows of the v2 store and of the v3 store. An aligned
view is a band along the diagonal k' = k - 4 .. k + 1; the v2 odd rows show the anti-diagonal k + k' = 27 .. 32
because their kinetics are mirrored inside the window (defect A). Computed here (a few seconds per panel).

The statistic. eta2 is the one-way ANOVA effect size: split the log IPD values at one position into four groups by
the base at another position and take the variance of the four group means over the total variance. It is the
fraction of the IPD's variance that knowing that base explains (0 to 1), identical to the R2 of regressing log IPD
on indicator variables for the base, and the variance-based cousin of the mutual information between the two
positions (I is about -log(1 - eta2) / 2 for Gaussian-like conditionals). It was chosen because the sequence is a
category with no numeric order (a correlation would need an arbitrary coding of A, C, G, T), because it sees any
shape of dependence, because it pools (the sampling floor is about 3 / n, 1e-5 here against signals of 0.005 to
0.01), and because it matches the physics: the polymerase's incorporation time depends on the bases it has just
passed and the one it is about to add, so an aligned row has mass at offsets -4 .. +1 and none beyond +2, a row
whose kinetics were mirrored inside the window has it on the anti-diagonal, and a row whose sequence was decoupled
from its kinetics has none anywhere. log1p because the IPD codes are heavy-tailed. The band masses are compared
rather than the argmax position because two offsets, -4 and +1, are both strong and the winner per position is a
coin toss. Positions 15 and 16 are the CpG every window is centred on: as base positions they are a single group
(always C, always G), so eta2 is exactly 0 there (the white columns); as IPD positions they carry the methylation
signal and a context fixed by the CG, so they are excluded from the statistic (the grey rows). Both stripes are
structural and identical in the v2 and v3 panels.

Outputs strand_view_alignment.png / .svg beside this script.   python analysis/strand_view_alignment/plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OLD, NEW = json.loads((OUT / "stats.json").read_text()), json.loads((OUT / "stats_v3.json").read_text())
CPG = {"v2 (old)": ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap/train/shard_00000.npy",
       "v3 (fixed)": ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"}
N_ROWS, CG = 400_000, (15, 16)
VIEW_COLOUR = {"even rows (forward view)": "#2a78d6", "odd rows (reverse view)": "#eb6834"}  # the keys of stats.json


def eta2_matrix(tok, ipd):
    """E[k, k'] = eta2 of log IPD at window position k by the base at position k': the share of IPD[k]'s variance
    explained by the four group means of base[k'] (between-group over total sum of squares). Rows k = 15, 16 (the CpG)
    are left nan and render grey; columns k' = 15, 16 are a single group and come out exactly 0 (white)."""
    E = np.full((32, 32), np.nan)
    for k in range(32):
        if k in CG:
            continue
        for kp in range(32):
            ok = tok[:, kp] < 4  # N tokens excluded
            v, g = ipd[ok, k], tok[ok, kp]
            n, s, m = np.bincount(g, minlength=4)[:4], np.bincount(g, weights=v, minlength=4)[:4], v.mean()
            has = n > 0
            E[k, kp] = (n[has] * (s[has] / n[has] - m) ** 2).sum() / ((v - m) ** 2).sum()
    return E


fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), gridspec_kw={"width_ratios": [1.35, 1, 1]}, constrained_layout=True)
offsets = [f"{d:+d}" for d in range(-4, 5)]
LABEL = {"even rows (forward view)": "forward view (even rows)", "odd rows (reverse view)": "reverse view (odd rows)"}
for ax, (title, stats, key) in zip(axes[:, 0], [("pretraining store: old (yoran_raw)", OLD, "ssl_eta2_by_offset"), ("pretraining store: v3 (yoran_raw_v3)", NEW, "ssl_v3_eta2_by_offset")]):
    ax.axvspan(-4.4, 1.4, color="#f0f0f0", zorder=0, label="aligned band, d = -4 .. +1")
    for view, colour in VIEW_COLOUR.items():
        ax.plot(range(-4, 5), [stats[key][view][d] for d in offsets], marker="o", color=colour, label=LABEL[view])
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("offset d of the base from the IPD position"); ax.set_ylabel("eta2 of log IPD[t] by base[t + d]")
    ax.set_xticks(range(-4, 5)); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.set_facecolor("white")
axes[0, 0].legend(frameon=False, fontsize=9, loc="upper center")

vmax = None
for row, (store, path) in enumerate(CPG.items()):
    w = np.asarray(np.load(path, mmap_mode="r")[:N_ROWS], dtype=np.float32)
    tok, ipd = w[:, :, 0].astype(int), np.log1p(w[:, :, 1])
    for col, (view, sl) in enumerate([("even rows (forward view)", slice(0, None, 2)), ("odd rows (reverse view)", slice(1, None, 2))], start=1):
        E = eta2_matrix(tok[sl], ipd[sl])
        vmax = vmax or float(np.nanpercentile(E, 99))
        ax = axes[row, col]
        im = ax.imshow(E, origin="lower", cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(f"CpG store {store}\n{LABEL[view]}", fontsize=10, loc="left")
        ax.set_xlabel("base position k'"); ax.set_ylabel("IPD position k")
        ax.plot([0, 31], [4, 35], color="#52514e", lw=0.6, ls="--"); ax.plot([0, 31], [-1, 30], color="#52514e", lw=0.6, ls="--")
        ax.set_xlim(-0.5, 31.5); ax.set_ylim(-0.5, 31.5); ax.grid(False)
fig.colorbar(im, ax=axes[:, 1:], shrink=0.5, label="eta2 of log IPD[k] by base[k']")
fig.suptitle("Strand views before and after the fix: where the sequence that explains an IPD value sits (dashed: the aligned band k' = k - 4 .. k + 1)", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "strand_view_alignment.png", dpi=200); fig.savefig(OUT / "strand_view_alignment.svg")
print(f"wrote {OUT}/strand_view_alignment.png/.svg")
