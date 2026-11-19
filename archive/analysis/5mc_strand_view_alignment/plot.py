"""The 5mC and pretraining strand-view check as one figure, every panel titled with its test, criterion, measured
value and verdict. The twin of analysis/m6a_strand_view_alignment/plot.py; the old stores are the defective case.

Reads only what check.py wrote (stats.json, per_segment.parquet).

Top row, T1 band mass: eta2 of log IPD at window position k by the base at position k', CpG windows, the two
views of the old store and of the corrected store. An aligned view is a band along the diagonal,
k' = k - 4 .. k + 1 (dashed); a mirrored one lies on the anti-diagonal k + k' = 27 .. 32 (dotted). Positions 15
and 16 are the CpG: excluded as IPD positions (grey rows), constant as base positions (white columns).
Bottom row: T2 offset profile over the CpG windows and over the pretraining segments; T3 upstream minus
downstream R2 per pretraining segment (a decoupled read sits at 0, a mirrored one below); T4 val3 AUROC of the
forward view minus the reverse view per cell, with the criterion band.

Outputs 5mc_strand_view_alignment.png / .svg beside this script.
gwf target analysis_5mc_strand_view_alignment_plot.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
STATS = json.loads((OUT / "stats.json").read_text())
PER_SEGMENT = pl.read_parquet(OUT / "per_segment.parquet")
VIEWS = ["old store, forward view", "old store, reverse view", "corrected store, forward view", "corrected store, reverse view"]
COLOUR = {"forward view": "#2a78d6", "reverse view": "#eb6834"}
STYLE = {"old": "--", "corrected": "-"}
T = STATS["tests"]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.facecolor": "white", "axes.grid": False})


def verdict(passed):
    return "PASS" if passed else "FAIL"


def both(test):
    return f"old stores {verdict(test['pass']['old'])}, corrected stores {verdict(test['pass']['corrected'])}"


fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), constrained_layout=True)

# T1: four eta2 matrices on one colour scale
matrices = {v: np.array([[np.nan if x is None else x for x in row] for row in STATS["eta2_matrix"][v]]) for v in VIEWS}
vmax = float(np.nanpercentile(np.concatenate([m.ravel() for m in matrices.values()]), 99))
cmap = plt.get_cmap("Blues").copy()
cmap.set_bad("#d9d9d9")
for ax, (view, E) in zip(axes[0], matrices.items()):
    im = ax.imshow(E, origin="lower", cmap=cmap, vmin=0, vmax=vmax)
    for shift in (4, -1):   # k' = k - 4 and k' = k + 1
        ax.plot([-0.5, 31.5], [-0.5 + shift, 31.5 + shift], color="#52514e", lw=0.7, ls="--")
    for total in (27, 32):  # k + k' = 27 and 32
        ax.plot([-0.5, 31.5], [total + 0.5, total - 31.5], color="#52514e", lw=0.7, ls=":")
    r = T["T1 band mass"]["by_view"][view]
    ax.set_title(f"T1 band mass | CpG windows, {view}\nlocal / mirror = {r['local_over_mirror']:.2f} (criterion >= 2.0): {verdict(r['pass'])}", loc="left")
    ax.set_xlabel("base position k' in the window (15, 16 = the CpG)"); ax.set_ylabel("IPD position k in the window")
    ax.set_xlim(-0.5, 31.5); ax.set_ylim(-0.5, 31.5)
fig.colorbar(im, ax=axes[0], shrink=0.7, label="eta2 of log IPD[k] by base[k']")

# T2: offset profiles, windows and segments
offsets = [f"{d:+d}" for d in range(-4, 5)]
for ax, key, what in ((axes[1, 0], "T2 offset profile, CpG windows", "CpG windows"), (axes[1, 1], "T2 offset profile, pretraining segments", "pretraining segments")):
    ax.axvspan(-4.4, 1.4, color="#f0f0f0", zorder=0)
    for view in VIEWS:
        r = T[key]["by_view"][view]
        store, v = view.split(" store, ")
        ax.plot(range(-4, 5), [r["ipd_eta2_by_offset"][d] for d in offsets], marker="o", ms=4, color=COLOUR[v], ls=STYLE[store],
                label=f"{view}: {r['up_over_down']:.1f}, {verdict(r['pass'])}")
    ax.set_title(f"T2 offset profile | {what}\ncriterion up (d = -4 .. -2) / down (d = +2 .. +4) >= 3.0\n{both(T[key])}", loc="left")
    ax.set_xlabel("offset d of the base from the IPD position"); ax.set_ylabel("eta2 of log IPD[t] by base[t + d]")
    ax.set_xticks(range(-4, 5)); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", title="up / down")

# T3: per pretraining segment
ax = axes[1, 2]
bins = np.linspace(-0.12, 0.12, 61)
for view in VIEWS:
    store, v = view.split(" store, ")
    c = PER_SEGMENT.filter((pl.col("store") == store) & (pl.col("view") == v))
    r = T["T3 per read segment"]["by_view"][view]
    ax.hist((c["r2_upstream"] - c["r2_downstream"]).to_numpy(), bins=bins, histtype="step", lw=1.3, color=COLOUR[v], ls=STYLE[store],
            label=f"{view}: {r['share_upstream_above_downstream']:.3f} above 0, {verdict(r['pass'])}")
ax.axvline(0, color="#52514e", lw=0.7)
ax.set_title(f"T3 per read segment | pretraining segments\ncriterion upstream R2 above downstream R2 in >= 0.90 of segments\n{both(T['T3 per read segment'])}", loc="left")
ax.set_xlabel("R2 on the bases at -4 .. -2 minus R2 on the bases at +2 .. +4"); ax.set_ylabel("segments")
ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper left")

# T4: view gap per cell
ax = axes[1, 3]
cells = list(T["T4 downstream"]["by_cell"])
ax.axvspan(-0.02, 0.02, color="#f0f0f0", zorder=0, label="criterion, absolute gap < 0.02")
ax.axvline(0, color="#52514e", lw=0.7)
ax.scatter([T["T4 downstream"]["by_cell"][c]["auroc_view_gap"] for c in cells], range(len(cells)),
           color=["#8a8984" if c.startswith("old") else "#2a78d6" for c in cells], zorder=3)
ax.set_yticks(range(len(cells)))
ax.set_yticklabels([f"{c} ({T['T4 downstream']['by_cell'][c]['auroc']['all']:.3f})" for c in cells])
ax.invert_yaxis()
ax.set_title(f"T4 downstream | d768, rep 0, overall AUROC in brackets\ncriterion absolute view gap < 0.02\n{both(T['T4 downstream'])}", loc="left")
ax.set_xlabel("val3 AUROC, forward view minus reverse view")
ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")

fig.suptitle(f"5mC windows and pretraining segments, strand views: old stores {STATS['verdict']['old']}, corrected stores {STATS['verdict']['corrected']}. "
             f"Dashed: the aligned band; dotted: the mirror band.", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "5mc_strand_view_alignment.png", dpi=200); fig.savefig(OUT / "5mc_strand_view_alignment.svg")
print(f"wrote {OUT}/5mc_strand_view_alignment.png/.svg")
