"""The m6A strand-view check as one figure, every panel titled with its test, criterion, measured value and verdict.

Reads only what check.py wrote (stats.json, per_fiber.parquet) and, for the reference lines of T1, the band-mass
ratios of the fixed 5mC store (analysis/strand_view_alignment/stats_v3.json).

Top row, T1 band mass: eta2 of log IPD at window position k by the base at position k', for strand 0, strand 1 and
the control (strand 1 with its kinetics mirrored inside the window, what defect A would have written). An aligned
view is a band along the diagonal, k' = k - 4 .. k + 1 (dashed); a mirrored one lies on the anti-diagonal
k + k' = 10 .. 15 (dotted). Window position 7 is the T every window is centred on: as IPD position it is the
site (grey row, excluded), as base position it is a single group (white column, eta2 exactly 0).
Bottom left, T2 offset profile: eta2 of IPD[k] by base[k + d] pooled over the window, both strands and the two
controls. Bottom middle, T3 per fiber: upstream minus downstream R2 per (fiber, strand) cell; molecules whose
sequence is decoupled from their kinetics scatter around 0 (the permuted control). Bottom right, T4 downstream:
val3 AUROC of strand 0 minus strand 1 per cell, with the criterion band.

Outputs m6a_strand_view_alignment.png / .svg beside this script.
gwf target analysis_m6a_strand_view_alignment_plot.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STATS = json.loads((OUT / "stats.json").read_text())
PER_FIBER = pl.read_parquet(OUT / "per_fiber.parquet")
CPG_V3 = json.loads((ROOT / "analysis/strand_view_alignment/stats_v3.json").read_text())["cpg_v3"]
S0, S1 = "strand 0 (T in the read, forward pass)", "strand 1 (A in the read, reverse pass)"
MIRRORED, PERMUTED = f"control, kinetics mirrored in the window, {S1}", f"control, kinetics permuted over rows, {S1}"
COLOUR = {S0: "#2a78d6", S1: "#eb6834", MIRRORED: "#52514e", PERMUTED: "#b5b4ae"}
LABEL = {S0: "strand 0 (T in the read, forward pass)", S1: "strand 1 (A in the read, reverse pass)",
         MIRRORED: "control: strand 1, kinetics mirrored in the window", PERMUTED: "control: strand 1, kinetics permuted over rows"}
SHORT = {S0: "strand 0", S1: "strand 1", MIRRORED: "control, mirrored", PERMUTED: "control, permuted"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.facecolor": "white", "axes.grid": False})
CENTRE = 7
T1, T2, T3, T4 = (STATS["tests"][t] for t in ("T1 band mass", "T2 offset profile", "T3 per fiber", "T4 downstream"))


def verdict(passed):
    return "no verdict (control)" if passed is None else ("PASS" if passed else "FAIL")


fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), constrained_layout=True)

# T1: the three eta2 matrices on one colour scale
matrices = {view: np.array([[np.nan if v is None else v for v in row] for row in STATS["eta2_matrix"][view]]) for view in (S0, S1, MIRRORED)}
vmax = float(np.nanpercentile(np.concatenate([m.ravel() for m in matrices.values()]), 99))
for ax, (view, E) in zip(axes[0], matrices.items()):
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#d9d9d9")
    im = ax.imshow(E, origin="lower", cmap=cmap, vmin=0, vmax=vmax)
    ax.plot([-0.5, 14.5], [3.5, 18.5], color="#52514e", lw=0.7, ls="--")   # k' = k - 4
    ax.plot([-0.5, 14.5], [-1.5, 13.5], color="#52514e", lw=0.7, ls="--")  # k' = k + 1
    ax.plot([-0.5, 14.5], [10.5, -4.5], color="#52514e", lw=0.7, ls=":")   # k + k' = 10
    ax.plot([-0.5, 14.5], [15.5, 0.5], color="#52514e", lw=0.7, ls=":")    # k + k' = 15
    r = T1["by_view"][view]
    ax.set_title(f"T1 band mass | {LABEL[view]}\nlocal / mirror = {r['local_over_mirror']:.2f} (criterion >= 2.0): {verdict(r['pass'])}", loc="left")
    ax.set_xlabel("base position k' in the window (7 = the centre T)"); ax.set_ylabel("IPD position k in the window")
    ax.set_xlim(-0.5, 14.5); ax.set_ylim(-0.5, 14.5); ax.set_xticks(range(0, 15, 2)); ax.set_yticks(range(0, 15, 2))
fig.colorbar(im, ax=axes[0], shrink=0.7, label="eta2 of log IPD[k] by base[k']")

# T2: offset profiles
ax = axes[1, 0]
ax.axvspan(-4.4, 1.4, color="#f0f0f0", zorder=0, label="aligned band, d = -4 .. +1")
offsets = [f"{d:+d}" for d in range(-4, 5)]
for view in (S0, S1, MIRRORED, PERMUTED):
    r = T2["by_view"][view]
    ax.plot(range(-4, 5), [r["ipd_eta2_by_offset"][d] for d in offsets], marker="o", ms=4, color=COLOUR[view],
            label=f"{SHORT[view]}: {r['up_over_down']:.1f}" + ("" if r["pass"] is None else f", {verdict(r['pass'])}"))
ax.set_title(f"T2 offset profile | up = mean at d = -4 .. -2,\ndown = mean at d = +2 .. +4; criterion up / down >= 3.0\nboth strands: {verdict(T2['pass'])}", loc="left")
ax.set_xlabel("offset d of the base from the IPD position"); ax.set_ylabel("eta2 of log IPD[k] by base[k + d]")
ax.set_xticks(range(-4, 5)); ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right", title="up / down")

# T3: per (fiber, strand) cell
ax = axes[1, 1]
bins = np.linspace(-0.08, 0.14, 56)
for s, view in ((0, S0), (1, S1)):
    c = PER_FIBER.filter(pl.col("strand") == s)
    r = T3["by_strand"][view]
    ax.hist((c["r2_upstream"] - c["r2_downstream"]).to_numpy(), bins=bins, histtype="step", lw=1.4, color=COLOUR[view],
            label=f"{SHORT[view]}: {r['share_upstream_above_downstream']:.3f} above 0, {verdict(r['pass'])}")
c = PER_FIBER.filter(pl.col("strand") == 1)
ax.hist((c["r2_upstream_permuted"] - c["r2_downstream_permuted"]).to_numpy(), bins=bins, histtype="step", lw=1.0, ls="--", color=COLOUR[PERMUTED],
        label=f"{SHORT[PERMUTED]}: {T3['by_strand'][S1]['control_permuted_share_upstream_above_downstream']:.3f} above 0")
ax.axvline(0, color="#52514e", lw=0.7)
ax.set_title(f"T3 per fiber | criterion upstream R2 above\ndownstream R2 in >= 0.90 of (fiber, strand) cells\nboth strands: {verdict(T3['pass'])}", loc="left")
ax.set_xlabel("R2 on the bases at -4 .. -2 minus R2 on the bases at +2 .. +4"); ax.set_ylabel("(fiber, strand) cells")
ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper right")

# T4: strand gap per cell
ax = axes[1, 2]
cells = list(T4["by_cell"])
gaps = [T4["by_cell"][c]["auroc_strand_gap"] for c in cells]
ax.axvspan(-0.01, 0.01, color="#f0f0f0", zorder=0, label="criterion, absolute gap < 0.01")
ax.axvline(0, color="#52514e", lw=0.7)
ax.scatter(gaps, range(len(cells)), color="#2a78d6", zorder=3)
ax.set_yticks(range(len(cells)))
ax.set_yticklabels([f"{c} ({T4['by_cell'][c]['all']['auroc']:.3f})" for c in cells])
ax.invert_yaxis(); ax.set_xlim(-0.03, 0.03)
ax.set_title(f"T4 downstream | d768, rep 0, overall AUROC in brackets\ncriterion absolute strand gap < 0.01\nevery cell: {verdict(T4['pass'])}", loc="left")
ax.set_xlabel("val3 AUROC, strand 0 minus strand 1")
ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")

reference = ", ".join(f"{view.split(' (')[0]} {d['local_over_mirror']:.1f}" for view, d in CPG_V3.items())
fig.suptitle(f"m6A store, strand views: {STATS['verdict']}. {STATS['sample']['rows']:,} negative windows, {STATS['sample']['fibers']:,} fibers "
             f"(T1 reference, local / mirror on the fixed 5mC store: {reference}). Dashed: the aligned band; dotted: the mirror band.", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / "m6a_strand_view_alignment.png", dpi=200); fig.savefig(OUT / "m6a_strand_view_alignment.svg")
print(f"wrote {OUT}/m6a_strand_view_alignment.png/.svg")
