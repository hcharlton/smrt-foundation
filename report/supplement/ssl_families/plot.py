"""Supplement Fig S12: the pretext objective against the transfer probe, invariant to the training budget.

Ten pretraining designs were tried before the in-place masked autoencoder was kept (tracking/ssl_lineage.md).
Five objective families ran on the same corpus under the same harness with the same in-training probe, but
their budgets differ by a factor of thirty (120,000 to 3.9M steps), so no endpoint comparison is fair. This
figure compares them in two ways that do not depend on where a run stopped.

(a) Best probe top-1 reached within a step budget, against the budget, one line per run, one panel per width.
    The curve of a run is the running maximum of its probe over the evaluations up to the budget, drawn as a
    step function: the checkpoint the probe selection rule would pick with that budget. The shaded band is
    the prefix every run of the panel completed; inside it the comparison is budget-matched by construction.
    Dashed grey: the probe of the randomly initialised ssl_58 encoder (its step 0). ssl_59 logged step 0 too
    (printed, not drawn: its sparse encoder is another architecture); the contrastive runs start at 10,000.
(b) The same curves against input positions processed (steps x per-rank batch x ranks x crop length x views),
    the budget in work rather than in optimiser steps: the global batch and the crop differ between families
    and between the ssl_58 widths. The band is the range every run of the panel covers.
(c) Spearman correlation of probe top-1 with the step, one point per run: positive when training on the
    objective improved the transfer probe, negative when it eroded it. A rank statistic, so invariant to the
    budget, the schedule and the loss scale.

Printed, what the log row quotes: per width the shared prefix in steps and in positions, the random-init
probe, and the budget from which the lowest ssl_58 ladder stays above the highest ladder of each other family
(or that it never does, with the gap at the end of the prefix); per run the first, best and last probe and the
Spearman r; per family the sign count of r and the number of runs whose best evaluation was their first.

Source: report/supplement/ssl_families/probe.parquet beside this script, written by collect.py in this folder
from the archived TensorBoard event files (one row per probe evaluation; the same probe in every run: 500,000
CpG windows of the earlier window build, top-1 at 0.5 on its validation split). These are not the S4 / ST2
values (the val1 reprobe of ssl_58); they are the only probe every family shares. Caveat for the caption:
ssl_54 to ssl_57 trained under the scheduler bug (the cosine bottomed at one eighth of the configured
horizon; negative_results 2026-05-04), ssl_58 and ssl_59 did not.

  python report/supplement/ssl_families/plot.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
DATA = OUT / "probe.parquet"  # written by collect.py beside this script
KEPT = "autoencoder"
OBJECTIVES = {  # family key: legend label, short label for panel (c), colour; in legend order
    "autoencoder": ("masked autoencoder, in-place masking (ssl_58, kept)", "in-place AE (kept)", "#104281"),
    "mae": ("masked autoencoder, sparse encoder (ssl_59)", "sparse-encoder MAE", "#8c6bb1"),
    "inputmask": ("contrastive masked prediction (ssl_57)", "contrastive masked pred.", "#e08214"),
    "simclr_augment": ("SimCLR, augmentation invariance (ssl_54, ssl_55)", "SimCLR, augmentation", "#c0392b"),
    "simclr_neighbour": ("SimCLR, neighbour invariance (ssl_56)", "SimCLR, neighbour", "#7f8c1e"),
}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
CADENCE = 10_000
GREY, INK = "#9c9c9c", "#33302e"
W, H = 190, 160

# ---------------------------------------------------------------- data
df = pl.read_parquet(DATA).sort("family", "run", "step")
assert set(df["family"].unique()) <= set(OBJECTIVES) and set(df["arch"].unique()) <= set(ARCHS), "unknown family or width"
assert (df["step"] % CADENCE == 0).all(), "a probe step off the cadence"
labels = {k: v[0] for k, v in OBJECTIVES.items()}
evals = (df.filter(pl.col("step") > 0)
         .with_columns((pl.col("step") * pl.col("positions_per_step")).alias("positions"),
                       pl.col("family").replace_strict(labels).alias("objective"))
         .with_columns(pl.col("probe_top1").cum_max().over("run").alias("best_top1")))
random_init = df.filter(pl.col("step") == 0)  # the untrained encoder; logged by ssl_58 and ssl_59, not by the contrastive runs


def rank(x):
    """Average ranks, 1 = smallest; tied values share their mean rank."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    uniq, inv, count = np.unique(x, return_inverse=True, return_counts=True)
    if (count > 1).any():
        r = np.bincount(inv, weights=r)[inv] / count[inv]
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1]) if y.std() > 0 else float("nan")


rows = []
for (run,), g in evals.group_by("run", maintain_order=True):
    steps, t1 = g["step"].to_numpy(), g["probe_top1"].to_numpy()
    i = int(np.argmax(t1))  # first argmax, the selection rule
    rows.append({"run": run, "family": g["family"][0], "objective": g["objective"][0], "arch": g["arch"][0],
                 "n": len(g), "first_step": int(steps[0]), "last_step": int(steps[-1]), "first_top1": float(t1[0]),
                 "best_top1": float(t1[i]), "best_step": int(steps[i]), "last_top1": float(t1[-1]),
                 "rho": spearman(steps, t1), "positions_per_step": int(g["positions_per_step"][0])})
runs = pl.DataFrame(rows).sort("family", "arch", "run")


def ladder_at(e, grid):
    """best_top1 of every run of `e` at every step of `grid` (the running maximum does not move between
    evaluations, so the last evaluation at or before a grid step is exact). {run: array}."""
    out = {}
    for (run,), g in e.group_by("run", maintain_order=True):
        s, b = g["step"].to_numpy(), g["best_top1"].to_numpy()
        idx = np.searchsorted(s, grid, side="right") - 1
        assert (idx >= 0).all(), f"{run}: the grid starts before its first evaluation"
        out[run] = b[idx]
    return out


def ahead_from(kept_min, other_max, grid):
    """The first grid step from which kept_min >= other_max holds to the end of the grid, or None."""
    ok = kept_min >= other_max
    if ok.all():
        return int(grid[0])
    if ok[-1]:
        return int(grid[np.max(np.where(~ok)[0]) + 1])
    return None


prefix, verdicts = {}, {}
for arch in ARCHS:
    r, e = runs.filter(pl.col("arch") == arch), evals.filter(pl.col("arch") == arch)
    if r.height == 0:
        continue
    span = e.group_by("run").agg(pl.col("positions").min().alias("lo"), pl.col("positions").max().alias("hi"))
    prefix[arch] = {"n_runs": r.height, "step_lo": int(r["first_step"].max()), "step_hi": int(r["last_step"].min()),
                    "pos_lo": float(span["lo"].max()), "pos_hi": float(span["hi"].min()),
                    "random_init": [float(v) for v in random_init.filter((pl.col("arch") == arch) & (pl.col("family") == KEPT))["probe_top1"]],
                    "random_init_other": {row["run"]: row["probe_top1"] for row in
                                          random_init.filter((pl.col("arch") == arch) & (pl.col("family") != KEPT)).iter_rows(named=True)}}
    grid = np.arange(prefix[arch]["step_lo"], prefix[arch]["step_hi"] + 1, CADENCE)
    at = ladder_at(e, grid)
    kept_runs = r.filter(pl.col("family") == KEPT)["run"].to_list()
    others = [f for f in OBJECTIVES if f != KEPT and f in set(r["family"])]
    if not kept_runs or not others:
        continue
    kept_min = np.min([at[k] for k in kept_runs], axis=0)
    for fam in others + ["all"]:
        fam_runs = r.filter(pl.col("family") != KEPT if fam == "all" else pl.col("family") == fam)["run"].to_list()
        other_max = np.max([at[k] for k in fam_runs], axis=0)
        verdicts[arch, fam] = {"from": ahead_from(kept_min, other_max, grid), "n_other": len(fam_runs),
                               "gap_start": float(kept_min[0] - other_max[0]), "gap_end": float(kept_min[-1] - other_max[-1])}

# ---------------------------------------------------------------- printed record
for arch, p in prefix.items():
    ri = ", ".join(f"{v:.4f}" for v in p["random_init"]) or "none logged"
    other = "".join(f"; {run} step 0 {v:.4f}" for run, v in p["random_init_other"].items())
    print(f"{arch}: {p['n_runs']} runs; shared prefix {p['step_lo']:,}..{p['step_hi']:,} steps, "
          f"{p['pos_lo']:.3g}..{p['pos_hi']:.3g} positions; random-init probe (ssl_58 step 0) {ri}{other}")
    for (a, fam), v in verdicts.items():
        if a != arch:
            continue
        name = "every other run" if fam == "all" else labels[fam]
        where = f"ahead for good from step {v['from']:,}" if v["from"] is not None else "NOT ahead at the end of the prefix"
        print(f"  lowest kept ladder vs the highest of {name} ({v['n_other']} runs): {where}; "
              f"gap at {p['step_lo']:,} {v['gap_start']:+.4f}, at {p['step_hi']:,} {v['gap_end']:+.4f}")
for row in runs.iter_rows(named=True):
    print(f"{row['family']} {row['arch']} {row['run']}: {row['n']} evaluations to {row['last_step']:,}; top-1 first {row['first_top1']:.4f}, "
          f"best {row['best_top1']:.4f} at {row['best_step']:,}, last {row['last_top1']:.4f}; Spearman r {row['rho']:+.3f}")
for fam in OBJECTIVES:
    r = runs.filter(pl.col("family") == fam)
    if r.height:
        print(f"{labels[fam]}: {r.height} runs; r > 0 in {int((r['rho'] > 0).sum())}, r < 0 in {int((r['rho'] < 0).sum())}; "
              f"best evaluation was the first in {int((r['best_step'] == r['first_step']).sum())}; "
              f"mean best top-1 {r['best_top1'].mean():.4f}")

# ---------------------------------------------------------------- panels
letter = lambda s, sub: alt.TitleParams(s, subtitle=sub, anchor="start", fontWeight="bold", fontSize=13,
                                        subtitleFontSize=10, subtitleColor=INK)
title = lambda text, sub: alt.TitleParams(text, subtitle=sub, fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
color_scale = alt.Scale(domain=list(labels.values()), range=[v[2] for v in OBJECTIVES.values()])
y_dom = [float(min(evals["best_top1"].min(), random_init["probe_top1"].min())) - 0.01, float(evals["best_top1"].max()) + 0.01]


def ladder(arch, x, x_title, band, legend, y_title, x_format=None):
    """Running-maximum probe of every run of a width against the budget (log x), the shared prefix shaded,
    the random-init probe dashed."""
    g = evals.filter(pl.col("arch") == arch)
    color = alt.Color("objective:N").scale(color_scale).title(None).legend(orient="bottom", columns=3)
    x_enc = alt.X(f"{x}:Q").scale(type="log").title(x_title)
    if x_format:
        x_enc = x_enc.axis(format=x_format)
    layers = [
        alt.Chart(pl.DataFrame({"lo": [band[0]], "hi": [band[1]]})).mark_rect(opacity=0.09, color=INK).encode(alt.X("lo:Q"), alt.X2("hi:Q")),
        alt.Chart(g).mark_line(strokeWidth=1.3, opacity=0.85, interpolate="step-after").encode(
            x_enc, alt.Y("best_top1:Q").scale(domain=y_dom).title(y_title), color if legend else color.legend(None), alt.Detail("run:N")),
    ]
    if prefix[arch]["random_init"]:
        layers.insert(1, alt.Chart(pl.DataFrame({"y": [np.mean(prefix[arch]["random_init"])]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(alt.Y("y:Q").scale(domain=y_dom)))
    return alt.layer(*layers).properties(width=W, height=H)


budget = lambda s: f"{s / 1e6:.2f}M" if s >= 1e6 else f"{s / 1e3:.0f}k"
row_a, row_b = [], []
for i, (arch, p) in enumerate(prefix.items()):
    sub = f"{p['n_runs']} run{'s' if p['n_runs'] > 1 else ''}; shared prefix to {budget(p['step_hi'])} steps"
    y_title = "best probe top-1 within the budget" if i == 0 else None
    row_a.append(ladder(arch, "step", "step budget", (p["step_lo"], p["step_hi"]), True, y_title).properties(title=title(arch, sub)))
    row_b.append(ladder(arch, "positions", "input positions processed", (p["pos_lo"], p["pos_hi"]), False, y_title, "~s").properties(title=title(arch, sub)))

short = {v[0]: v[1] for v in OBJECTIVES.values()}
rho_pts = runs.with_columns(pl.col("objective").replace_strict(short).alias("short"))
panel_c = alt.layer(
    alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color=GREY).encode(alt.Y("y:Q").scale(domain=[-1, 1])),
    alt.Chart(rho_pts).mark_point(filled=True, size=80, opacity=0.9, stroke=INK, strokeWidth=0.4).encode(
        alt.X("short:N").sort(list(short.values())).title(None).axis(labelAngle=0),
        alt.Y("rho:Q").scale(domain=[-1, 1]).title("Spearman r, probe top-1 against step"),
        alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("width").legend(orient="right"),
        alt.XOffset("arch:N").sort(list(ARCHS))),
).properties(width=4 * W + 3 * 18, height=H)

chart = (
    alt.vconcat(
        alt.hconcat(*row_a, spacing=18).resolve_scale(color="shared").properties(title=letter(
            "a", "best probe within a step budget, one line per run; band = the prefix every run of the panel completed; dashed = untrained encoder")),
        alt.hconcat(*row_b, spacing=18).resolve_scale(color="shared").properties(title=letter(
            "b", "the same against input positions processed (steps x batch x ranks x crop x views); band = the range every run covers")),
        panel_c.properties(title=letter("c", "Spearman correlation of the probe with the step, one point per run: does training on the objective help the transfer probe?")),
        spacing=26)
    .resolve_scale(color="independent")  # a vconcat shares colour scales by default, which would merge the family and width palettes and drop the legends
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelLimit=420, labelFontSize=10, titleFontSize=10)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s12_ssl_families.svg"))
chart.save(str(OUT / "s12_ssl_families.png"), ppi=300)
print(f"wrote {OUT}/s12_ssl_families.svg/.png")
