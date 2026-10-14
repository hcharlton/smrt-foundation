"""Supplement Fig S12b: did training on the pretext objective help or hurt the transfer probe? One point per run.

The S12 panels are budget-matched ladders; this is the one-panel version for a slide. For each of the 45 archived
pretraining runs behind the SSL family comparison (the runs of S12; tracking/ssl_lineage.md), the in-training linear
probe at the run's last evaluation minus at its first (10,000 steps), in AUROC. Positive: training on the objective
added linearly readable 5mC information to the encoder's latent; negative: it removed some. A hollow point ended at
chance (last AUROC below CHANCE), the collapse of the representation. The x position is the objective family, the
kept one first and shaded; points are offset and coloured by width. The title carries the sign counts.

Why AUROC and not the top-1 that S12 draws: the probe's top-1 is taken at a 0.5 threshold, so it moves with the
calibration of the probe head. The runs that logged the untrained encoder (step 0) show it, printed below: at one
width two untrained encoders of the same stem differ by several points of top-1 and by a few thousandths of AUROC.
AUROC is the rank statistic of the same probe.

Why a difference and not a level: the budgets differ thirty-fold between families (120,000 to 5.7M steps), so no
endpoint level is comparable. The sign of the change is what the figure claims. Its size is not: a negative change
grows with how long a run was left to decay, a positive one with how long it was trained.

Printed, what the log row quotes: per run the first, best and last AUROC, the change and whether it ended at chance;
per family the number of runs, how many rose, how many ended at chance, the median and range of the change; the same
over every run outside the kept family; and the step-0 top-1 and AUROC of every run that logged it, with the spread
per width.

Source: report/supplement/ssl_families/probe.parquet beside this script, written by collect.py in this folder from
the archived TensorBoard event files (one row per probe evaluation; the same probe in every run: 500,000 CpG windows
of the earlier window build, scored on its validation split). Caveats for the caption, as for S12: ssl_54 to ssl_57
trained under the scheduler bug (negative_results 2026-05-04), ssl_58 and ssl_59 did not; single runs, unseeded probe.

  python report/supplement/ssl_families/plot_direction.py
"""

from pathlib import Path

import altair as alt
import polars as pl

OUT = Path(__file__).resolve().parent
DATA = OUT / "probe.parquet"  # written by collect.py beside this script
KEPT = "autoencoder"
OBJECTIVES = {  # family key: axis label ("|" breaks the line); in axis order
    "autoencoder": "masked autoencoder|in-place (kept)",
    "mae": "masked autoencoder|sparse encoder",
    "inputmask": "contrastive|masked prediction",
    "simclr_augment": "SimCLR|augmentation",
    "simclr_neighbour": "SimCLR|neighbour",
}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}  # the report's width ramp
CADENCE = 10_000
CHANCE = 0.55  # a run whose last probe AUROC is below this ended at chance
GREY, INK = "#9c9c9c", "#33302e"
W, H = 640, 320

# ---------------------------------------------------------------- data
df = pl.read_parquet(DATA)
by_step = pl.col("probe_auroc").sort_by("step")
runs = (df.filter(pl.col("step") > 0).group_by("family", "arch", "run")
        .agg(first_step=pl.col("step").min(), last_step=pl.col("step").max(), n=pl.len(),
             first=by_step.first(), last=by_step.last(), best=pl.col("probe_auroc").max())
        .with_columns((pl.col("last") - pl.col("first")).alias("change"), (pl.col("last") < CHANCE).alias("chance"))
        .sort("family", "arch", "run"))
assert set(runs["family"]) == set(OBJECTIVES) and set(runs["arch"]) <= set(ARCHS), "unknown family or width"
assert (runs["first_step"] == CADENCE).all(), "a run's first evaluation is not at the cadence"

families = (runs.group_by("family").agg(n=pl.len(), up=(pl.col("change") > 0).sum(), chance=pl.col("chance").sum(),
                                        med=pl.col("change").median(), lo=pl.col("change").min(), hi=pl.col("change").max()))
kept = families.filter(pl.col("family") == KEPT).row(0, named=True)
others = runs.filter(pl.col("family") != KEPT)
other_n, other_up, other_chance = others.height, int((others["change"] > 0).sum()), int(others["chance"].sum())

# ---------------------------------------------------------------- printed record
for r in runs.iter_rows(named=True):
    print(f"{r['family']} {r['arch']} {r['run']}: {r['n']} evaluations to {r['last_step']:,}; AUROC first {r['first']:.4f}, "
          f"best {r['best']:.4f}, last {r['last']:.4f}; change {r['change']:+.4f}{'; ended at chance' if r['chance'] else ''}")
for fam, label in OBJECTIVES.items():
    f = families.filter(pl.col("family") == fam).row(0, named=True)
    print(f"{label.replace('|', ', ')}: {f['n']} runs; probe rose in {f['up']}; ended at chance in {f['chance']}; "
          f"change median {f['med']:+.4f}, range {f['lo']:+.4f} to {f['hi']:+.4f}")
print(f"every run outside the kept family: {other_n} runs; probe rose in {other_up}; ended at chance in {other_chance}")
step0 = df.filter(pl.col("step") == 0).unique(["arch", "run"]).sort("arch", "run")
for r in step0.iter_rows(named=True):
    print(f"untrained encoder {r['arch']} {r['run']}: top-1 {r['probe_top1']:.4f}, AUROC {r['probe_auroc']:.4f}")
for (arch,), g in step0.group_by("arch", maintain_order=True):
    print(f"{arch}: {g.height} untrained encoders logged; top-1 spread {g['probe_top1'].max() - g['probe_top1'].min():.4f}, "
          f"AUROC spread {g['probe_auroc'].max() - g['probe_auroc'].min():.4f}")

# ---------------------------------------------------------------- figure
# Numeric x: the family's index plus a small offset per width (a nominal x with an xOffset channel shrinks a
# background rect to one offset slot). The axis labels come from the index through a Vega expression.
order = list(OBJECTIVES)
slot = {a: o for a, o in zip(ARCHS, (-0.3, -0.1, 0.1, 0.3))}
pts = runs.with_columns((pl.col("family").replace_strict({f: i for i, f in enumerate(order)}, return_dtype=pl.Float64)
                         + pl.col("arch").replace_strict(slot, return_dtype=pl.Float64)).alias("xpos"))
label_expr = "split([" + ", ".join(f"'{OBJECTIVES[f]}'" for f in order) + "][datum.value], '|')"
x = alt.X("xpos:Q").scale(domain=[-0.5, len(order) - 0.5]).title(None).axis(
    values=list(range(len(order))), labelExpr=label_expr, labelAngle=0, labelFontSize=12, grid=False, ticks=False)
y_dom = [float(runs["change"].min()) - 0.02, float(runs["change"].max()) + 0.02]
y = alt.Y("change:Q").scale(domain=y_dom).title("change in probe AUROC over pretraining")
color = alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("width").legend(orient="right")
chart = (
    alt.layer(
        alt.Chart(pl.DataFrame({"lo": [-0.5], "hi": [0.5]})).mark_rect(opacity=0.08, color=INK).encode(alt.X("lo:Q"), alt.X2("hi:Q")),  # the kept family's column
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color=GREY).encode(alt.Y("y:Q").scale(domain=y_dom)),
        alt.Chart(pts.filter(~pl.col("chance"))).mark_point(filled=True, size=90, opacity=0.9, stroke=INK, strokeWidth=0.4).encode(x, y, color),
        alt.Chart(pts.filter(pl.col("chance"))).mark_point(filled=False, size=90, strokeWidth=1.8).encode(x, y, color),  # stroke = the width colour
    )
    .properties(width=W, height=H, title=alt.TitleParams(
        f"the transfer probe rose over pretraining in {kept['up']} of {kept['n']} runs of the kept objective "
        f"and in {other_up} of {other_n} runs of the others",
        subtitle=f"probe AUROC at the last evaluation minus at the first ({CADENCE // 1000}k steps), one point per run; "
                 f"hollow = ended at chance (AUROC below {CHANCE})",
        anchor="start", fontSize=13, fontWeight="normal", subtitleFontSize=11, subtitleColor="#52514e"))
    .configure_axis(labelFontSize=12, titleFontSize=12, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=11, titleFontSize=11)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s12b_ssl_families_direction.svg"))
chart.save(str(OUT / "s12b_ssl_families_direction.png"), ppi=300)
print(f"wrote {OUT}/s12b_ssl_families_direction.svg/.png")
