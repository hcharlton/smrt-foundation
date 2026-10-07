"""Supplement Fig S11: the pretraining checkpoint by a label-free rule against the probe's choice.

Every downstream run uses the pretraining checkpoint that a linear probe selected: trained on 250k
labelled CpG windows per class, scored at every 10,000-step milestone, first argmax of probe top-1
(the auto_best rule). This figure asks what a rule without labels would have cost. One panel per width
of the ssl_58 grid, two by two: the val1 probe AUROC at every milestone (colour, left axis; the curve of Fig S4a)
and the training loss at the milestone (grey, right axis; the mean of the per-step masked
reconstruction loss over the 10,000 steps ending there), both against the pretraining step on a log
axis; the legend names the encoders and the loss line. Three open marks on the probe curve, named in
the shape legend: diamond, the selected checkpoint; circle, the last milestone, the "train to the end"
rule; triangle, the milestone with the lowest training loss, the "select by loss" rule. The panel
subtitle gives each rule's probe AUROC minus the selected checkpoint's.

What to read off: the loss completes its descent early in the budget and is flat afterwards while the
probe keeps moving, so the lowest-loss milestone is a late draw that carries no information about the
probe, and the last milestone is the better label-free rule. Where the probe rises to the end of the
budget the last milestone is close to the selection; where it peaks early and declines (d256) the last
milestone is well below it, and no statistic of the training loss sees the decline.

The training loss is measured on random crops of the pretraining corpus; there is no held-out
pretraining split. The probe is the val1 reprobe of the ssl_58 checkpoints on the earlier build of the
CpG windows (Fig S4); the diamond marks the top-1 argmax, which need not be the AUROC maximum. d1024 is
excluded as in Fig S4.

Printed per width, what the log row quotes: the step and probe (AUROC, top-1) of the selected
checkpoint, of the last milestone and of the lowest-loss milestone; the two rules' AUROC and top-1
minus the selection's; the loss at the first milestone and at its floor, the milestones by which 95
and 99 percent of that descent are done, and the loss range over the last tenth of the milestones (the
noise of a milestone's 10,000-step mean, against which the late descent is to be read).

Sources: data/02_analysis/ssl_loss_milestones.parquet (scripts/ssl_curves_collect.py),
ssl_probe_curves.parquet and ssl_runs.parquet (scripts/ssl_collect.py; the argmax is asserted equal to
the recorded auto_best_step). Outputs land beside this script.

  python report/supplement/checkpoint_rule/plot.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LOSS = ROOT / "data/02_analysis/ssl_loss_milestones.parquet"
PROBE = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}  # d1024 excluded
LOSS_COLOR, INK = "#8a8984", "#33302e"
PROBE_DOMAIN, LOSS_DOMAIN, STEP_DOMAIN = [0.64, 0.80], [0.70, 0.81], [1e4, 6e6]
W, H = 230, 190

# ---------------------------------------------------------------- data
loss = (pl.read_parquet(LOSS).filter((pl.col("family") == "ssl_58") & pl.col("arch").is_in(list(ARCHS)))
        .select("arch", "step", "loss_mean"))
probe = pl.read_parquet(PROBE).filter(pl.col("arch").is_in(list(ARCHS))).select("arch", "step", "probe_top1", "probe_auroc")
runs = pl.read_parquet(RUNS).filter(pl.col("selected") & pl.col("arch").is_in(list(ARCHS)))
auto_best = dict(zip(runs["arch"].to_list(), runs["auto_best_step"].to_list()))
joined = loss.join(probe, on=["arch", "step"], how="inner").sort("arch", "step")  # step 0 has no loss
assert joined.height == loss.height == probe.filter(pl.col("step") > 0).height, "a milestone without its probe row, or the reverse"

frames, stats = {}, {}
for arch in ARCHS:
    g = joined.filter(pl.col("arch") == arch)
    lo, au, t1, steps = (g[c].to_numpy() for c in ("loss_mean", "probe_auroc", "probe_top1", "step"))
    i_sel, i_low, i_last = int(np.argmax(t1)), int(np.argmin(lo)), len(g) - 1  # first argmax = the auto_best rule
    assert steps[i_sel] == auto_best[arch], f"{arch}: argmax {steps[i_sel]} is not the recorded auto_best_step {auto_best[arch]}"
    idx = np.arange(len(g))
    frames[arch] = g.with_columns(pl.Series("is_selected", idx == i_sel), pl.Series("is_last", idx == i_last),
                                  pl.Series("is_lowest_loss", idx == i_low), pl.lit(arch).alias("series"))
    descent = (lo[0] - lo) / (lo[0] - lo[i_low])  # share of the loss descent from the first milestone to the floor
    stats[arch] = {"n": len(g), "selected_step": int(steps[i_sel]), "selected_auroc": float(au[i_sel]), "selected_top1": float(t1[i_sel]),
                   "last_step": int(steps[i_last]), "last_auroc": float(au[i_last]), "last_top1": float(t1[i_last]),
                   "low_step": int(steps[i_low]), "low_auroc": float(au[i_low]), "low_top1": float(t1[i_low]),
                   "loss_first": float(lo[0]), "loss_floor": float(lo[i_low]),
                   "step_95": int(steps[np.argmax(descent >= 0.95)]), "step_99": int(steps[np.argmax(descent >= 0.99)]),
                   "late_range": float(np.ptp(lo[-max(1, len(lo) // 10):]))}  # loss spread over the last tenth of the milestones

for arch, s in stats.items():
    print(f"{arch}: {s['n']} milestones; selected step {s['selected_step']:,} AUROC {s['selected_auroc']:.4f} top-1 {s['selected_top1']:.4f}; "
          f"last step {s['last_step']:,} AUROC {s['last_auroc']:.4f} ({s['last_auroc'] - s['selected_auroc']:+.4f} vs selected; "
          f"top-1 {s['last_top1'] - s['selected_top1']:+.4f}); lowest loss step {s['low_step']:,} AUROC {s['low_auroc']:.4f} "
          f"({s['low_auroc'] - s['selected_auroc']:+.4f}; top-1 {s['low_top1'] - s['selected_top1']:+.4f}); "
          f"loss {s['loss_first']:.4f} at the first milestone -> floor {s['loss_floor']:.4f}, "
          f"95 percent of the descent by step {s['step_95']:,}, 99 percent by {s['step_99']:,}; "
          f"loss range over the last tenth of the milestones {s['late_range']:.4f}")

# ---------------------------------------------------------------- panels
MARKS = {"selected checkpoint": "diamond", "last milestone": "circle", "lowest loss": "triangle-up"}
series = alt.Scale(domain=[*ARCHS, "training loss"], range=[*ARCHS.values(), LOSS_COLOR])  # one legend: the probe per encoder, the loss
title = lambda text, sub: alt.TitleParams(text, subtitle=sub, fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
panels = []
for i, arch in enumerate(ARCHS):  # a 2 x 2 grid: d128, d256 / d512, d768
    g, s = frames[arch], stats[arch]
    col, row = i % 2, i // 2
    x = alt.X("step:Q").scale(type="log", domain=STEP_DOMAIN).axis(values=[1e4, 1e5, 1e6], format="~s").title("pretraining step" if row == 1 else None)
    y_probe = alt.Y("probe_auroc:Q", axis=alt.Axis(labels=col == 0, ticks=col == 0)).scale(domain=PROBE_DOMAIN).title("val1 probe AUROC" if col == 0 else None)
    y_loss = alt.Y("loss_mean:Q", axis=alt.Axis(orient="right", grid=False) if col == 1 else None).scale(domain=LOSS_DOMAIN).title("training loss at the milestone" if col == 1 else None)
    marked = pl.concat([g.filter(pl.col(flag)).with_columns(pl.lit(name).alias("mark"))
                        for flag, name in (("is_selected", "selected checkpoint"), ("is_last", "last milestone"), ("is_lowest_loss", "lowest loss"))])
    probe_layer = alt.layer(  # one y scale for the probe line and the marks
        alt.Chart(g).mark_line(strokeWidth=1.6).encode(x, y_probe, alt.Color("series:N").scale(series).legend(title=None)),
        alt.Chart(marked).mark_point(filled=False, size=120, color=INK, strokeWidth=1.5).encode(
            x, y_probe, alt.Shape("mark:N").scale(domain=list(MARKS), range=list(MARKS.values())).legend(title=None)))
    loss_layer = alt.Chart(g.with_columns(pl.lit("training loss").alias("series"))).mark_line(strokeWidth=1.2).encode(
        x, y_loss, alt.Color("series:N").scale(series).legend(title=None))
    sub = f"vs selected: last {s['last_auroc'] - s['selected_auroc']:+.3f}, lowest loss {s['low_auroc'] - s['selected_auroc']:+.3f} AUROC"
    panels.append(alt.layer(loss_layer, probe_layer).resolve_scale(y="independent").properties(width=W, height=H, title=title(arch, sub)))

chart = (
    alt.vconcat(alt.hconcat(*panels[:2], spacing=14), alt.hconcat(*panels[2:], spacing=14), spacing=16)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, symbolStrokeWidth=1.5, symbolSize=90)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s11_checkpoint_rule.svg"))
chart.save(str(OUT / "s11_checkpoint_rule.png"), ppi=300)
print(f"wrote {OUT}/s11_checkpoint_rule.svg/.png")
