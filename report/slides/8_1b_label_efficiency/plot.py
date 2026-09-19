"""Slide 8.1b: the pretrained d768 at 1k labels matches from scratch at about 20k labels.

The 8.1a ladder plus one guide: the SSL fine-tuned level at 1k is carried across to the n at
which the from-scratch mean curve reaches it (log-linear between the bracketing rungs 10k and
100k, the rule of report/5mc_ladder stats.json).
Source: data/02_analysis/ft_metrics.parquet, analysis/5mc_ipd_floor/stats.json.

  python report/slides/8_1b_label_efficiency/plot.py
"""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
ARCH = "d768_L8"
SERIES = {("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned", ("finetune_stable_joint", "random"): "from scratch"}
COLORS = {"SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
REFERENCE_N = 1000
X_DOM, Y_DOM = [700, 12_000_000], [0.5, 0.9]  # Y_DOM shared by 5_2 and 8_1a/b/c so the slides read as one build
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
level = (pl.read_parquet(METRICS).filter(pl.col("arch") == ARCH).join(series, on=["experiment", "init_name"])
         .group_by("series", "size")
         .agg(pl.col("test_auroc").mean().alias("mean"), pl.col("test_auroc").min().alias("lo"),
              pl.col("test_auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "size"))

# labels at which the from-scratch mean curve reaches the SSL level at 1k, log-linear between the two rungs around it
target = level.filter((pl.col("series") == "SSL fine-tuned") & (pl.col("size") == REFERENCE_N))["mean"][0]
curve = level.filter(pl.col("series") == "from scratch").select("size", "mean").rows()
(n0, m0), (n1, m1) = next(pair for pair in zip(curve, curve[1:]) if pair[1][1] >= target)
n_star = math.exp(math.log(n0) + (target - m0) / (m1 - m0) * (math.log(n1) - math.log(n0)))
print(f"SSL fine-tuned at {REFERENCE_N}: {target:.4f}; from scratch reaches it at {n_star:,.0f} labels "
      f"(between {n0:,} and {n1:,}) = {n_star / REFERENCE_N:.1f}x")
guide = pl.DataFrame({"x0": [REFERENCE_N], "x1": [n_star], "y": [target], "y0": [Y_DOM[0]], "y_text": [0.64],
                      "label": [f"{n_star / REFERENCE_N:.1f}x fewer labels\n(from scratch needs {n_star / 1000:.1f}k)"]})

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("size:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=LADDER, format="~s", labelAngle=0).title("labelled windows")
color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
floor = pl.DataFrame({"size": [LADDER[-1]], "y": [FLOOR], "label": [f"best single IPD {FLOOR:.3f}"]})
floor_rule = alt.Chart(floor).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
floor_text = alt.Chart(floor).mark_text(align="right", dy=-10, fontSize=14, color="#767676").encode(x, alt.Y("y:Q").scale(domain=Y_DOM), text="label:N")
whiskers = alt.Chart(level.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(level).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(x, alt.Y("mean:Q").scale(domain=Y_DOM).title("val3 AUROC"), color)
across = alt.Chart(guide).mark_rule(strokeDash=[6, 3], strokeWidth=1.8, color="#1f1f1f").encode(
    alt.X("x0:Q").scale(type="log", domain=X_DOM, nice=False), alt.X2("x1:Q"), alt.Y("y:Q").scale(domain=Y_DOM))
drop = alt.Chart(guide).mark_rule(strokeDash=[6, 3], strokeWidth=1.8, color="#1f1f1f").encode(
    alt.X("x1:Q").scale(type="log", domain=X_DOM, nice=False), alt.Y("y:Q").scale(domain=Y_DOM), alt.Y2("y0:Q"))
guide_text = alt.Chart(guide).mark_text(align="left", dx=10, fontSize=15, fontWeight="bold", lineBreak="\n", color="#1f1f1f").encode(
    alt.X("x1:Q").scale(type="log", domain=X_DOM, nice=False), alt.Y("y_text:Q").scale(domain=Y_DOM), text="label:N")

chart = (alt.layer(floor_rule, floor_text, whiskers, lines, across, drop, guide_text).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "label_efficiency.svg"))
chart.save(str(OUT / "label_efficiency.png"), ppi=300)
print(f"wrote {OUT}/label_efficiency.svg/.png")
