"""Slide 5.2: a linear model on the raw window reaches 0.609 at 1k labels, 0.674 at 10k, and saturates at 0.707.

Logistic regression on the whole normalised 32-base window (kinetics + one-hot sequence, 192
features: the networks' input), trained on the same label chunks and scored on the same val3
rows as the fine-tune arms, L2 strength selected on val2. The SSL fine-tuned d768 series is drawn
beside it as the reference: with 1k labels it is already above what the linear model reaches with
8M. Mean over replicate chunks, whiskers = min-max, dashed rule = best single IPD value. Same axes
as the 8_1 ladders. Fits in analysis/5mc_raw_logistic (collect.py).
Source: analysis/5mc_raw_logistic/stats.json, data/02_analysis/ft_metrics.parquet,
analysis/5mc_ipd_floor/stats.json.

  python report/slides/5_2_logistic/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LOGISTIC = json.loads((ROOT / "analysis/5mc_raw_logistic/stats.json").read_text())["rows"]
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
FEATURES = "kinetics + sequence"
ARCH, EXPERIMENT, INIT = "d768_L8", "finetune_stable_joint", "ssl_58_best"  # the SSL fine-tuned series of the 8_1 ladders
COLORS = {"SSL fine-tuned (d768)": "#2a78d6", "logistic regression": "#52514e"}
CALLOUTS = [1000, 10000]
LADDER = [1000, 5000, 10000, 100000, 8000000]
X_DOM, Y_DOM = [700, 12_000_000], [0.5, 0.9]  # Y_DOM shared by 5_2 and 8_1a/b/c so the slides read as one build
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

linear = (pl.DataFrame(LOGISTIC).filter(pl.col("selected") & (pl.col("features") == FEATURES))
          .select(pl.lit("logistic regression").alias("series"), "size", pl.col("val3_auroc").alias("auroc")))
ssl = (pl.read_parquet(METRICS).filter((pl.col("arch") == ARCH) & (pl.col("experiment") == EXPERIMENT) & (pl.col("init_name") == INIT))
       .select(pl.lit("SSL fine-tuned (d768)").alias("series"), "size", pl.col("test_auroc").alias("auroc")))
level = (pl.concat([linear, ssl]).group_by("series", "size")
         .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").min().alias("lo"),
              pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "size")
         .with_columns(pl.col("mean").round(3).cast(pl.Utf8).alias("label")))
print(level.pivot(on="series", index="size", values="mean"))

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("size:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=LADDER, format="~s", labelAngle=0).title("labelled windows")
color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
floor = pl.DataFrame({"size": [LADDER[-1]], "y": [FLOOR], "label": [f"best single IPD {FLOOR:.3f}"]})
floor_rule = alt.Chart(floor).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
floor_text = alt.Chart(floor).mark_text(align="right", dy=-10, fontSize=14, color="#767676").encode(x, alt.Y("y:Q").scale(domain=Y_DOM), text="label:N")
whiskers = alt.Chart(level.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(level).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(x, alt.Y("mean:Q").scale(domain=Y_DOM).title("val3 AUROC"), color)
callouts = alt.Chart(level.filter(pl.col("size").is_in(CALLOUTS))).mark_text(align="left", dx=10, dy=16, fontSize=15, fontWeight="bold").encode(
    x, alt.Y("mean:Q").scale(domain=Y_DOM), color, text="label:N")

chart = (alt.layer(floor_rule, floor_text, whiskers, lines, callouts).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "logistic.svg"))
chart.save(str(OUT / "logistic.png"), ppi=300)
print(f"wrote {OUT}/logistic.svg/.png")
