"""Slide 8.1c: a frozen encoder with a small readout ties fine-tuning at 1k and beats from scratch up to 10k.

The 8.1a ladder with the frozen SSL series added (d768, same axes). Replicated rungs are 1k,
5k and 10k; the 100k and 8M cells are single runs, and the from-scratch recipe under-trains at
100k by about 0.02 (negative_results 2026-09-10), so the frozen lead at 100k is not a claim.
Source: data/02_analysis/ft_metrics.parquet, analysis/5mc_ipd_floor/stats.json.

  python report/slides/8_1c_ladder_frozen/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
ARCH = "d768_L8"
SERIES = {("finetune_frozen_full", "ssl_58_best"): "frozen SSL",
          ("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned",
          ("finetune_stable_joint", "random"): "from scratch"}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
X_DOM, Y_DOM = [700, 12_000_000], [0.5, 0.9]  # Y_DOM shared by 5_2 and 8_1a/b/c so the slides read as one build
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
level = (pl.read_parquet(METRICS).filter(pl.col("arch") == ARCH).join(series, on=["experiment", "init_name"])
         .group_by("series", "size")
         .agg(pl.col("test_auroc").mean().alias("mean"), pl.col("test_auroc").min().alias("lo"),
              pl.col("test_auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "size"))
print(level.pivot(on="series", index="size", values="mean"))

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("size:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=LADDER, format="~s", labelAngle=0).title("labelled windows")
color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
floor = pl.DataFrame({"size": [LADDER[-1]], "y": [FLOOR], "label": [f"best single IPD {FLOOR:.3f}"]})
floor_rule = alt.Chart(floor).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
floor_text = alt.Chart(floor).mark_text(align="right", dy=-10, fontSize=14, color="#767676").encode(x, alt.Y("y:Q").scale(domain=Y_DOM), text="label:N")
whiskers = alt.Chart(level.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(level).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(x, alt.Y("mean:Q").scale(domain=Y_DOM).title("val3 AUROC"), color)

chart = (alt.layer(floor_rule, floor_text, whiskers, lines).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "ladder_frozen.svg"))
chart.save(str(OUT / "ladder_frozen.png"), ppi=300)
print(f"wrote {OUT}/ladder_frozen.svg/.png")
