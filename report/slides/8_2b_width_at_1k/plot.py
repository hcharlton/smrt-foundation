"""Slide 8.2b: with 1k labels a bigger model only helps if it was pretrained.

val3 AUROC vs model width at n = 1k for the three series. From scratch is flat in width, the
pretrained readouts rise with it. Mean over 5 replicates, whiskers = min-max, dashed rule =
best single IPD value. Fig 2d left panel (report/5mc_lift) on its own. d128 has 4 transformer
layers and the others 8, so width is a proxy for model size.
Source: data/02_analysis/ft_metrics.parquet, analysis/5mc_ipd_floor/stats.json.

  python report/slides/8_2b_width_at_1k/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
N = 1000
SERIES = {("finetune_frozen_full", "ssl_58_best"): "frozen SSL",
          ("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned",
          ("finetune_stable_joint", "random"): "from scratch"}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
WIDTHS = [128, 256, 512, 768]
X_DOM, Y_DOM = [110, 900], [0.55, 0.75]
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
level = (pl.read_parquet(METRICS).filter(pl.col("size") == N).join(series, on=["experiment", "init_name"])
         .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
         .group_by("series", "d_model")
         .agg(pl.col("test_auroc").mean().alias("mean"), pl.col("test_auroc").min().alias("lo"),
              pl.col("test_auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "d_model"))
print(level.pivot(on="series", index="d_model", values="mean"))

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("d_model:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=WIDTHS, format="d", labelAngle=0).title("model width (d_model)")
color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
floor = pl.DataFrame({"d_model": [WIDTHS[-1]], "y": [FLOOR], "label": [f"best single IPD {FLOOR:.3f}"]})
floor_rule = alt.Chart(floor).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
floor_text = alt.Chart(floor).mark_text(align="right", dy=-10, fontSize=14, color="#767676").encode(x, alt.Y("y:Q").scale(domain=Y_DOM), text="label:N")
whiskers = alt.Chart(level.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(level).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(
    x, alt.Y("mean:Q").scale(domain=Y_DOM).title(f"val3 AUROC at {N:,} labelled windows"), color)

chart = (alt.layer(floor_rule, floor_text, whiskers, lines).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "width_at_1k.svg"))
chart.save(str(OUT / "width_at_1k.png"), ppi=300)
print(f"wrote {OUT}/width_at_1k.svg/.png")
