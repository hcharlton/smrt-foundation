"""Slide 5.1: no single IPD value separates methylated from unmethylated CpGs.

AUROC of ranking held-out val3 windows by one raw IPD value, for each of the 32 window
positions, drawn as the height above chance. The best position (3 bases after the C) reaches
0.571: this is the dashed floor on the results slides. The scan of analysis/5mc_ipd_floor,
redrawn from its persisted values.
Source: analysis/5mc_ipd_floor/stats.json.

  python report/slides/5_1_ipd_floor/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
STATS = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())
CENTER, BEST = STATS["center_index"], STATS["floor"]["position"]  # the CpG C sits at index 15, the G at 16
CHANCE, Y_DOM = 0.5, [0.5, 0.58]
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

scan = (pl.DataFrame({"auroc": STATS["per_position_ipd_auroc"]}).with_row_index("position")
        .with_columns((pl.col("position").cast(pl.Int64) - CENTER).alias("offset"))
        .with_columns(pl.when(pl.col("position") == BEST).then(pl.lit("best")).otherwise(pl.lit("other")).alias("kind"),
                      pl.when(pl.col("position") == BEST).then(pl.col("auroc").round(3).cast(pl.Utf8))
                      .when(pl.col("offset") == 0).then(pl.lit("C")).when(pl.col("offset") == 1).then(pl.lit("G")).alias("label")))
print(scan.filter(pl.col("label").is_not_null()))

x = alt.X("offset:Q").scale(domain=[-16, 17], nice=False).axis(values=list(range(-15, 16, 5)), grid=False).title("position relative to the CpG cytosine")
y = alt.Y("auroc:Q").scale(domain=Y_DOM).title("AUROC of one raw IPD value (0.5 = chance)")
bars = alt.Chart(scan).mark_bar(width=12).encode(x, y, alt.Y2(datum=CHANCE),  # bars rise from chance, not from zero
    alt.Color("kind:N").scale(domain=["best", "other"], range=["#1f1f1f", "#9c9c9c"]).legend(None))
labels = alt.Chart(scan.drop_nulls("label")).mark_text(dy=-10, fontSize=15, fontWeight="bold", color="#1f1f1f").encode(x, y, text="label:N")

chart = (alt.layer(bars, labels).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "ipd_floor.svg"))
chart.save(str(OUT / "ipd_floor.png"), ppi=300)
print(f"wrote {OUT}/ipd_floor.svg/.png")
