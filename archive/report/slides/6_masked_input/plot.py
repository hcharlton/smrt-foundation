"""Slide 6: what the autoencoder sees in pretraining: most kinetics hidden, the sequence always visible.

The stretch of 4_3_model_input after the model's own input mask (p 0.15 per position, spans of 10).
Shaded = masked: the kinetics are set to 0 there (black line) and the task is to reconstruct the
hidden values (grey line) from the sequence and the few visible kinetics. The title carries the masked
share measured over 2,048 crops in analysis/ssl_input_view and the share in this stretch.
Source: analysis/ssl_input_example/stats.json, analysis/ssl_input_view/stats.json.

  python report/slides/6_masked_input/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXAMPLE = json.loads((ROOT / "analysis/ssl_input_example/stats.json").read_text())
MASKED = json.loads((ROOT / "analysis/ssl_input_view/stats.json").read_text())["quantiles"]["masked_fraction"]["mean"]
d = pl.DataFrame(EXAMPLE["columns"])
N = d.height
WIDTH, Y_DOM = 11 * N, [-3, 4]  # 11 px per letter; Y_DOM shared with 4_3_model_input
KINDS = {"as seen by the encoder": "#1f1f1f", "hidden value to reconstruct": "#9c9c9c"}
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

runs = (d.with_columns(pl.col("masked").rle_id().alias("run")).filter(pl.col("masked"))
        .group_by("run").agg((pl.col("position").min() - 0.5).alias("x0"), (pl.col("position").max() + 0.5).alias("x1")))

# the three panels share x by construction: same width, same fixed domain
X_SCALE = alt.Scale(domain=[-0.5, N - 0.5], nice=False)
color = alt.Color("kind:N").scale(domain=list(KINDS), range=list(KINDS.values())).title(None).legend(orient="top", labelLimit=400)
letters = alt.Chart(d).mark_text(fontSize=13, fontWeight="bold", color="#1f1f1f").encode(alt.X("position:Q", scale=X_SCALE, axis=None), text="base:N").properties(width=WIDTH, height=18)


def trace(true, seen, title, axis):
    """axis = None (upper panel) or the bottom axis; both layers get the same one, or the layered axis is dropped."""
    long = pl.concat([d.select("position", pl.col(true).alias("value"), pl.lit("hidden value to reconstruct").alias("kind")),
                      d.select("position", pl.col(seen).alias("value"), pl.lit("as seen by the encoder").alias("kind"))])
    shade = alt.Chart(runs).mark_rect(color="#e6e6e6").encode(alt.X("x0:Q", scale=X_SCALE, axis=axis), alt.X2("x1:Q"))
    lines = alt.Chart(long).mark_line(strokeWidth=2.5, strokeJoin="round").encode(
        alt.X("position:Q", scale=X_SCALE, axis=axis), alt.Y("value:Q").scale(domain=Y_DOM).title(title), color)
    return alt.layer(shade, lines).properties(width=WIDTH, height=130)


ipd = trace("ipd", "ipd_seen", "inter-pulse duration", None)
pw = trace("pw", "pw_seen", "pulse width", alt.Axis(values=list(range(0, N, 8)), grid=False, title="position in the read (bases)"))

title = f"kinetics masked at {MASKED:.0%} of positions in pretraining ({EXAMPLE['masked_share_window']:.0%} in this stretch); the sequence is never masked"
chart = (alt.vconcat(letters, ipd, pw, spacing=6)
         .properties(title=alt.TitleParams(title, fontSize=16, fontWeight="normal", anchor="start"))
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "masked_input.svg"))
chart.save(str(OUT / "masked_input.png"), ppi=300)
print(f"wrote {OUT}/masked_input.svg/.png")
