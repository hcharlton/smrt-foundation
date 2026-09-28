"""Slide 4.3: what the model is fed: one nucleotide and two kinetics values per base.

One real 64-base stretch of a pretraining read after the training input pipeline (log1p + z-score):
the sequence, the inter-pulse duration and the pulse width, sharing the position axis. The stretch
is chosen by rule in analysis/ssl_input_example (collect.py); 6_masked_input shows the same stretch
as the encoder sees it during pretraining.
Source: analysis/ssl_input_example/stats.json.

  python report/slides/4_3_model_input/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
d = pl.DataFrame(json.loads((ROOT / "analysis/ssl_input_example/stats.json").read_text())["columns"])
N = d.height
WIDTH, Y_DOM = 11 * N, [-3, 4]  # 11 px per letter; Y_DOM shared with 6_masked_input
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

# the three panels share x by construction: same width, same fixed domain
x = alt.X("position:Q").scale(domain=[-0.5, N - 0.5], nice=False)
letters = alt.Chart(d).mark_text(fontSize=13, fontWeight="bold", color="#1f1f1f").encode(x.axis(None), text="base:N").properties(width=WIDTH, height=18)


def trace(column, title, x_axis):
    return (alt.Chart(d).mark_line(strokeWidth=2.5, strokeJoin="round", color="#52514e", point=alt.OverlayMarkDef(size=35, color="#52514e"))
            .encode(x_axis, alt.Y(f"{column}:Q").scale(domain=Y_DOM).title(title)).properties(width=WIDTH, height=130))


ipd = trace("ipd", "inter-pulse duration", x.axis(None))
pw = trace("pw", "pulse width", x.axis(values=list(range(0, N, 8)), grid=False).title("position in the read (bases)"))

chart = (alt.vconcat(letters, ipd, pw, spacing=6)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "model_input.svg"))
chart.save(str(OUT / "model_input.png"), ppi=300)
print(f"wrote {OUT}/model_input.svg/.png")
