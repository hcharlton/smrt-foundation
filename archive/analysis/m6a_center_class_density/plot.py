"""P(m6A | center IPD, center PW) per codec cell: the density version of the
notebooks/6ma.ipynb class scatter. Revio rows are shuffled, so a prefix is a
random sample. One-shot plot; edit the constants to tune.

  python analysis/m6a_center_class_density/plot.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SRC = ROOT / "data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy"
ROWS, CENTER, MIN_CELL, PAD = 2_000_000, 7, 5, 8

kin = np.rint(np.asarray(
    np.load(SRC / "features.npy", mmap_mode="r")[:ROWS, 4:6, CENTER]) * 255)
labels = np.load(SRC / "labels.npy")[:ROWS]

cells = (
    pl.DataFrame({"ipd": kin[:, 0], "pw": kin[:, 1], "label": labels})
    .group_by("ipd", "pw")
    .agg(pl.len().alias("n"), pl.col("label").mean().alias("frac_m6a"))
    .filter(pl.col("n") >= MIN_CELL)
    .filter((pl.col("ipd") < 250) | (pl.col("pw") < 250))  # (255,255) saturation bucket
    .with_columns((pl.col("ipd") + 1).alias("ipd2"), (pl.col("pw") + 1).alias("pw2"))
)

chart = alt.Chart(cells).mark_rect().encode(
    alt.X("ipd:Q", title="center IPD (codec)",
          scale=alt.Scale(domain=[0, cells["ipd2"].max() + PAD])),
    alt.X2("ipd2"),
    alt.Y("pw:Q", title="center PW (codec)",
          scale=alt.Scale(domain=[0, cells["pw2"].max() + PAD])),
    alt.Y2("pw2"),
    alt.Color("frac_m6a:Q", title="fraction m6A",
              scale=alt.Scale(scheme="blues", domain=[0, 1]),
              legend=alt.Legend(format=".0%")),
).properties(
    title=alt.TitleParams("m6A center-index class density",
                          subtitle=f"cells with >= {MIN_CELL} windows; "
                                   f"{SRC.name}, {ROWS:,} rows"),
    width=640, height=440,
).configure_view(fill="#f5f5f5")  # sparse cells read as background, not as 0%

chart.save(str(OUT / "m6a_center_class_density.svg"))
chart.save(str(OUT / "m6a_center_class_density.png"), ppi=150)
print(f"{cells.height:,} cells; wrote {OUT}/m6a_center_class_density.svg/.png")
