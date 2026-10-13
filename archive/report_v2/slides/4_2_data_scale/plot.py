"""Slide 4.2: unlabelled data is abundant, labels are what is rationed.

Bases of input on a log axis: the unlabelled pretraining corpus (4096-base segments as logged
at pretraining, minus the padded share measured in analysis/ssl_input_view) against the five
labelled training budgets of the 5mC ladder (32-base windows). The approximate number of
molecules behind each budget is printed for the speaker notes, not drawn.
Source: data/02_analysis/ssl_runs.parquet, data/02_analysis/datasets.parquet,
analysis/ssl_input_view/stats.json.

  python report/slides/4_2_data_scale/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
DATASETS = ROOT / "data/02_analysis/datasets.parquet"
PAD = json.loads((ROOT / "analysis/ssl_input_view/stats.json").read_text())["quantiles"]["pad_fraction"]["mean"]
SEGMENT, WINDOW = 4096, 32
BUDGETS = {8000000: "8M", 100000: "100k", 10000: "10k", 5000: "5k", 1000: "1k"}
X_DOM = [1e4, 1e12]
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"


def si(bases):
    unit, scale = next((u, s) for u, s in (("Gb", 1e9), ("Mb", 1e6), ("kb", 1e3)) if bases >= s)
    return f"{bases / scale:.3g} {unit}"


segments = pl.read_parquet(RUNS).filter(pl.col("arch") == "d768_L8")["rows_logged"][0]
corpus = segments * SEGMENT * (1 - PAD)
rows = [{"what": "unlabelled pretraining corpus", "kind": "unlabelled", "bases": corpus}]
rows += [{"what": f"{label} labelled windows", "kind": "labelled", "bases": float(n * WINDOW)} for n, label in BUDGETS.items()]
bars = pl.DataFrame(rows).with_columns(pl.lit(X_DOM[0]).alias("x0"), pl.col("bases").map_elements(si, return_dtype=pl.Utf8).alias("label"))
print(bars.select("what", "bases", "label"))
print(f"{segments:,} segments x {SEGMENT} bases, padded share {PAD:.3f}; corpus / 1k budget = {corpus / (1000 * WINDOW):.2e}")

# speaker notes: molecules per class behind each budget = (n / 2) / (windows per read of that class)
inv = pl.read_parquet(DATASETS).filter(pl.col("dataset") == "5mC")
count = lambda pattern: inv.filter(pl.col("item").str.contains(pattern))["value"].cast(pl.Int64).sum()
for cls in ("pos", "neg"):
    per_read = count(rf"^rows\.{cls}\.") / count(rf"^zarr\.{cls}\.reads$")
    print(f"{cls}: {per_read:.0f} windows per read; molecules per class:", {label: round(n / 2 / per_read) for n, label in BUDGETS.items()})

# a bar on a log axis needs an explicit positive start (x0), it cannot start at zero
x = alt.X("x0:Q").scale(type="log", domain=X_DOM, nice=False).axis(format="~s", tickCount=8).title("bases of input (log scale)")
y = alt.Y("what:N", sort=None).axis(labelLimit=300).title(None)
color = alt.Color("kind:N").scale(domain=["unlabelled", "labelled"], range=["#52514e", "#b8b8b8"]).legend(None)
bar = alt.Chart(bars).mark_bar(height=30).encode(x, alt.X2("bases:Q"), y, color)
text = alt.Chart(bars).mark_text(align="left", dx=8, fontSize=15, fontWeight="bold", color="#1f1f1f").encode(
    alt.X("bases:Q").scale(type="log", domain=X_DOM, nice=False), y, text="label:N")

chart = (alt.layer(bar, text).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "data_scale.svg"))
chart.save(str(OUT / "data_scale.png"), ppi=300)
print(f"wrote {OUT}/data_scale.svg/.png")
