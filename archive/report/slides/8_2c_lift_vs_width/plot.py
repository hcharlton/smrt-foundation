"""Slide 8.2c: the fewer the labels, the more model width helps.

SSL fine-tuned minus from scratch (val3 AUROC, paired on label chunk and seed) vs model width,
one line per label budget 1k / 5k / 10k. The rise from d128 to d768 is steepest at 1k and
flattens as labels are added. Mean over replicates, whiskers = min-max. Fig 2c right panel
(report/5mc_lift) on its own. d128 has 4 transformer layers and the others 8.
Source: data/02_analysis/ft_metrics.parquet.

  python report/slides/8_2c_lift_vs_width/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
SERIES = {("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned", ("finetune_stable_joint", "random"): "from scratch"}
SIZES = {1000: "1k", 5000: "5k", 10000: "10k"}
N_COLORS = {"1k": "#1f1f1f", "5k": "#767676", "10k": "#b8b8b8"}  # grey ramp = label budget; the blue ramp means width elsewhere
WIDTHS = [128, 256, 512, 768]
X_DOM, Y_DOM = [110, 900], [-0.04, 0.14]
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
lift = (pl.read_parquet(METRICS).filter(pl.col("size").is_in(list(SIZES))).join(series, on=["experiment", "init_name"])
        .pivot(on="series", index=["arch", "size", "rep"], values="test_auroc")
        .drop_nulls()  # both runs present: same chunk and seed by construction
        .with_columns((pl.col("SSL fine-tuned") - pl.col("from scratch")).alias("lift"),
                      pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"),
                      pl.col("size").replace_strict(SIZES, return_dtype=pl.Utf8).alias("n"))
        .group_by("n", "d_model")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"),
             pl.col("lift").max().alias("hi"), pl.len().alias("n_reps"))
        .sort("n", "d_model"))
print(lift.pivot(on="n", index="d_model", values="mean"))

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("d_model:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=WIDTHS, format="d", labelAngle=0).title("model width (d_model)")
color = alt.Color("n:N").scale(domain=list(N_COLORS), range=list(N_COLORS.values())).title("labelled windows").legend(orient="top-left")
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
whiskers = alt.Chart(lift.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(lift).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(
    x, alt.Y("mean:Q").scale(domain=Y_DOM).title("SSL fine-tuned minus from scratch (val3 AUROC)"), color)

chart = (alt.layer(zero, whiskers, lines).properties(width=560, height=360)
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, titleFontSize=15, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "lift_vs_width.svg"))
chart.save(str(OUT / "lift_vs_width.png"), ppi=300)
print(f"wrote {OUT}/lift_vs_width.svg/.png")
