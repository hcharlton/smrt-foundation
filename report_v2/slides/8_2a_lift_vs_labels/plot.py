"""Slide 8.2a: the pretraining lift is positive in nearly every paired replicate and fades as labels are added.

SSL fine-tuned minus from scratch (val3 AUROC) vs labelled windows, one line per model width.
Each difference is paired: both runs share the label chunk and the seed. Mean over replicates,
whiskers = min-max. Fig 2b (report/5mc_lift) on its own; the title is the computed sign count.
Source: data/02_analysis/ft_metrics.parquet.

  python report/slides/8_2a_lift_vs_labels/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
SERIES = {("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned", ("finetune_stable_joint", "random"): "from scratch"}
ARCHS = {"d128 (1.2M)": "#b7d3f6", "d256 (8.0M)": "#6da7ec", "d512 (32M)": "#2a78d6", "d768 (72M)": "#104281"}
ARCH_LABEL = dict(zip(["d128_L4", "d256_L8", "d512_L8", "d768_L8"], ARCHS))
LADDER = [1000, 5000, 10000, 100000, 8000000]
X_DOM, Y_DOM = [700, 12_000_000], [-0.04, 0.14]
FONT = "Helvetica, Arial, Liberation Sans, sans-serif"

series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
per_rep = (pl.read_parquet(METRICS).join(series, on=["experiment", "init_name"])
           .pivot(on="series", index=["arch", "size", "rep"], values="test_auroc")
           .drop_nulls()  # both runs present: same chunk and seed by construction
           .with_columns((pl.col("SSL fine-tuned") - pl.col("from scratch")).alias("lift"),
                         pl.col("arch").replace_strict(ARCH_LABEL).alias("model")))
lift = (per_rep.group_by("model", "size")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"),
             pl.col("lift").max().alias("hi"), pl.len().alias("n_reps"))
        .sort("model", "size"))
n_pos, n = int((per_rep["lift"] > 0).sum()), per_rep.height
print(lift.pivot(on="model", index="size", values="mean"))
print(f"{n_pos} of {n} paired replicates above zero")

# the y domain is repeated on every Y channel, or the layered axis snaps back to zero
x = alt.X("size:Q").scale(type="log", domain=X_DOM, nice=False).axis(values=LADDER, format="~s", labelAngle=0).title("labelled windows")
color = alt.Color("model:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("model width (parameters)").legend(orient="top-right")
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
whiskers = alt.Chart(lift.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.8).encode(x, alt.Y("lo:Q").scale(domain=Y_DOM), alt.Y2("hi:Q"), color)
lines = alt.Chart(lift).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70)).encode(
    x, alt.Y("mean:Q").scale(domain=Y_DOM).title("SSL fine-tuned minus from scratch (val3 AUROC)"), color)

chart = (alt.layer(zero, whiskers, lines)
         .properties(width=560, height=360, title=alt.TitleParams(f"{n_pos} of {n} paired replicates above zero", fontSize=16, fontWeight="normal", anchor="start"))
         .configure(font=FONT)
         .configure_axis(labelFontSize=15, titleFontSize=16, gridColor="#ececec", domainColor="#52514e")
         .configure_legend(labelFontSize=15, titleFontSize=15, titleLimit=300, symbolStrokeWidth=3, symbolSize=160)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "lift_vs_labels.svg"))
chart.save(str(OUT / "lift_vs_labels.png"), ppi=300)
print(f"wrote {OUT}/lift_vs_labels.svg/.png")
