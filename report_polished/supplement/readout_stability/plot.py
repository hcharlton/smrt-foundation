"""Supplement Fig S3: readout stability under the frozen and the end-to-end (stable) recipe, 5mC on the corrected store. Reads
the two curves parquets (every val2 evaluation of every run) and ft_metrics (the val3 endpoint per run) and draws (a) the val2
AUROC during training at 1,000 labelled windows for d128 and d768, every replicate a thin line, solid = frozen encoder, dotted =
end-to-end, both inits; (b) the SD of the val3 endpoint over replicates for the SSL encoder under the two readouts, over widths."""

import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
CURVES = {"finetune_frozen_full_cpgv3": ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet",
          "finetune_stable_joint_cpgv3": ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet"}
SERIES = {  # (experiment, init_name) -> (series label, recipe), in drawing order
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): ("frozen SSL", "frozen"),
    ("finetune_frozen_full_cpgv3", "random"): ("frozen random", "frozen"),
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): ("SSL fine-tuned (stable)", "stable"),
    ("finetune_stable_joint_cpgv3", "random"): ("from scratch (stable)", "stable"),
}
SPREAD = {"finetune_frozen_full_cpgv3": "frozen SSL", "finetune_stable_joint_cpgv3": "SSL fine-tuned (stable)"}  # panel b: the SSL encoder under each readout
TRAJ_N, TRAJ_ARCHS = 1000, ["d128_L4", "d768_L8"]
SPREAD_SIZES = {1000: "1k", 5000: "5k", 10000: "10k"}

df_traj = (  # row a: every val2 evaluation of every replicate at 1k, d128 and d768, in series order
    pl.concat([pl.scan_parquet(path).select(pl.lit(experiment).alias("experiment"), "init_name", "arch", "size", "rep", "step", "val_auroc")
               for experiment, path in CURVES.items()])
    .filter((pl.col("size") == TRAJ_N) & pl.col("arch").is_in(TRAJ_ARCHS))
    .join(pl.LazyFrame([{"experiment": e, "init_name": i, "series": s, "recipe": r} for (e, i), (s, r) in SERIES.items()]).with_row_index("order"),
          on=["experiment", "init_name"])
    .sort("order", "arch", "rep", "step")
    .select("step", "val_auroc", "series", "recipe", "arch", "rep")
    .collect()
)
df_spread = (  # panel b: SD of the val3 endpoint over replicates per cell, then mean and range over the four widths
    pl.scan_parquet(METRICS)
    .filter((pl.col("init_name") == "ssl_58_best") & pl.col("size").is_in(list(SPREAD_SIZES)) & pl.col("experiment").is_in(list(SPREAD)))
    .with_columns(pl.col("experiment").replace_strict(SPREAD, return_dtype=pl.Utf8).alias("series"))
    .group_by("series", "arch", "size").agg(pl.col("test_auroc").std().alias("sd"))
    .group_by("series", "size").agg(pl.col("sd").mean().alias("mean"), pl.col("sd").min().alias("lo"), pl.col("sd").max().alias("hi"))
    .with_columns(pl.col("size").replace_strict(SPREAD_SIZES, return_dtype=pl.Utf8).alias("n"))
    .sort("series", "size")
    .collect()
)
traj_dom = [math.floor(df_traj["val_auroc"].min() * 20) / 20, math.ceil(df_traj["val_auroc"].max() * 20) / 20]  # one y range for row a, on the 0.05 grid

pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_width_chars(200)
print(df_traj.group_by("series", "arch").agg(pl.col("rep").n_unique().alias("reps"), pl.col("step").max().alias("last_step")).sort("series", "arch"))
print(df_spread)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "frozen random": "#8a8984", "SSL fine-tuned (stable)": "#2a78d6", "from scratch (stable)": "#4a3aa7"}
DASH = {"frozen": [1, 0], "stable": [2, 2]}
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

# (a) every replicate's val2 trajectory at 1k, one panel per width; the second panel is read off the first panel's axis
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
panels_a = []
for i, arch in enumerate(TRAJ_ARCHS):
    y = alt.Y("val_auroc:Q").scale(domain=traj_dom).title("val2 AUROC" if i == 0 else None)
    if i > 0:
        y = y.axis(labels=False, ticks=False)
    panels_a.append(alt.Chart(df_traj.filter(pl.col("arch") == arch)).mark_line(strokeWidth=1.2, opacity=0.8).encode(
        alt.X("step:Q").title("training step"), y, series_color,
        alt.StrokeDash("recipe:N").scale(domain=list(DASH), range=list(DASH.values())).legend(None),
        alt.Detail("rep:N"),
    ).properties(width=250, height=200, title=alt.TitleParams(f"{arch}, n = {TRAJ_N:,}", **PANEL)))
row_a = alt.hconcat(*panels_a, spacing=8).properties(title=alt.TitleParams("a", **LETTER))

# (b) within-cell spread of the val3 endpoint, mean over widths, whiskers = range over widths
spread_x = alt.X("n:O").sort(list(SPREAD_SIZES.values())).title("labelled windows").axis(labelAngle=0)
spread_color = alt.Color("series:N").scale(domain=list(SPREAD.values()), range=[COLORS[s] for s in SPREAD.values()]).title(None)
panel_b = alt.layer(
    alt.Chart(df_spread).mark_rule(strokeWidth=1.2).encode(spread_x, alt.Y("lo:Q"), alt.Y2("hi:Q"), spread_color),
    alt.Chart(df_spread).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        spread_x, alt.Y("mean:Q").title("sd of val3 AUROC over replicates"), spread_color),
).properties(width=170, height=200, title=alt.TitleParams("endpoint spread, SSL encoder", **PANEL))

chart = (
    alt.vconcat(row_a, panel_b.properties(title=alt.TitleParams("b", **LETTER)), spacing=24)
    .resolve_scale(color="independent")  # panel b carries its own colour scale (else Vega merges the domains)
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s3_readout_stability.svg")))
chart.save(str(Path(__file__).with_name("s3_readout_stability.png")), ppi=300)
