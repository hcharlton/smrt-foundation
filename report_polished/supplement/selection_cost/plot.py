"""Supplement Fig S9: what selecting the checkpoint inside a fine-tune run is worth, 5mC. Reads ft_metrics (the selected
step of every reported run) and the two curves parquets (every val2 evaluation of every run) and draws, per width, the label
ladder scored on val2 at the selected step (solid) and at the last step of the budget (dashed), mean over replicates; then
where the selected step lies in the budget (median, whiskers min to max; 1 = the last step). Numbers: make_table.py here."""

import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
CURVES = {"finetune_frozen_full_cpgv3": ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet",
          "finetune_stable_joint_cpgv3": ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet"}
SERIES = {  # (experiment, init_name) -> series label
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint_cpgv3", "random"): "from scratch",
}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
SCORING = ["selected step", "last step of the budget"]  # the two scorings of every run, in legend order
LADDER = [1000, 5000, 10000, 100000, 8000000]
RUN = ["series", "arch", "size", "rep"]

df_runs = (  # one row per reported run: its val2 AUROC at the selected step and at the last step of its budget
    pl.concat([pl.scan_parquet(path).select(pl.lit(experiment).alias("experiment"), "init_name", "arch",
                                            pl.col("size").cast(pl.Int64), pl.col("rep").cast(pl.Int64), "step", "val_auroc")
               for experiment, path in CURVES.items()])  # every val2 evaluation; the curves store size and rep as Int32, ft_metrics as Int64
    .join(pl.scan_parquet(METRICS).select("experiment", "init_name", "arch", "size", "rep", pl.col("step").alias("selected_step")),
          on=["experiment", "init_name", "arch", "size", "rep"])
    .join(pl.LazyFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init_name"])
    .group_by(*RUN, "selected_step")
    .agg(pl.col("val_auroc").filter(pl.col("step") == pl.col("selected_step")).first().alias(SCORING[0]),
         pl.col("step").max().alias("last_step"),
         pl.col("val_auroc").sort_by("step").last().alias(SCORING[1]))
    .with_columns((pl.col("selected_step") / pl.col("last_step")).alias("share"))
    .sort(RUN)
    .collect()
)
assert df_runs.height == 180 and df_runs[SCORING[0]].null_count() == 0, "a run is missing, or its selected step is not in its trajectory"
df_levels = (  # row a: mean over replicates per cell and scoring
    df_runs.unpivot(on=SCORING, index=RUN, variable_name="scoring", value_name="auroc")
    .group_by("series", "arch", "size", "scoring").agg(pl.col("auroc").mean())
    .sort("series", "arch", "scoring", "size")
)
df_share = (  # row b: where the selected step lies in the budget, over replicates
    df_runs.group_by("series", "arch", "size")
    .agg(pl.col("share").median().alias("median"), pl.col("share").min().alias("lo"), pl.col("share").max().alias("hi"))
    .sort("series", "arch", "size")
)
auroc_dom = [math.floor(df_levels["auroc"].min() * 20) / 20, math.ceil(df_levels["auroc"].max() * 20) / 20]  # row a, on the 0.05 grid

pl.Config.set_tbl_rows(200)
pl.Config.set_tbl_width_chars(200)
print(df_runs)
print(df_levels.filter(pl.col("size") == 1000).pivot(on="scoring", index=["arch", "series"], values="auroc").sort("arch", "series"))
print(df_share)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
DASH = {"selected step": [1, 0], "last step of the budget": [4, 3]}
PANEL_W, PANEL_H = 210, 190
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
scoring_dash = alt.StrokeDash("scoring:N").scale(domain=list(DASH), range=list(DASH.values())).title(None)
x = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")

# (a) the ladder at both scorings, one panel per width; the y range is shared and shown on the first panel only
panels_a = []
for i, arch in enumerate(ARCH_LABEL):
    y = alt.Y("auroc:Q").scale(domain=auroc_dom).title("val2 AUROC")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_levels.filter(pl.col("arch") == arch))
    panels_a.append(alt.layer(
        panel.mark_line(strokeWidth=1.8).encode(x, y, series_color, scoring_dash),  # points apart, so the legend draws the dash
        panel.mark_point(filled=True, size=28, opacity=1).encode(x, y, series_color),
    ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
row_a = alt.hconcat(*panels_a, spacing=8).properties(title=alt.TitleParams("a", **LETTER))

# (b) where the selected step lies in the budget
panels_b = []
for i, arch in enumerate(ARCH_LABEL):
    y = alt.Y("median:Q").scale(domain=[0, 1]).title("selected step / steps in the budget")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_share.filter(pl.col("arch") == arch))
    panels_b.append(alt.layer(
        panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=[0, 1]), alt.Y2("hi:Q"), series_color),
        panel.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=28)).encode(x, y, series_color),
    ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
row_b = alt.hconcat(*panels_b, spacing=8).properties(title=alt.TitleParams("b", **LETTER))

chart = (
    alt.vconcat(row_a, row_b, spacing=24)
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s9_selection_cost.svg")))
chart.save(str(Path(__file__).with_name("s9_selection_cost.png")), ppi=300)
