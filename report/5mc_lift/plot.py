"""Manuscript Fig 2: anatomy of the 5mC lift. Reads ft_results (selected state, val3 AUROC) and pairs the runs of a partition
(same label rows and seed) into two lifts over from scratch, frozen SSL and SSL fine-tuned: (a, b) each lift against labels
spent, one line per width; (c) both lifts against width at 1k, 5k and 10k; (d) the three series' levels against width at 1k
and 5k with the IPD floor. Means over replicates, whiskers min to max."""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]  # all of val3
SERIES = {("cpg_frozen", "ssl"): "frozen SSL", ("cpg_finetune", "ssl"): "SSL fine-tuned", ("cpg_finetune", "random"): "from scratch"}  # (experiment, init) -> series
LIFTS = ["frozen SSL minus from scratch", "SSL fine-tuned minus from scratch"]  # panels a and b
WIDTH_RUNGS = ["1k", "5k", "10k"]  # panel c
LEVEL_RUNGS = ["1k", "5k"]  # panel d
WIDTHS = [128, 256, 512, 768]

df_lifts = (  # one row per lift, width and rung: the paired lift over the partitions both runs share
    pl.scan_parquet(RESULTS)
    .filter(pl.col("rule") == "selected")
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .group_by("arch", "rung", "labels_spent", "partition")
    .agg(*[pl.col("auroc").filter(pl.col("series") == s).first().alias(s) for s in SERIES.values()])
    .with_columns((pl.col("frozen SSL") - pl.col("from scratch")).alias(LIFTS[0]),
                  (pl.col("SSL fine-tuned") - pl.col("from scratch")).alias(LIFTS[1]))
    .unpivot(on=LIFTS, index=["arch", "rung", "labels_spent", "partition"], variable_name="lift_of", value_name="lift")
    .group_by("lift_of", "arch", "rung", "labels_spent")
    .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
         (pl.col("lift") > 0).sum().alias("positive"), pl.col("lift").count().alias("pairs"))
    .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
    .sort("lift_of", "d_model", "labels_spent")
    .collect()
)
assert df_lifts.height == 2 * 4 * 13 and df_lifts["pairs"].sum() == 2 * 820, "a pair of the two lifts is missing"
df_levels = (  # panel d: the three series' levels per width at the rungs of LEVEL_RUNGS
    pl.scan_parquet(RESULTS)
    .filter((pl.col("rule") == "selected") & pl.col("rung").is_in(LEVEL_RUNGS))
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .group_by("series", "arch", "rung")
    .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"))
    .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
    .sort("rung", "series", "d_model")
    .collect()
)
lift_dom = [min(0.0, float(df_lifts["lo"].min())) - 0.01, float(df_lifts["hi"].max()) + 0.01]  # one range for a, b and c
level_dom = [math.floor(min(float(df_levels["lo"].min()), FLOOR) * 50) / 50, math.ceil(float(df_levels["hi"].max()) * 50) / 50]

pl.Config.set_tbl_rows(110)
pl.Config.set_tbl_width_chars(200)
print(df_lifts)
print(df_lifts.group_by("lift_of").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("mean") > 0).sum().alias("cells_positive"), pl.len().alias("cells")).sort("lift_of"))
print(df_lifts.filter(pl.col("rung").is_in(WIDTH_RUNGS)).pivot(on="d_model", index=["lift_of", "rung"], values="mean").sort("lift_of", "rung"))
print(df_levels)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
RUNG_COLOR = {"1k": "#1f1f1f", "5k": "#767676", "10k": "#b8b8b8"}  # a grey ramp: the blue ramp means width everywhere else
RULE = "#9c9c9c"
W_AB, GAP_AB, GAP_CD = 290, 40, 8  # rows c and d span the plot width of a + b
W_CD = (2 * W_AB + GAP_AB - GAP_CD) // 2
TICKS = [1_000, 10_000, 100_000, 1_000_000]
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

x_labels = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")
x_width = alt.X("d_model:Q").scale(type="log").axis(values=WIDTHS, format="d", labelAngle=0, labelOverlap=False).title("model width (d_model)")
arch_color = alt.Color("arch:N").scale(domain=list(ARCH_COLOR), range=list(ARCH_COLOR.values())).title("architecture")
rung_color = alt.Color("rung:N").scale(domain=list(RUNG_COLOR), range=list(RUNG_COLOR.values())).title("labels")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=lift_dom))

# (a, b) each lift against labels spent, one line per width
panels_ab = []
for letter, lift_of in zip("ab", LIFTS):
    panel = alt.Chart(df_lifts.filter(pl.col("lift_of") == lift_of))
    panels_ab.append(alt.layer(
        zero,
        panel.mark_rule(strokeWidth=1.2).encode(x_labels, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), arch_color),
        panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
            x_labels, alt.Y("mean:Q").scale(domain=lift_dom).title("paired lift (val3 AUROC)"), arch_color),
    ).properties(width=W_AB, height=200, title=alt.TitleParams(letter, subtitle=lift_of, **LETTER_SUB)))
row_ab = alt.hconcat(*panels_ab, spacing=GAP_AB)

# (c) the same lifts against width at the rungs of WIDTH_RUNGS
panels_c = []
for i, lift_of in enumerate(LIFTS):
    y = alt.Y("mean:Q").scale(domain=lift_dom).title("paired lift (val3 AUROC)")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_lifts.filter((pl.col("lift_of") == lift_of) & pl.col("rung").is_in(WIDTH_RUNGS)))
    panels_c.append(alt.layer(
        zero,
        panel.mark_rule(strokeWidth=1.2).encode(x_width, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), rung_color),
        panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(x_width, y, rung_color),
    ).properties(width=W_CD, height=200, title=alt.TitleParams(lift_of, **PANEL)))
row_c = alt.hconcat(*panels_c, spacing=GAP_CD).properties(title=alt.TitleParams("c", **LETTER))

# (d) the levels against width at the rungs of LEVEL_RUNGS, the IPD floor dashed
panels_d = []
for i, rung in enumerate(LEVEL_RUNGS):
    y = alt.Y("mean:Q").scale(domain=level_dom).title("val3 AUROC")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_levels.filter(pl.col("rung") == rung))
    panels_d.append(alt.layer(
        alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=level_dom)),
        panel.mark_rule(strokeWidth=1.2).encode(x_width, alt.Y("lo:Q").scale(domain=level_dom), alt.Y2("hi:Q"), series_color),
        panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(x_width, y, series_color),
    ).properties(width=W_CD, height=200, title=alt.TitleParams(f"{rung} labels", **PANEL)))
row_d = alt.hconcat(*panels_d, spacing=GAP_CD).properties(title=alt.TitleParams("d", **LETTER))

chart = (
    alt.vconcat(row_ab, row_c, row_d, spacing=28)
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("fig2_5mc_lift.svg")))
chart.save(str(Path(__file__).with_name("fig2_5mc_lift.png")), ppi=300)
