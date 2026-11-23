"""Manuscript Fig 3: the m6A label ladder, twin of Fig 1c and Fig 2a, b. Reads ft_results (selected state, AUPRC on the 1M-row
val3 subset at natural prevalence) and draws (a) AUPRC against labels spent per width for frozen SSL, SSL fine-tuned and from
scratch, the IPD floor and the reference CNN dashed; (b, c) the two paired lifts over from scratch, one line per width.
Means over replicates, whiskers min to max."""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
FLOOR = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]  # all of val3
REFERENCE = json.loads((ROOT / "analysis/m6a_reference_cnn/stats.json").read_text())["reference_cnn"]["aupr"]  # all of val3
SERIES = {("m6a_frozen", "ssl"): "frozen SSL", ("m6a_finetune", "ssl"): "SSL fine-tuned", ("m6a_finetune", "random"): "from scratch"}  # (experiment, init) -> series
LIFTS = ["frozen SSL minus from scratch", "SSL fine-tuned minus from scratch"]  # panels b and c
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}

df_levels = (  # panel a: one row per series, width and rung
    pl.scan_parquet(RESULTS)
    .filter(pl.col("rule") == "selected")
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .group_by("series", "arch", "rung", "labels_spent")
    .agg(pl.col("auprc").mean().alias("mean"), pl.col("auprc").min().alias("lo"), pl.col("auprc").max().alias("hi"), pl.len().alias("replicates"))
    .sort("series", "arch", "labels_spent")
    .collect()
)
assert df_levels.height == 3 * 4 * 13 and df_levels["replicates"].sum() == 3 * 816, "a cell or a run of the three series is missing"
df_lifts = (  # panels b and c: the paired lift over the partitions both runs share
    pl.scan_parquet(RESULTS)
    .filter(pl.col("rule") == "selected")
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .group_by("arch", "rung", "labels_spent", "partition")
    .agg(*[pl.col("auprc").filter(pl.col("series") == s).first().alias(s) for s in SERIES.values()])
    .with_columns((pl.col("frozen SSL") - pl.col("from scratch")).alias(LIFTS[0]),
                  (pl.col("SSL fine-tuned") - pl.col("from scratch")).alias(LIFTS[1]))
    .unpivot(on=LIFTS, index=["arch", "rung", "labels_spent", "partition"], variable_name="lift_of", value_name="lift")
    .group_by("lift_of", "arch", "rung", "labels_spent")
    .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
         (pl.col("lift") > 0).sum().alias("positive"), pl.col("lift").count().alias("pairs"))
    .sort("lift_of", "arch", "labels_spent")
    .collect()
)
assert df_lifts.height == 2 * 4 * 13 and df_lifts["pairs"].sum() == 2 * 816, "a pair of the two lifts is missing"
y_dom = [math.floor(min(float(df_levels["lo"].min()), FLOOR) * 50) / 50, 1.0]
lift_dom = [float(df_lifts["lo"].min()) - 0.01, float(df_lifts["hi"].max()) + 0.01]  # one range for b and c

pl.Config.set_tbl_rows(110)
pl.Config.set_tbl_width_chars(200)
print(df_levels.pivot(on="series", index=["arch", "rung", "labels_spent", "replicates"], values="mean"))
print(df_lifts)
print(df_lifts.group_by("lift_of").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("mean") > 0).sum().alias("cells_positive"), pl.len().alias("cells")).sort("lift_of"))
print("IPD floor AUPR and reference CNN AUPR (all of val3):", FLOOR, REFERENCE)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
ANCHORS = {"IPD floor": (FLOOR, "#9c9c9c", 167, "right"), "reference CNN": (REFERENCE, "#444444", 3, "left")}  # dashed rule: (level, colour, label x in px, label align)
TICKS = [1_000, 10_000, 100_000, 1_000_000]
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

x = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arch_color = alt.Color("arch:N").scale(domain=list(ARCH_COLOR), range=list(ARCH_COLOR.values())).title("architecture")

# (a) the ladder, one panel per width; the two anchors carry their colour as a mark property and their name on the first panel
panels_a = []
for i, arch in enumerate(ARCH_LABEL):
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUPRC, natural prevalence")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_levels.filter(pl.col("arch") == arch))
    layers = [alt.Chart(pl.DataFrame({"y": [level]})).mark_rule(strokeDash=[4, 4], color=color).encode(alt.Y("y:Q").scale(domain=y_dom))
              for level, color, _, _ in ANCHORS.values()]
    if i == 0:
        layers += [alt.Chart(pl.DataFrame({"y": [level], "label": [name]})).mark_text(align=align, baseline="bottom", dy=-2, fontSize=9, color=color).encode(
            alt.X(value=at), alt.Y("y:Q").scale(domain=y_dom), alt.Text("label:N")) for name, (level, color, at, align) in ANCHORS.items()]
    layers += [panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color),
               panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(x, y, series_color)]
    panels_a.append(alt.layer(*layers).properties(width=170, height=215, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
row_a = alt.hconcat(*panels_a, spacing=6).properties(title=alt.TitleParams("a", **LETTER))

# (b, c) the two paired lifts against labels spent, one line per width
panels_bc = []
for letter, lift_of in zip("bc", LIFTS):
    panel = alt.Chart(df_lifts.filter(pl.col("lift_of") == lift_of))
    panels_bc.append(alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=lift_dom)),
        panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), arch_color),
        panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
            x, alt.Y("mean:Q").scale(domain=lift_dom).title("paired lift (val3 AUPRC)"), arch_color),
    ).properties(width=290, height=200, title=alt.TitleParams(letter, subtitle=lift_of, **LETTER_SUB)))
row_bc = alt.hconcat(*panels_bc, spacing=40)

chart = (
    alt.vconcat(row_a, row_bc, spacing=28)
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("fig3_m6a_label_efficiency.svg")))
chart.save(str(Path(__file__).with_name("fig3_m6a_label_efficiency.png")), ppi=300)
