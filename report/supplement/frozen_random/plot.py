"""Supplement Fig S2: frozen SSL minus frozen random, both benchmarks. Reads ft_results (selected state on the val3 subset) and
pairs the two frozen runs of a partition (same label rows and seed): the difference against labels spent, one line per width,
mean over replicates with whiskers min to max; 5mC in AUROC (a), m6A in AUPRC at natural prevalence (b)."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
PANELS = {"cpg": "5mC (val3 AUROC)", "m6a": "m6A (val3 AUPRC)"}  # benchmark -> panel title, with the metric its endpoint is scored in

df_lift = (  # one row per benchmark, width and rung: the paired difference of the two frozen encoders
    pl.scan_parquet(RESULTS)
    .filter(pl.col("experiment").is_in(["cpg_frozen", "m6a_frozen"]) & (pl.col("rule") == "selected") & pl.col("init").is_in(["ssl", "random"]))
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by("benchmark", "arch", "rung", "labels_spent", "partition")
    .agg((pl.col("score").filter(pl.col("init") == "ssl").first() - pl.col("score").filter(pl.col("init") == "random").first()).alias("lift"))
    .group_by("benchmark", "arch", "rung", "labels_spent")
    .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
         (pl.col("lift") > 0).sum().alias("positive"), pl.col("lift").count().alias("pairs"))
    .sort("benchmark", "arch", "labels_spent")
    .collect()
)
assert df_lift.height == 2 * 4 * 13 and df_lift["pairs"].sum() == 820 + 816, "a pair of frozen runs is missing"
y_dom = [min(0.0, float(df_lift["lo"].min())) - 0.01, float(df_lift["hi"].max()) + 0.01]

pl.Config.set_tbl_rows(110)
pl.Config.set_tbl_width_chars(200)
print(df_lift)
print(df_lift.group_by("benchmark").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("mean") > 0).sum().alias("cells_positive"), pl.len().alias("cells")).sort("benchmark"))

# ---- styling, cosmetic only
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
RULE = "#9c9c9c"
TICKS = [1_000, 10_000, 100_000, 1_000_000]
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

x = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")
arch_color = alt.Color("arch:N").scale(domain=list(ARCH_COLOR), range=list(ARCH_COLOR.values())).title("architecture")

panels = []
for letter, benchmark in zip("ab", PANELS):
    panel = alt.Chart(df_lift.filter(pl.col("benchmark") == benchmark))
    panels.append(alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=y_dom)),
        panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), arch_color),
        panel.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
            x, alt.Y("mean:Q").scale(domain=y_dom).title("frozen SSL minus frozen random"), arch_color),
    ).properties(width=290, height=200, title=alt.TitleParams(letter, subtitle=PANELS[benchmark], **LETTER_SUB)))

chart = (
    alt.hconcat(*panels, spacing=40)
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s2_frozen_random.svg")))
chart.save(str(Path(__file__).with_name("s2_frozen_random.png")), ppi=300)
