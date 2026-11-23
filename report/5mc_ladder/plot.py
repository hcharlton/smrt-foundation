"""Manuscript Fig 1c: the 5mC label ladder. Reads ft_results (one row per run and scored state; here the selected state on the
1M-row val3 subset) and draws val3 AUROC against the labels a run spent (training plus selection), one panel per width, for
frozen SSL, SSL fine-tuned and from scratch: mean over replicates, whiskers min to max, the no-model IPD floor dashed."""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]  # all of val3
SERIES = {  # (experiment, init) -> series; the pretrained series start from the milestone the budgeted probe chose
    ("cpg_frozen", "ssl"): "frozen SSL",
    ("cpg_finetune", "ssl"): "SSL fine-tuned",
    ("cpg_finetune", "random"): "from scratch",
}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}

df_levels = (  # one row per series, width and rung: the replicates' mean, minimum and maximum
    pl.scan_parquet(RESULTS)
    .filter(pl.col("rule") == "selected")
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .group_by("series", "arch", "rung", "labels_spent")
    .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("replicates"))
    .sort("series", "arch", "labels_spent")
    .collect()
)
assert df_levels.height == 3 * 4 * 13 and df_levels["replicates"].sum() == 3 * 820, "a cell or a run of the three series is missing"
y_dom = [math.floor(min(float(df_levels["lo"].min()), FLOOR) * 50) / 50, math.ceil(float(df_levels["hi"].max()) * 50) / 50]  # on the 0.02 grid

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_width_chars(200)
print(df_levels.pivot(on="series", index=["arch", "rung", "labels_spent", "replicates"], values="mean"))
print("IPD floor AUROC (all of val3):", FLOOR)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
RULE = "#9c9c9c"
FONT, FONT_PX = "sans-serif", 13  # 13 px matches the labels of the Fig 1 draw.io canvas
PANEL_W, PANEL_H = 285, 240
TICKS = [1_000, 10_000, 100_000, 1_000_000]

series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
x = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")

panels = []
for i, arch in enumerate(ARCH_LABEL):
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_levels.filter(pl.col("arch") == arch))
    panels.append(alt.layer(
        alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=y_dom)),
        panel.mark_rule(strokeWidth=1.4).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color),
        panel.mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(filled=True, size=40)).encode(x, y, series_color),
    ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], fontWeight="normal", fontSize=FONT_PX + 1)))

chart = (
    alt.hconcat(*panels, spacing=8)
    .configure(font=FONT)
    .configure_axis(labelFontSize=FONT_PX, titleFontSize=FONT_PX, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=FONT_PX, titleFontSize=FONT_PX, symbolStrokeWidth=2, symbolSize=120)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("fig1c_5mc_ladder.svg")))
chart.save(str(Path(__file__).with_name("fig1c_5mc_ladder.png")), ppi=300)
