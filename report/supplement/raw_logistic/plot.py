"""Supplement Fig S15: logistic regression on the raw normalised 32-base window beside the three deep series, 5mC val3 AUROC
against labelled windows, one panel per width (the layout of Fig 1c). The linear model is width-free, so its two lines
(kinetics + sequence, 192 features; kinetics only, 64) repeat in every panel; whiskers are min to max over replicates, the
dashed rule the IPD floor. Sources: raw_logistic.parquet beside this script (collect.py), data/02_analysis/ft_metrics.parquet
(ft_collect), analysis/5mc_ipd_floor_v3/stats.json.

  python report/supplement/raw_logistic/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LOGISTIC = Path(__file__).with_name("raw_logistic.parquet")
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]
ARMS = {("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
        ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
        ("finetune_stable_joint_cpgv3", "random"): "from scratch"}
LINEAR = {"kinetics + sequence": "logistic, kinetics + sequence", "kinetics": "logistic, kinetics only"}
ARCHS = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]

# --- cosmetics ---------------------------------------------------------------
SERIES = list(ARMS.values()) + list(LINEAR.values())
COLORS = ["#eb6834", "#2a78d6", "#4a3aa7", "#000000", "#8c8c8c"]
DASHES = [[1, 0], [1, 0], [1, 0], [1, 0], [6, 4]]
LINE = dict(strokeWidth=2.0, point=alt.OverlayMarkDef(filled=True, size=36))
WHISKER = dict(strokeWidth=1.2)
FLOOR_LINE = dict(strokeDash=[4, 4], color="#9c9c9c")
PANEL_W, PANEL_H, FONT_PX = 260, 240, 12
# -----------------------------------------------------------------------------

df_levels = (
    pl.concat([
        pl.scan_parquet(METRICS)
        .join(pl.LazyFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in ARMS.items()]), on=["experiment", "init_name"])
        .select("series", "arch", "size", "rep", pl.col("test_auroc").alias("auroc")),
        pl.scan_parquet(LOGISTIC)
        .filter(pl.col("selected"))
        .join(pl.LazyFrame([{"features": f, "series": s} for f, s in LINEAR.items()]), on="features")
        .join(pl.LazyFrame({"arch": list(ARCHS)}), how="cross")  # the width-free lines drawn in every panel
        .select("series", "arch", "size", "rep", pl.col("val3_auroc").alias("auroc")),
    ])
    .group_by("series", "arch", "size")
    .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
    .sort("series", "arch", "size")
    .collect()
)
assert df_levels.shape[0] == len(SERIES) * len(ARCHS) * len(LADDER)
print(df_levels.filter(pl.col("arch") == "d768_L8").pivot(on="size", index="series", values="mean"))

df_pairs = (  # from scratch minus the 192-feature linear model on the same chunk and val3 rows, per replicate
    pl.scan_parquet(METRICS)
    .filter((pl.col("experiment") == "finetune_stable_joint_cpgv3") & (pl.col("init_name") == "random"))
    .select("arch", "size", "rep", pl.col("test_auroc").alias("scratch"))
    .join(pl.scan_parquet(LOGISTIC).filter(pl.col("selected") & (pl.col("features") == "kinetics + sequence"))
          .select("size", "rep", pl.col("val3_auroc").alias("logistic")), on=["size", "rep"])
    .with_columns((pl.col("scratch") - pl.col("logistic")).alias("diff"))
    .group_by("arch", "size")
    .agg(pl.col("diff").mean().alias("mean_diff"), (pl.col("diff") > 0).sum().alias("n_pos"), pl.len().alias("n"))
    .sort("arch", "size")
    .collect()
)
print(df_pairs.pivot(on="size", index="arch", values="mean_diff"))
print(df_pairs.pivot(on="size", index="arch", values="n_pos"))

y_dom = [float(min(df_levels["lo"].min(), FLOOR)) - 0.01, float(df_levels["hi"].max()) + 0.01]
color = alt.Color("series:N").scale(domain=SERIES, range=COLORS).title(None)
dash = alt.StrokeDash("series:N").scale(domain=SERIES, range=DASHES).title(None)
x = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")
panels = []
for i, (arch, label) in enumerate(ARCHS.items()):
    d = df_levels.filter(pl.col("arch") == arch)
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC" if i == 0 else None)
    y = y if i == 0 else y.axis(labels=False, ticks=False)
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(**FLOOR_LINE).encode(alt.Y("y:Q").scale(domain=y_dom))
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(**WHISKER).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), color)
    lines = alt.Chart(d).mark_line(**LINE).encode(x, y, color, dash)
    panels.append(alt.layer(floor, whiskers, lines).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(label, fontWeight="normal", fontSize=FONT_PX + 1)))
chart = (
    alt.hconcat(*panels, spacing=8)
    .configure_axis(labelFontSize=FONT_PX, titleFontSize=FONT_PX, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=FONT_PX, symbolStrokeWidth=2, symbolSize=120)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s15_raw_logistic.svg"))
chart.save(str(OUT / "s15_raw_logistic.png"), ppi=300)
