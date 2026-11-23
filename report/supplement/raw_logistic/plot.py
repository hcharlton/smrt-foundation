"""Supplement Fig S15: logistic regression on the raw normalised 32-base window beside the three deep series, both benchmarks.
Reads raw_logistic.parquet (collect.py here: the linear model on the runs' own label partitions, C chosen on the selection
half) and ft_results, and draws the endpoint against labels spent, one panel per width; the linear model is width-free, so
its two lines repeat in every panel. Means over replicates, whiskers min to max; printed: from scratch minus the linear model."""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
LOGISTIC = Path(__file__).with_name("raw_logistic.parquet")
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
FLOOR = {"cpg": json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"],  # all of val3, in the benchmark's metric
         "m6a": json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]}
ARMS = {("frozen", "ssl"): "frozen SSL", ("finetune", "ssl"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}  # (recipe arm, init) -> series
LINEAR = {"kinetics + sequence": "logistic, kinetics + sequence", "kinetics": "logistic, kinetics only"}
ARCHS = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
BENCHMARKS = {"cpg": "val3 AUROC, 5mC", "m6a": "val3 AUPRC, m6A"}  # benchmark -> y title

df_levels = (  # one row per benchmark, series, width and rung; the endpoint in the benchmark's metric
    pl.concat([
        pl.scan_parquet(RESULTS).filter(pl.col("rule") == "selected")
        .join(pl.LazyFrame([{"experiment": f"{b}_{arm}", "init": i, "series": s} for b in BENCHMARKS for (arm, i), s in ARMS.items()]), on=["experiment", "init"])
        .select("benchmark", "series", "arch", "labels_spent", "partition", "auroc", "auprc"),
        pl.scan_parquet(LOGISTIC).filter(pl.col("selected"))
        .join(pl.LazyFrame([{"features": f, "series": s} for f, s in LINEAR.items()]), on="features")
        .join(pl.LazyFrame({"arch": list(ARCHS)}), how="cross")  # the width-free lines drawn in every panel
        .select("benchmark", "series", "arch", "labels_spent", "partition", "auroc", "auprc"),
    ])
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by("benchmark", "series", "arch", "labels_spent")
    .agg(pl.col("score").mean().alias("mean"), pl.col("score").min().alias("lo"), pl.col("score").max().alias("hi"), pl.len().alias("replicates"))
    .sort("benchmark", "series", "arch", "labels_spent")
    .collect()
)
assert df_levels.height == 2 * 5 * 4 * 13, "a cell of the five series is missing"

df_pairs = (  # from scratch minus the 192-feature linear model on the same label partition and endpoint rows
    pl.scan_parquet(RESULTS).filter((pl.col("rule") == "selected") & pl.col("experiment").is_in(["cpg_finetune", "m6a_finetune"]) & (pl.col("init") == "random"))
    .select("benchmark", "arch", "rung", "labels_spent", "partition", pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("scratch"))
    .join(pl.scan_parquet(LOGISTIC).filter(pl.col("selected") & (pl.col("features") == "kinetics + sequence"))
          .select("partition", pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("logistic")), on="partition")
    .with_columns((pl.col("scratch") - pl.col("logistic")).alias("difference"))
    .group_by("benchmark", "arch", "rung", "labels_spent")
    .agg(pl.col("difference").mean().alias("mean"), (pl.col("difference") > 0).sum().alias("positive"), pl.len().alias("pairs"))
    .sort("benchmark", "arch", "labels_spent")
    .collect()
)
assert df_pairs["pairs"].sum() == 820 + 816, "a from-scratch run without its linear model, or the reverse"

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
print(df_levels.filter(pl.col("arch") == "d768_L8").pivot(on="labels_spent", index=["benchmark", "series"], values="mean"))
print(df_pairs.pivot(on="rung", index=["benchmark", "arch"], values="mean"))
print(df_pairs.pivot(on="rung", index=["benchmark", "arch"], values="positive"))
print(pl.read_parquet(LOGISTIC).filter(pl.col("selected")).group_by("benchmark", "features", "C").len().sort("benchmark", "features", "C"))

# ---- styling, cosmetic only
SERIES = list(ARMS.values()) + list(LINEAR.values())
COLORS = ["#eb6834", "#2a78d6", "#4a3aa7", "#000000", "#8c8c8c"]
DASHES = [[1, 0], [1, 0], [1, 0], [1, 0], [6, 4]]
LINE = dict(strokeWidth=2.0, point=alt.OverlayMarkDef(filled=True, size=30))
WHISKER = dict(strokeWidth=1.2)
FLOOR_LINE = dict(strokeDash=[4, 4], color="#9c9c9c")
PANEL_W, PANEL_H, FONT_PX = 230, 220, 12
TICKS = [1_000, 10_000, 100_000, 1_000_000]

color = alt.Color("series:N").scale(domain=SERIES, range=COLORS).title(None)
dash = alt.StrokeDash("series:N").scale(domain=SERIES, range=DASHES).title(None)
x = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")

rows = []
for letter, benchmark in zip("ab", BENCHMARKS):
    in_row = df_levels.filter(pl.col("benchmark") == benchmark)
    y_dom = [min(float(in_row["lo"].min()), FLOOR[benchmark]) - 0.01, float(in_row["hi"].max()) + 0.01]
    panels = []
    for i, arch in enumerate(ARCHS):
        y = alt.Y("mean:Q").scale(domain=y_dom).title(BENCHMARKS[benchmark])
        if i > 0:
            y = y.axis(labels=False, ticks=False).title(None)
        panel = alt.Chart(in_row.filter(pl.col("arch") == arch))
        panels.append(alt.layer(
            alt.Chart(pl.DataFrame({"y": [FLOOR[benchmark]]})).mark_rule(**FLOOR_LINE).encode(alt.Y("y:Q").scale(domain=y_dom)),
            panel.mark_rule(**WHISKER).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), color),
            panel.mark_line(**LINE).encode(x, y, color, dash),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCHS[arch], fontWeight="normal", fontSize=FONT_PX + 1)))
    rows.append(alt.hconcat(*panels, spacing=8).properties(title=alt.TitleParams(letter, anchor="start", fontWeight="bold", fontSize=13)))

chart = (
    alt.vconcat(*rows, spacing=24)
    .configure_axis(labelFontSize=FONT_PX, titleFontSize=FONT_PX, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=FONT_PX, symbolStrokeWidth=2, symbolSize=120)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s15_raw_logistic.svg")))
chart.save(str(Path(__file__).with_name("s15_raw_logistic.png")), ppi=300)
