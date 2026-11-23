"""Supplement Fig S16: labels from different molecules against labels from a few, rungs 1k to 10k. Reads ft_results; a budget of
the main design takes about one window per molecule, the arm takes consecutive windows. (a, b) the endpoint of the three
series per width, solid main design, dashed arm; (c, d) per benchmark: the molecule lift (main minus arm), the pretraining
lift (SSL fine-tuned minus from scratch, paired) in each design, and selection-half AUROC minus val3 AUROC in each design."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
RUNGS = ["1k", "2k", "3k", "5k", "10k"]  # the rungs the arm covers
SERIES = {("frozen", "ssl"): "frozen SSL", ("finetune", "ssl"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}  # (recipe arm, init) -> series
DESIGNS = {"": "one per molecule", "_consecutive": "consecutive"}  # experiment suffix -> design of the label blocks
BENCHMARKS = {"cpg": "5mC, val3 AUROC", "m6a": "m6A, val3 AUPRC"}  # benchmark -> the metric its endpoint is scored in
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
KEY = [{"experiment": f"{b}_{arm}{suffix}", "init": init, "series": s, "design": d}  # the twelve (experiment, init) the figure reads
       for b in BENCHMARKS for (arm, init), s in SERIES.items() for suffix, d in DESIGNS.items()]

df_levels = (  # rows a and b: one row per benchmark, design, series, width and rung
    pl.scan_parquet(RESULTS).filter((pl.col("rule") == "selected") & pl.col("rung").is_in(RUNGS))
    .join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by("benchmark", "design", "series", "arch", "rung", "labels_spent")
    .agg(pl.col("score").mean().alias("mean"), pl.col("score").std().alias("sd"), pl.len().alias("replicates"))
    .sort("benchmark", "design", "series", "arch", "labels_spent")
    .collect()
)
assert df_levels.height == 2 * 2 * 3 * 4 * 5 and (df_levels["replicates"] == 25).all(), "a cell of the two designs is missing"
df_molecule = (  # the molecule lift: main design minus arm per cell (different label rows, so a difference of means), then over the four widths
    df_levels.pivot(on="design", index=["benchmark", "series", "arch", "rung", "labels_spent"], values="mean")
    .with_columns((pl.col("one per molecule") - pl.col("consecutive")).alias("lift"))
    .group_by("benchmark", "series", "rung", "labels_spent")
    .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"))
    .sort("benchmark", "series", "labels_spent")
)
df_pretraining = (  # the pretraining lift inside each design: SSL fine-tuned minus from scratch on the same label rows and seed
    pl.scan_parquet(RESULTS).filter((pl.col("rule") == "selected") & pl.col("rung").is_in(RUNGS))
    .join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by("benchmark", "design", "arch", "rung", "labels_spent", "partition")
    .agg((pl.col("score").filter(pl.col("series") == "SSL fine-tuned").first() - pl.col("score").filter(pl.col("series") == "from scratch").first()).alias("lift"))
    .group_by("benchmark", "design", "arch", "rung", "labels_spent")
    .agg(pl.col("lift").mean().alias("mean"), (pl.col("lift") > 0).sum().alias("positive"), pl.col("lift").count().alias("pairs"))
    .sort("benchmark", "design", "arch", "labels_spent")
    .collect()
)
assert df_pretraining["pairs"].sum() == 2 * 2 * 4 * 5 * 25, "a pair of the pretraining lift is missing"
df_optimism = (  # how far the half the choices are made on overstates val3: AUROC on both sides, the runs of the four widths together
    pl.scan_parquet(RESULTS).filter((pl.col("rule") == "selected") & pl.col("rung").is_in(RUNGS))
    .join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .with_columns((pl.col("sel_auroc_selected") - pl.col("auroc")).alias("gap"))
    .group_by("benchmark", "design", "series", "rung", "labels_spent")
    .agg(pl.col("gap").mean().alias("mean"), pl.col("gap").std().alias("sd"), pl.len().alias("runs"))
    .sort("benchmark", "design", "series", "labels_spent")
    .collect()
)

pl.Config.set_tbl_rows(130)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
print(df_levels.pivot(on="design", index=["benchmark", "series", "arch", "rung"], values=["mean", "sd"]))
print(df_molecule)
print(df_pretraining.pivot(on="design", index=["benchmark", "arch", "rung"], values="mean"))
print(df_pretraining.group_by("benchmark", "design").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("mean") > 0).sum().alias("cells_positive"), pl.len().alias("cells")).sort("benchmark", "design"))
print(df_optimism.pivot(on="design", index=["benchmark", "series", "rung"], values=["mean", "sd"]))

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
DASH = {"one per molecule": [1, 0], "consecutive": [4, 3]}
RULE = "#9c9c9c"
PANEL_W, PANEL_H = 170, 170
WIDE_W, DIFF_H = 215, 190
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

x = alt.X("labels_spent:Q").scale(type="log").axis(values=[1_000, 2_000, 5_000, 10_000], format="~s").title("labels spent")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arch_color = alt.Color("arch:N").scale(domain=list(ARCH_COLOR), range=list(ARCH_COLOR.values())).title("architecture")
design_dash = alt.StrokeDash("design:N").scale(domain=list(DASH), range=list(DASH.values())).title("labels of a budget")

rows = []
for letters, benchmark in zip(["ac", "bd"], BENCHMARKS):
    # (a, b) the endpoint per width in both designs
    in_row = df_levels.filter(pl.col("benchmark") == benchmark)
    y_dom = [float(in_row["mean"].min()) - 0.01, float(in_row["mean"].max()) + 0.01]
    panels = []
    for i, arch in enumerate(ARCH_LABEL):
        y = alt.Y("mean:Q").scale(domain=y_dom).title(BENCHMARKS[benchmark])
        if i > 0:
            y = y.axis(labels=False, ticks=False).title(None)
        panel = alt.Chart(in_row.filter(pl.col("arch") == arch))
        panels.append(alt.layer(
            panel.mark_line(strokeWidth=1.8).encode(x, y, series_color, design_dash),  # points apart, so the legend draws the dash
            panel.mark_point(filled=True, size=26, opacity=1).encode(x, y, series_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
    rows.append(alt.hconcat(*panels, spacing=8).properties(title=alt.TitleParams(letters[0], **LETTER)))

    # (c, d) the three differences of the benchmark
    molecule = alt.Chart(df_molecule.filter(pl.col("benchmark") == benchmark))
    panel_molecule = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q")),
        molecule.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q"), alt.Y2("hi:Q"), series_color),
        molecule.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x, alt.Y("mean:Q").title("per molecule minus consecutive"), series_color),
    ).properties(width=WIDE_W, height=DIFF_H, title=alt.TitleParams("molecule lift (whiskers: the four widths)", **PANEL))
    pretraining = alt.Chart(df_pretraining.filter(pl.col("benchmark") == benchmark))
    panel_pretraining = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q")),
        pretraining.mark_line(strokeWidth=1.8).encode(x, alt.Y("mean:Q").title("fine-tuned minus from scratch"), arch_color, design_dash),
        pretraining.mark_point(filled=True, size=26, opacity=1).encode(x, alt.Y("mean:Q"), arch_color),
    ).properties(width=WIDE_W, height=DIFF_H, title=alt.TitleParams("pretraining lift in each design", **PANEL))
    optimism = alt.Chart(df_optimism.filter(pl.col("benchmark") == benchmark))
    panel_optimism = alt.layer(
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q")),
        optimism.mark_line(strokeWidth=1.8).encode(x, alt.Y("mean:Q").title("selection half minus val3"), series_color, design_dash),
        optimism.mark_point(filled=True, size=26, opacity=1).encode(x, alt.Y("mean:Q"), series_color),
    ).properties(width=WIDE_W, height=DIFF_H, title=alt.TitleParams("optimism of the selection half (AUROC)", **PANEL))
    rows.append(alt.hconcat(panel_molecule, panel_pretraining, panel_optimism, spacing=30).resolve_scale(color="independent")
                .properties(title=alt.TitleParams(letters[1], subtitle=BENCHMARKS[benchmark], **LETTER_SUB)))

chart = (
    alt.vconcat(rows[0], rows[2], rows[1], rows[3], spacing=26)  # a, b the endpoints; c, d the differences
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s16_consecutive_arm.svg")))
chart.save(str(Path(__file__).with_name("s16_consecutive_arm.png")), ppi=300)
