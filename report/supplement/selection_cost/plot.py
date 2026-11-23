"""Supplement Fig S9: what the selection half of a label budget buys, per width, 5mC (a to d) and m6A (e to h). Reads ft_results,
ft_runs and ft_records. Rows: the endpoint at the selected step and at the last step of the same run; selected at rung n minus
last at rung 2n, the same labels all spent on training (last milestone, last step; whiskers 2 SE); the full-half AUROC lost
had the step been picked on the first 500 or 5,000 selection rows; where the selected step lies in the schedule."""

import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
RUNS = ROOT / "data/02_analysis/ft_runs.parquet"
RECORDS = ROOT / "data/02_analysis/ft_records.parquet"
BENCHMARKS = {"cpg": "5mC, val3 AUROC", "m6a": "m6A, val3 AUPRC"}  # benchmark -> the metric its endpoint is scored in
SERIES = {("frozen", "ssl"): "frozen SSL", ("finetune", "ssl"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}  # (recipe arm, init) -> series
NO_CHOICE = {("frozen", "ssl_last"): "frozen SSL", ("finetune", "ssl_last"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}  # the same series with no label spent on a choice
KEY = [{"experiment": f"{b}_{arm}", "init": i, "series": s} for b in BENCHMARKS for (arm, i), s in SERIES.items()]
KEY_NO_CHOICE = [{"experiment": f"{b}_{arm}", "init": i, "series": s} for b in BENCHMARKS for (arm, i), s in NO_CHOICE.items()]
SCORING = {"selected": "selected step", "last": "last step of the schedule"}  # rule -> the two scorings of a run, in legend order
PAIRS = {"1k": "2k", "5k": "10k", "50k": "100k", "500k": "1M"}  # rung n -> rung 2n, which trains on the n labels rung n spends
SMALL_BUDGETS = {500: "first 500 selection rows", 5000: "first 5,000 selection rows"}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
score = pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc")  # the endpoint in the benchmark's metric
CELL = ["benchmark", "series", "arch", "rung", "labels_spent"]

df_levels = (  # rows a, e: the same runs scored at their selected step and at their last step, mean over replicates
    pl.scan_parquet(RESULTS).join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .group_by(*CELL, pl.col("rule").replace_strict(SCORING).alias("scoring"))
    .agg(score.mean().alias("mean"), pl.len().alias("replicates"))
    .sort(*CELL, "scoring")
    .collect()
)
assert df_levels.height == 2 * 3 * 4 * 13 * 2 and df_levels["replicates"].sum() == 2 * 3 * (820 + 816), "a scored state of the three series is missing"
df_equal = (  # rows b, f: selected at rung n minus last at rung 2n, a difference of two cell means with its standard error
    pl.scan_parquet(RESULTS).filter(pl.col("rule") == "selected").join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .group_by(*CELL).agg(score.mean().alias("selected_n"), (score.var() / pl.len()).alias("var_n"))
    .join(pl.scan_parquet(RESULTS).filter(pl.col("rule") == "last").join(pl.LazyFrame(KEY_NO_CHOICE), on=["experiment", "init"])
          .group_by("benchmark", "series", "arch", pl.col("rung").alias("rung_2n")).agg(score.mean().alias("last_2n"), (score.var() / pl.len()).alias("var_2n"))
          .join(pl.LazyFrame([{"rung": n, "rung_2n": n2} for n, n2 in PAIRS.items()]), on="rung_2n"),
          on=["benchmark", "series", "arch", "rung"])
    .with_columns((pl.col("selected_n") - pl.col("last_2n")).alias("difference"), (pl.col("var_n") + pl.col("var_2n")).sqrt().alias("se"))
    .with_columns((pl.col("difference") - 2 * pl.col("se")).alias("lo"), (pl.col("difference") + 2 * pl.col("se")).alias("hi"))
    .select(*CELL, "rung_2n", "selected_n", "last_2n", "difference", "se", "lo", "hi")
    .sort(*CELL)
    .collect()
)
assert df_equal.height == 2 * 3 * 4 * 4, "a rung pair of the equal-spend view is missing"
df_regret = (  # rows c, g: per run and nested budget, the step that budget picks, read on the full selection half; regret against the full half's own pick
    pl.scan_parquet(RECORDS).join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .group_by(*CELL, "partition", "budget_rows")
    .agg(pl.col("step").sort_by([pl.col("sel_auroc").fill_nan(-1.0), pl.col("step")], descending=[True, False]).first().alias("picked_step"))  # first maximum
    .join(pl.scan_parquet(RECORDS).filter(pl.col("is_full_budget")).join(pl.LazyFrame(KEY), on=["experiment", "init"])
          .select("benchmark", "series", "arch", "partition", pl.col("step").alias("picked_step"), pl.col("sel_auroc").alias("full_auroc")),
          on=["benchmark", "series", "arch", "partition", "picked_step"])
    .with_columns((pl.col("full_auroc").max().over("benchmark", "series", "arch", "partition") - pl.col("full_auroc")).alias("regret"))
    .filter(pl.col("budget_rows").is_in(list(SMALL_BUDGETS)))
    .group_by(*CELL, pl.col("budget_rows").replace_strict(SMALL_BUDGETS, return_dtype=pl.Utf8).alias("budget"))
    .agg(pl.col("regret").mean().alias("mean"), pl.col("regret").max().alias("max"), pl.len().alias("runs"))
    .sort(*CELL, "budget")
    .collect()
)
df_share = (  # rows d, h: where the selected step lies in the schedule, over replicates
    pl.scan_parquet(RUNS).join(pl.LazyFrame(KEY), on=["experiment", "init"])
    .with_columns((pl.col("selected_step") / pl.col("total_steps")).alias("share"))
    .group_by(*CELL).agg(pl.col("share").median().alias("median"), pl.col("share").min().alias("lo"), pl.col("share").max().alias("hi"))
    .sort(*CELL)
    .collect()
)
assert df_share.height == 2 * 3 * 4 * 13

pl.Config.set_tbl_rows(320)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
print(df_levels.pivot(on="scoring", index=CELL, values="mean").with_columns((pl.col(SCORING["selected"]) - pl.col(SCORING["last"])).alias("selected_minus_last")))
print(df_equal)
print(df_regret.pivot(on="budget", index=CELL, values="mean"))
print(df_share)

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
DASH = [[1, 0], [4, 3]]  # the first and the second entry of a two-way legend
RULE = "#9c9c9c"
PANEL_W, PANEL_H = 200, 150
TICKS = [1_000, 10_000, 100_000, 1_000_000]
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
scoring_dash = alt.StrokeDash("scoring:N").scale(domain=list(SCORING.values()), range=DASH).title(None)
budget_dash = alt.StrokeDash("budget:N").scale(domain=list(SMALL_BUDGETS.values()), range=DASH).title(None)
x = alt.X("labels_spent:Q").scale(type="log", domain=[1_000, 3_500_000]).axis(values=TICKS, format="~s").title("labels spent")

rows = []
for letters, benchmark in zip(["abcd", "efgh"], BENCHMARKS):
    in_block = pl.col("benchmark") == benchmark
    level_dom = [math.floor(float(df_levels.filter(in_block)["mean"].min()) * 20) / 20, math.ceil(float(df_levels.filter(in_block)["mean"].max()) * 20) / 20]
    equal_dom = [float(df_equal.filter(in_block)["lo"].min()) - 0.002, float(df_equal.filter(in_block)["hi"].max()) + 0.002]
    regret_dom = [0, float(df_regret.filter(in_block)["mean"].max()) * 1.05]
    panels_levels, panels_equal, panels_regret, panels_share = [], [], [], []
    for i, arch in enumerate(ARCH_LABEL):
        in_panel = in_block & (pl.col("arch") == arch)
        first = dict() if i == 0 else dict(labels=False, ticks=False)  # the y range of a row is shared and shown on its first panel only

        # the endpoint at both scorings of a run
        panel = alt.Chart(df_levels.filter(in_panel))
        y = alt.Y("mean:Q").scale(domain=level_dom).axis(**first).title(BENCHMARKS[benchmark] if i == 0 else None)
        panels_levels.append(alt.layer(
            panel.mark_line(strokeWidth=1.8).encode(x, y, series_color, scoring_dash),  # points apart, so the legend draws the dash
            panel.mark_point(filled=True, size=22, opacity=1).encode(x, y, series_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))

        # equal spend: half the labels held for selection against all of them trained on
        panel = alt.Chart(df_equal.filter(in_panel))
        y = alt.Y("difference:Q").scale(domain=equal_dom).axis(**first).title("selected at n minus last at 2n" if i == 0 else None)
        panels_equal.append(alt.layer(
            alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=equal_dom)),
            panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=equal_dom), alt.Y2("hi:Q"), series_color),
            panel.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x, y, series_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))

        # the nested selection budgets
        panel = alt.Chart(df_regret.filter(in_panel))
        y = alt.Y("mean:Q").scale(domain=regret_dom).axis(**first).title("selection-half AUROC lost" if i == 0 else None)
        panels_regret.append(alt.layer(
            panel.mark_line(strokeWidth=1.8).encode(x, y, series_color, budget_dash),
            panel.mark_point(filled=True, size=22, opacity=1).encode(x, y, series_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))

        # where the selected step lies
        panel = alt.Chart(df_share.filter(in_panel))
        y = alt.Y("median:Q").scale(domain=[0, 1]).axis(**first).title("selected step / total steps" if i == 0 else None)
        panels_share.append(alt.layer(
            panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=[0, 1]), alt.Y2("hi:Q"), series_color),
            panel.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x, y, series_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
    name = BENCHMARKS[benchmark].split(",")[0]
    rows += [
        alt.hconcat(*panels_levels, spacing=8).properties(title=alt.TitleParams(letters[0], subtitle=f"{name}: the endpoint of a run at its selected step and at its last step", **LETTER_SUB)),
        alt.hconcat(*panels_equal, spacing=8).properties(title=alt.TitleParams(letters[1], subtitle=f"{name}: equal spend, half the labels held for selection minus all of them trained on (whiskers 2 SE)", **LETTER_SUB)),
        alt.hconcat(*panels_regret, spacing=8).properties(title=alt.TitleParams(letters[2], subtitle=f"{name}: full-half AUROC lost had the step been picked on fewer selection rows", **LETTER_SUB)),
        alt.hconcat(*panels_share, spacing=8).properties(title=alt.TitleParams(letters[3], subtitle=f"{name}: where the selected step lies in the schedule (median, whiskers min to max)", **LETTER_SUB)),
    ]

chart = (
    alt.vconcat(*rows, spacing=22)
    .resolve_scale(strokeDash="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s9_selection_cost.svg")))
chart.save(str(Path(__file__).with_name("s9_selection_cost.png")), ppi=300)
