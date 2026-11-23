"""Supplement Fig S11: the pretraining milestone chosen on the run's own labels against two rules that spend none. Reads
ft_results and ft_probe. (a, b) the endpoint of the budgeted choice (a logistic probe over 16 milestones, fitted and scored on
the label budget) minus that of the last milestone and of the oracle milestone, paired per label partition, one line per
width, whiskers 2 SE; (c) which milestone the probe chose, as a share of the last step (mean, whiskers min to max)."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
PROBE = ROOT / "data/02_analysis/ft_probe.parquet"
EXPERIMENTS = {"cpg_finetune": "5mC, fine-tuned (AUROC)", "cpg_frozen": "5mC, frozen (AUROC)",  # experiment -> panel, with the endpoint's metric
               "m6a_finetune": "m6A, fine-tuned (AUPRC)", "m6a_frozen": "m6A, frozen (AUPRC)"}
REFERENCES = {"ssl_last": "budgeted minus last milestone", "ssl_oracle": "budgeted minus oracle milestone"}  # init -> rows a and b
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
BENCHMARKS = {"cpg": "5mC labels", "m6a": "m6A labels"}

df_rule = (  # rows a and b: per experiment, reference rule, width and rung, the paired difference over the label partitions
    pl.scan_parquet(RESULTS).filter((pl.col("rule") == "selected") & pl.col("experiment").is_in(list(EXPERIMENTS)) & (pl.col("init") != "random"))
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by("experiment", "arch", "rung", "labels_spent", "partition")
    .agg(*[(pl.col("score").filter(pl.col("init") == "ssl").first() - pl.col("score").filter(pl.col("init") == reference).first()).alias(reference)
           for reference in REFERENCES])
    .unpivot(on=list(REFERENCES), index=["experiment", "arch", "rung", "labels_spent", "partition"], variable_name="reference", value_name="difference")
    .group_by("experiment", "reference", "arch", "rung", "labels_spent")
    .agg(pl.col("difference").mean().alias("mean"), (pl.col("difference").std() / pl.len().sqrt()).alias("se"),
         (pl.col("difference") > 0).sum().alias("positive"), pl.col("difference").count().alias("pairs"))
    .with_columns((pl.col("mean") - 2 * pl.col("se")).alias("lo"), (pl.col("mean") + 2 * pl.col("se")).alias("hi"))
    .sort("experiment", "reference", "arch", "labels_spent")
    .collect()
)
assert df_rule.height == 4 * 2 * 4 * 13 and df_rule["pairs"].sum() == 2 * 2 * (820 + 816), "a pair of the two reference rules is missing"
df_chosen = (  # row c: the milestone the probe chose per run, as a share of the width's last step; one probe per label partition
    pl.scan_parquet(PROBE).filter(pl.col("experiment").is_in(["cpg_finetune", "m6a_finetune"]))
    .with_columns((pl.col("step") / pl.col("step").max().over("arch")).alias("share"))
    .filter(pl.col("chosen"))
    .group_by("benchmark", "arch", "rung", "labels_spent")
    .agg(pl.col("share").mean().alias("mean"), pl.col("share").min().alias("lo"), pl.col("share").max().alias("hi"),
         (pl.col("share") == 1).mean().alias("chose_last"), pl.len().alias("runs"))
    .sort("benchmark", "arch", "labels_spent")
    .collect()
)
assert df_chosen["runs"].sum() == 820 + 816, "a run without its chosen milestone"
df_same = (  # the fine-tuned and the frozen run of a partition probe the same rows, so they must choose the same milestone
    pl.scan_parquet(PROBE).filter(pl.col("chosen") & pl.col("experiment").is_in(list(EXPERIMENTS)))
    .group_by("benchmark", "arch", "partition").agg(pl.col("step").n_unique().alias("milestones"), pl.len().alias("runs"))
    .group_by("benchmark").agg((pl.col("milestones") == 1).sum().alias("same_milestone"), pl.len().alias("partitions_x_widths"), pl.col("runs").sum())
    .sort("benchmark")
    .collect()
)
assert (df_same["same_milestone"] == df_same["partitions_x_widths"]).all(), "the two recipes of a partition chose different milestones"
df_top = (  # the three milestones chosen most often per benchmark and width
    pl.scan_parquet(PROBE).filter(pl.col("chosen") & pl.col("experiment").is_in(["cpg_finetune", "m6a_finetune"]))
    .group_by("benchmark", "arch", "step").agg(pl.len().alias("runs"))
    .with_columns((pl.col("runs") / pl.col("runs").sum().over("benchmark", "arch")).alias("share_of_runs"))
    .sort("benchmark", "arch", "runs", descending=[False, False, True])
    .group_by("benchmark", "arch", maintain_order=True).head(3)
    .collect()
)
rule_dom = [float(df_rule["lo"].min()) - 0.002, float(df_rule["hi"].max()) + 0.002]  # one range for rows a and b

pl.Config.set_tbl_rows(110)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
print(df_rule.pivot(on="rung", index=["experiment", "reference", "arch"], values="mean"))
print(df_rule.group_by("experiment", "reference").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("mean") > 0).sum().alias("cells_positive"),
                                                    pl.len().alias("cells"), pl.col("mean").abs().max().alias("largest_cell_mean")).sort("experiment", "reference"))
print(df_chosen.pivot(on="rung", index=["benchmark", "arch"], values="mean"))
print(df_same)
print(df_top)

# ---- styling, cosmetic only
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
BENCHMARK_COLOR = {"5mC labels": "#33302e", "m6A labels": "#2a9d8f"}
RULE = "#9c9c9c"
PANEL_W, PANEL_H = 200, 160
TICKS = [1_000, 10_000, 100_000, 1_000_000]
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=11, subtitleColor="#33302e")
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)

x = alt.X("labels_spent:Q").scale(type="log").axis(values=TICKS, format="~s").title("labels spent")
arch_color = alt.Color("arch:N").scale(domain=list(ARCH_COLOR), range=list(ARCH_COLOR.values())).title("architecture")

# (a, b) the budgeted choice against each reference rule, one panel per experiment
rows = []
for letter, reference in zip("ab", REFERENCES):
    panels = []
    for i, experiment in enumerate(EXPERIMENTS):
        y = alt.Y("mean:Q").scale(domain=rule_dom).title("difference at the endpoint")
        if i > 0:
            y = y.axis(labels=False, ticks=False).title(None)
        panel = alt.Chart(df_rule.filter((pl.col("reference") == reference) & (pl.col("experiment") == experiment)))
        panels.append(alt.layer(
            alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=rule_dom)),
            panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=rule_dom), alt.Y2("hi:Q"), arch_color),
            panel.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=24)).encode(x, y, arch_color),
        ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(EXPERIMENTS[experiment], **PANEL)))
    rows.append(alt.hconcat(*panels, spacing=8).properties(title=alt.TitleParams(letter, subtitle=REFERENCES[reference] + ", paired per partition (whiskers 2 SE)", **LETTER_SUB)))

# (c) which milestone the probe chose, one panel per width
panels_c = []
for i, arch in enumerate(ARCH_LABEL):
    y = alt.Y("mean:Q").scale(domain=[0, 1]).title("chosen step / last step")
    if i > 0:
        y = y.axis(labels=False, ticks=False).title(None)
    panel = alt.Chart(df_chosen.filter(pl.col("arch") == arch).with_columns(pl.col("benchmark").replace_strict(BENCHMARKS).alias("probe")))
    probe_color = alt.Color("probe:N").scale(domain=list(BENCHMARK_COLOR), range=list(BENCHMARK_COLOR.values())).title("probe fitted on")
    panels_c.append(alt.layer(
        panel.mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=[0, 1]), alt.Y2("hi:Q"), probe_color),
        panel.mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=24)).encode(x, y, probe_color),
    ).properties(width=PANEL_W, height=PANEL_H, title=alt.TitleParams(ARCH_LABEL[arch], **PANEL)))
rows.append(alt.hconcat(*panels_c, spacing=8).properties(title=alt.TitleParams("c", subtitle="the milestone the budgeted probe chose (mean over runs, whiskers min to max)", **LETTER_SUB)))

chart = (
    alt.vconcat(*rows, spacing=24)
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s11_checkpoint_rule.svg")))
chart.save(str(Path(__file__).with_name("s11_checkpoint_rule.png")), ppi=300)
