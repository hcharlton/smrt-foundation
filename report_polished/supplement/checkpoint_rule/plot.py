"""Supplement Fig S11: the pretraining checkpoint by a label-free rule against the probe's choice, ssl_58. Reads the loss
milestones and the val1 probe at every milestone and draws, per width in a 2 x 2 grid, the probe AUROC (colour, left axis)
and the training loss (grey, right axis) against the step, with the selected checkpoint (diamond), the last milestone
(circle) and the lowest-loss milestone (triangle) marked; the subtitle gives each rule's AUROC minus the selected one's."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
LOSS = ROOT / "data/02_analysis/ssl_loss_milestones.parquet"
PROBE = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]  # d1024 excluded, as in Fig S4
MARKS = {"selected checkpoint": "is_selected", "last milestone": "is_last", "lowest loss": "is_lowest_loss"}  # legend label: flag
PROBE_DOMAIN, LOSS_DOMAIN, STEP_DOMAIN = [0.64, 0.80], [0.70, 0.81], [1e4, 6e6]

df_milestones = (  # every ssl_58 milestone with its loss and its probe, the three rules flagged
    pl.scan_parquet(LOSS).filter((pl.col("family") == "ssl_58") & pl.col("arch").is_in(ARCHS)).select("arch", "step", "loss_mean")
    .join(pl.scan_parquet(PROBE).filter(pl.col("arch").is_in(ARCHS)).select("arch", "step", "probe_top1", "probe_auroc"),
          on=["arch", "step"], how="full", coalesce=True)
    .filter(pl.col("step") > 0)  # step 0 has no loss
    .sort("arch", "step")
    .with_columns(
        (pl.col("step") == pl.col("step").filter(pl.col("probe_top1") == pl.col("probe_top1").max()).first().over("arch")).alias("is_selected"),  # first argmax = the auto_best rule
        (pl.col("step") == pl.col("step").max().over("arch")).alias("is_last"),
        (pl.col("step") == pl.col("step").filter(pl.col("loss_mean") == pl.col("loss_mean").min()).first().over("arch")).alias("is_lowest_loss"),
        pl.col("arch").alias("series"),
    )
    .collect()
)
assert df_milestones.null_count().sum_horizontal().item() == 0, "a milestone without its probe row, or the reverse"
assert (df_milestones.filter(pl.col("is_selected")).select("arch", "step")
        .join(pl.read_parquet(RUNS).filter(pl.col("selected")).select("arch", "auto_best_step"), on="arch")
        .select((pl.col("step") == pl.col("auto_best_step")).all()).item()), "an argmax is not the recorded auto_best_step"
df_marks = pl.concat([df_milestones.filter(pl.col(flag)).with_columns(pl.lit(name).alias("mark")) for name, flag in MARKS.items()])

descent = (pl.col("loss_mean").first() - pl.col("loss_mean")) / (pl.col("loss_mean").first() - pl.col("loss_mean").min())  # share of the descent from the first milestone to the floor
late = pl.col("loss_mean").filter(pl.int_range(pl.len()) >= pl.len() - (pl.len() // 10).clip(1))  # the last tenth of the milestones
df_stats = (  # per width, what the log row quotes
    df_milestones.group_by("arch", maintain_order=True)
    .agg(
        pl.len().alias("n"),
        pl.col("step").filter(pl.col("is_selected")).first().alias("selected_step"),
        pl.col("probe_auroc").filter(pl.col("is_selected")).first().alias("selected_auroc"),
        pl.col("probe_top1").filter(pl.col("is_selected")).first().alias("selected_top1"),
        pl.col("step").filter(pl.col("is_last")).first().alias("last_step"),
        pl.col("probe_auroc").filter(pl.col("is_last")).first().alias("last_auroc"),
        pl.col("probe_top1").filter(pl.col("is_last")).first().alias("last_top1"),
        pl.col("step").filter(pl.col("is_lowest_loss")).first().alias("low_step"),
        pl.col("probe_auroc").filter(pl.col("is_lowest_loss")).first().alias("low_auroc"),
        pl.col("probe_top1").filter(pl.col("is_lowest_loss")).first().alias("low_top1"),
        pl.col("loss_mean").first().alias("loss_first"),
        pl.col("loss_mean").min().alias("loss_floor"),
        pl.col("step").filter(descent >= 0.95).first().alias("step_95"),
        pl.col("step").filter(descent >= 0.99).first().alias("step_99"),
        (late.max() - late.min()).alias("late_range"),  # the noise of a milestone's 10,000-step mean
    )
    .with_columns((pl.col("last_auroc") - pl.col("selected_auroc")).alias("last_minus_selected_auroc"),
                  (pl.col("last_top1") - pl.col("selected_top1")).alias("last_minus_selected_top1"),
                  (pl.col("low_auroc") - pl.col("selected_auroc")).alias("low_minus_selected_auroc"),
                  (pl.col("low_top1") - pl.col("selected_top1")).alias("low_minus_selected_top1"))
)

pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(300)
print(df_stats)
print(df_marks)

# ---- styling, cosmetic only
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
LOSS_COLOR, INK = "#8a8984", "#33302e"
MARK_SHAPE = {"selected checkpoint": "diamond", "last milestone": "circle", "lowest loss": "triangle-up"}
W, H = 230, 190
PANEL_SUB = dict(fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, symbolStrokeWidth=1.5, symbolSize=90)
series_scale = alt.Scale(domain=[*ARCHS, "training loss"], range=[*ARCH_COLOR.values(), LOSS_COLOR])  # one legend: the probe per encoder, the loss

panels = []
for i, arch in enumerate(ARCHS):  # a 2 x 2 grid: d128, d256 / d512, d768
    s = df_stats.row(by_predicate=pl.col("arch") == arch, named=True)
    col, row = i % 2, i // 2
    x = alt.X("step:Q").scale(type="log", domain=STEP_DOMAIN).axis(values=[1e4, 1e5, 1e6], format="~s").title("pretraining step" if row == 1 else None)
    y_probe = alt.Y("probe_auroc:Q", axis=alt.Axis(labels=col == 0, ticks=col == 0)).scale(domain=PROBE_DOMAIN).title("val1 probe AUROC" if col == 0 else None)
    y_loss = alt.Y("loss_mean:Q", axis=alt.Axis(orient="right", grid=False) if col == 1 else None).scale(domain=LOSS_DOMAIN).title("training loss at the milestone" if col == 1 else None)
    probe_layer = alt.layer(  # one y scale for the probe line and the marks
        alt.Chart(df_milestones.filter(pl.col("arch") == arch)).mark_line(strokeWidth=1.6).encode(x, y_probe, alt.Color("series:N").scale(series_scale).legend(title=None)),
        alt.Chart(df_marks.filter(pl.col("arch") == arch)).mark_point(filled=False, size=120, color=INK, strokeWidth=1.5).encode(
            x, y_probe, alt.Shape("mark:N").scale(domain=list(MARK_SHAPE), range=list(MARK_SHAPE.values())).legend(title=None)))
    loss_layer = alt.Chart(df_milestones.filter(pl.col("arch") == arch).with_columns(pl.lit("training loss").alias("series"))).mark_line(strokeWidth=1.2).encode(
        x, y_loss, alt.Color("series:N").scale(series_scale).legend(title=None))
    sub = f"vs selected: last {s['last_minus_selected_auroc']:+.3f}, lowest loss {s['low_minus_selected_auroc']:+.3f} AUROC"
    panels.append(alt.layer(loss_layer, probe_layer).resolve_scale(y="independent").properties(width=W, height=H, title=alt.TitleParams(arch, subtitle=sub, **PANEL_SUB)))

chart = (
    alt.vconcat(alt.hconcat(*panels[:2], spacing=14), alt.hconcat(*panels[2:], spacing=14), spacing=16)
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s11_checkpoint_rule.svg")))
chart.save(str(Path(__file__).with_name("s11_checkpoint_rule.png")), ppi=300)
