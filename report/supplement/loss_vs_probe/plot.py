"""Supplement Fig S10: would the training loss have named the pretraining milestone the probe names? Reads the loss milestones
(mean masked-reconstruction loss over the 10,000 steps ending at each), the in-training probe at every milestone and ssl_runs
(the oracle step), and draws per width loss against probe top-1 with the probe's first maximum (diamond, the oracle milestone)
and the last milestone (open circle), then the same milestones as ranks against the identity."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
LOSS = ROOT / "data/02_analysis/ssl_loss_milestones.parquet"
PROBE = ROOT / "data/02_analysis/ssl64_probe_curves.parquet"
RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]

df_milestones = (  # every milestone with its loss and its probe, ranked within a width
    pl.scan_parquet(LOSS).select("arch", "step", "loss_mean")
    .join(pl.scan_parquet(PROBE).select("arch", "step", "probe_top1", "probe_auroc"), on=["arch", "step"], how="full", coalesce=True)
    .filter(pl.col("arch").is_in(ARCHS) & (pl.col("step") > 0))  # step 0 has no loss
    .sort("arch", "step")
    .with_columns(
        pl.col("loss_mean").rank("average").over("arch").alias("loss_rank"),  # 1 = lowest loss
        pl.col("probe_top1").rank("average", descending=True).over("arch").alias("probe_rank"),  # 1 = highest probe
        (pl.col("step") == pl.col("step").filter(pl.col("probe_top1") == pl.col("probe_top1").max()).first().over("arch")).alias("is_argmax"),  # first maximum = the oracle rule
        (pl.col("step") == pl.col("step").max().over("arch")).alias("is_last"),
    )
    .collect()
)
assert df_milestones.null_count().sum_horizontal().item() == 0, "a milestone without its probe row, or the reverse"
assert (df_milestones.filter(pl.col("is_argmax")).select("arch", "step")
        .join(pl.read_parquet(RUNS).filter(pl.col("selected")).select("arch", "auto_best_step"), on="arch")
        .select((pl.col("step") == pl.col("auto_best_step")).all()).item()), "a first maximum is not the recorded oracle step"

late = pl.col("loss_mean").filter(pl.int_range(pl.len()) >= pl.len() - (pl.len() // 10).clip(1))  # the last tenth of the milestones
df_stats = (  # per width, what a caption quotes
    df_milestones.group_by("arch", maintain_order=True)
    .agg(
        pl.len().alias("n"),
        pl.corr(pl.col("loss_mean").rank("average"), pl.col("probe_top1").rank("average")).alias("r_top1"),  # Spearman; negative = lower loss with higher probe
        pl.corr(pl.col("loss_mean").rank("average"), pl.col("probe_auroc").rank("average")).alias("r_auroc"),
        pl.col("step").filter(pl.col("is_argmax")).first().alias("argmax_step"),
        pl.col("probe_top1").filter(pl.col("is_argmax")).first().alias("argmax_top1"),
        pl.col("probe_auroc").filter(pl.col("is_argmax")).first().alias("argmax_auroc"),
        pl.col("step").filter(pl.col("is_last")).first().alias("last_step"),
        pl.col("probe_top1").filter(pl.col("is_last")).first().alias("last_top1"),
        pl.col("probe_auroc").filter(pl.col("is_last")).first().alias("last_auroc"),
        pl.col("step").filter(pl.col("loss_mean") == pl.col("loss_mean").min()).first().alias("low_step"),
        pl.col("probe_top1").filter(pl.col("loss_mean") == pl.col("loss_mean").min()).first().alias("low_top1"),
        pl.col("probe_auroc").filter(pl.col("loss_mean") == pl.col("loss_mean").min()).first().alias("low_auroc"),
        (pl.col("loss_mean").max() - pl.col("loss_mean").min()).alias("loss_range"),
        (late.max() - late.min()).alias("late_loss_range"),
    )
    .with_columns((pl.col("last_top1") - pl.col("argmax_top1")).alias("last_minus_argmax_top1"),
                  (pl.col("last_auroc") - pl.col("argmax_auroc")).alias("last_minus_argmax_auroc"))
    .sort("arch")
)
y_dom = [float(df_milestones["probe_top1"].min()) - 0.005, float(df_milestones["probe_top1"].max()) + 0.005]

pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(300)
print(df_stats)

# ---- styling, cosmetic only
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
GREY, INK = "#9c9c9c", "#33302e"
W, H = 180, 150
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=10, subtitleColor=INK)
PANEL_SUB = dict(fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")

panels_loss, panels_rank = [], []
for i, arch in enumerate(ARCHS):
    base = alt.Chart(df_milestones.filter(pl.col("arch") == arch))
    s = df_stats.row(by_predicate=pl.col("arch") == arch, named=True)
    # (a) loss against probe, the milestones joined in step order
    x = alt.X("loss_mean:Q").scale(zero=False).title("training loss at the milestone")
    y = alt.Y("probe_top1:Q").scale(domain=y_dom).title("probe top-1" if i == 0 else None)
    panels_loss.append(alt.layer(
        base.mark_line(strokeWidth=0.6, opacity=0.5, color=ARCH_COLOR[arch]).encode(x, y, alt.Order("step:Q")),
        base.mark_point(filled=True, size=14, opacity=0.7, color=ARCH_COLOR[arch]).encode(x, y),
        base.transform_filter(alt.datum.is_argmax == True).mark_point(shape="diamond", filled=True, size=130, color=ARCH_COLOR[arch], stroke=INK, strokeWidth=1).encode(x, y),  # noqa: E712
        base.transform_filter(alt.datum.is_last == True).mark_point(filled=False, size=130, color=INK, strokeWidth=1.5).encode(x, y),  # noqa: E712
    ).properties(width=W, height=H, title=alt.TitleParams(
        arch, subtitle=f"first maximum {s['argmax_step'] / 1e6:.2f}M, last {s['last_step'] / 1e6:.2f}M", **PANEL_SUB)))
    # (b) the same milestones as ranks against the identity; no path, 500 milestones in step order is a hairball
    x = alt.X("loss_rank:Q").scale(zero=False).title("rank by loss (1 = lowest)")
    y = alt.Y("probe_rank:Q").scale(zero=False).title("rank by probe top-1 (1 = highest)" if i == 0 else None)
    panels_rank.append(alt.layer(
        alt.Chart(pl.DataFrame({"r": [1, s["n"]]})).mark_line(strokeDash=[4, 4], color=GREY).encode(alt.X("r:Q"), alt.Y("r:Q")),
        base.mark_point(filled=True, size=14, opacity=0.7, color=ARCH_COLOR[arch]).encode(x, y),
        base.transform_filter(alt.datum.is_argmax == True).mark_point(shape="diamond", filled=True, size=130, color=ARCH_COLOR[arch], stroke=INK, strokeWidth=1).encode(x, y),  # noqa: E712
        base.transform_filter(alt.datum.is_last == True).mark_point(filled=False, size=130, color=INK, strokeWidth=1.5).encode(x, y),  # noqa: E712
    ).properties(width=W, height=H, title=alt.TitleParams(arch, subtitle=f"rank correlation {-s['r_top1']:+.2f}", **PANEL_SUB)))
row_a = alt.hconcat(*panels_loss, spacing=18).properties(title=alt.TitleParams(
    "a", subtitle="loss against probe per milestone; diamond = first maximum of the probe (the oracle milestone), open circle = last milestone", **LETTER_SUB))
row_b = alt.hconcat(*panels_rank, spacing=18).properties(title=alt.TitleParams("b", subtitle="the same milestones as ranks", **LETTER_SUB))

chart = (
    alt.vconcat(row_a, row_b, spacing=26)
    .configure_axis(**AXIS)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s10_loss_vs_probe.svg")))
chart.save(str(Path(__file__).with_name("s10_loss_vs_probe.png")), ppi=300)
