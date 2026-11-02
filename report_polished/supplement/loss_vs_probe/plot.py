"""Supplement Fig S10: would the training loss have selected the pretraining checkpoint the probe selected? Reads the loss
milestones (mean masked-reconstruction loss over the 10,000 steps ending at each) and the probe at every milestone, ssl_58
(val1 reprobe, earlier windows) and ssl_64 (in-training probe, corrected windows), and draws per width loss against probe
top-1 with the argmax (diamond, the selected checkpoint) and the last milestone (open circle), then the same as ranks."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
LOSS = ROOT / "data/02_analysis/ssl_loss_milestones.parquet"
PROBE_58 = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
RUNS_58 = ROOT / "data/02_analysis/ssl_runs.parquet"
PROBE_64 = ROOT / "data/02_analysis/ssl64_probe_curves.parquet"
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]  # d1024 excluded
FAMILIES = {"ssl_58": "ssl_58, the report's encoders (probe on the earlier windows)",
            "ssl_64": "ssl_64, the corrected corpus (probe on the corrected windows)"}
LETTERS = {"ssl_58": ("a", "b"), "ssl_64": ("c", "d")}

df_milestones = (  # every milestone with its loss and its probe, ranked within (family, width)
    pl.scan_parquet(LOSS).filter(pl.col("arch").is_in(ARCHS)).select("family", "arch", "step", "loss_mean")
    .join(pl.concat([pl.scan_parquet(PROBE_58).select("arch", "step", "probe_top1", "probe_auroc").with_columns(pl.lit("ssl_58").alias("family")),
                     pl.scan_parquet(PROBE_64).select("arch", "step", "probe_top1", "probe_auroc").with_columns(pl.lit("ssl_64").alias("family"))])
          .filter(pl.col("arch").is_in(ARCHS)), on=["family", "arch", "step"], how="full", coalesce=True)
    .filter(pl.col("step") > 0)  # step 0 has no loss
    .sort("family", "arch", "step")
    .with_columns(
        pl.col("loss_mean").rank("average").over("family", "arch").alias("loss_rank"),  # 1 = lowest loss
        pl.col("probe_top1").rank("average", descending=True).over("family", "arch").alias("probe_rank"),  # 1 = highest probe
        (pl.col("step") == pl.col("step").filter(pl.col("probe_top1") == pl.col("probe_top1").max()).first().over("family", "arch")).alias("is_argmax"),  # first argmax = the auto_best rule
        (pl.col("step") == pl.col("step").max().over("family", "arch")).alias("is_last"),
    )
    .collect()
)
assert df_milestones.null_count().sum_horizontal().item() == 0, "a milestone without its probe row, or the reverse"
assert (df_milestones.filter((pl.col("family") == "ssl_58") & pl.col("is_argmax")).select("arch", "step")
        .join(pl.read_parquet(RUNS_58).filter(pl.col("selected")).select("arch", "auto_best_step"), on="arch")
        .select((pl.col("step") == pl.col("auto_best_step")).all()).item()), "an ssl_58 argmax is not the recorded auto_best_step"

late = pl.col("loss_mean").filter(pl.int_range(pl.len()) >= pl.len() - (pl.len() // 10).clip(1))  # the last tenth of the milestones
df_stats = (  # per family and width, what the log row quotes
    df_milestones.group_by("family", "arch", maintain_order=True)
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
    .join(df_milestones.filter(pl.col("family") == "ssl_58").group_by("arch").agg(pl.col("step").max().alias("budget")), on="arch")  # ssl_64's budget per width = ssl_58's last milestone
    .sort("family", "arch")
)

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

rows = []
for family, label in FAMILIES.items():
    y_dom = [float(df_milestones.filter(pl.col("family") == family)["probe_top1"].min()) - 0.005,
             float(df_milestones.filter(pl.col("family") == family)["probe_top1"].max()) + 0.005]
    probe_title = "probe top-1 (earlier windows)" if family == "ssl_58" else "probe top-1 (corrected windows)"
    panels_loss, panels_rank = [], []
    for i, arch in enumerate(ARCHS):
        base = alt.Chart(df_milestones.filter((pl.col("family") == family) & (pl.col("arch") == arch)))
        s = df_stats.row(by_predicate=(pl.col("family") == family) & (pl.col("arch") == arch), named=True)
        # loss against probe, the milestones joined in step order
        x = alt.X("loss_mean:Q").scale(zero=False).title("training loss at the milestone")
        y = alt.Y("probe_top1:Q").scale(domain=y_dom).title(probe_title if i == 0 else None)
        progress = f" (to {s['last_step'] / 1e6:.2f}M of {s['budget'] / 1e6:.2f}M steps)" if s["last_step"] < s["budget"] else ""  # a run still training
        panels_loss.append(alt.layer(
            base.mark_line(strokeWidth=0.6, opacity=0.5, color=ARCH_COLOR[arch]).encode(x, y, alt.Order("step:Q")),
            base.mark_point(filled=True, size=14, opacity=0.7, color=ARCH_COLOR[arch]).encode(x, y),
            base.transform_filter(alt.datum.is_argmax == True).mark_point(shape="diamond", filled=True, size=130, color=ARCH_COLOR[arch], stroke=INK, strokeWidth=1).encode(x, y),  # noqa: E712
            base.transform_filter(alt.datum.is_last == True).mark_point(filled=False, size=130, color=INK, strokeWidth=1.5).encode(x, y),  # noqa: E712
        ).properties(width=W, height=H, title=alt.TitleParams(
            arch + progress, subtitle=f"argmax {s['argmax_step'] / 1e6:.2f}M, last {s['last_step'] / 1e6:.2f}M", **PANEL_SUB)))
        # the same milestones as ranks against the identity; no path, 500 milestones in step order is a hairball
        x = alt.X("loss_rank:Q").scale(zero=False).title("rank by loss (1 = lowest)")
        y = alt.Y("probe_rank:Q").scale(zero=False).title("rank by probe top-1 (1 = highest)" if i == 0 else None)
        panels_rank.append(alt.layer(
            alt.Chart(pl.DataFrame({"r": [1, s["n"]]})).mark_line(strokeDash=[4, 4], color=GREY).encode(alt.X("r:Q"), alt.Y("r:Q")),
            base.mark_point(filled=True, size=14, opacity=0.7, color=ARCH_COLOR[arch]).encode(x, y),
            base.transform_filter(alt.datum.is_argmax == True).mark_point(shape="diamond", filled=True, size=130, color=ARCH_COLOR[arch], stroke=INK, strokeWidth=1).encode(x, y),  # noqa: E712
            base.transform_filter(alt.datum.is_last == True).mark_point(filled=False, size=130, color=INK, strokeWidth=1.5).encode(x, y),  # noqa: E712
        ).properties(width=W, height=H, title=alt.TitleParams(arch, subtitle=f"rank correlation {-s['r_top1']:+.2f}", **PANEL_SUB)))
    rows.append(alt.hconcat(*panels_loss, spacing=18).properties(title=alt.TitleParams(LETTERS[family][0], subtitle=(
        f"{label}: loss against probe per milestone; diamond = probe argmax (the selected checkpoint), open circle = last milestone"), **LETTER_SUB)))
    rows.append(alt.hconcat(*panels_rank, spacing=18).properties(title=alt.TitleParams(LETTERS[family][1], subtitle=f"{label}: the same milestones as ranks", **LETTER_SUB)))

chart = (
    alt.vconcat(*rows, spacing=26)
    .configure_axis(**AXIS)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s10_loss_vs_probe.svg")))
chart.save(str(Path(__file__).with_name("s10_loss_vs_probe.png")), ppi=300)
