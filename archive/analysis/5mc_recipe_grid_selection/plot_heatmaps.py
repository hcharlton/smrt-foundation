"""Recipe grid at n = 5k as heatmaps: head LR (x) by encoder LR (y), one small
heatmap per (blocks trained, warmup) column and architecture row, SSL init.
Three figures: the val2 level at the selected checkpoint, the level minus the
frozen-SSL 5k reference (diverging, zero = frozen), and the trajectory
amplitude (mean |dAUROC| per eval interval; frozen is 0.005-0.006).
Reads selection.csv written by plot.py in this folder.

  python analysis/5mc_recipe_grid_selection/plot_heatmaps.py
"""

from pathlib import Path

import altair as alt
import polars as pl

OUT = Path(__file__).resolve().parent
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
LR_LABEL = {3e-5: "3e-5", 1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3", 3e-3: "3e-3"}
LR_ORDER = list(LR_LABEL.values())

cells = (
    pl.read_csv(OUT / "selection.csv")
    .with_columns(
        pl.col("head_lr").replace_strict(LR_LABEL, return_dtype=pl.Utf8).alias("head"),
        pl.col("encoder_lr").replace_strict(LR_LABEL, return_dtype=pl.Utf8).alias("enc"),
        pl.format("top {} / warmup {}", pl.col("top_blocks").cast(pl.Utf8).str.replace("99", "all"), pl.col("pct_start")).alias("panel"),
    )
)
PANELS = [f"top {t} / warmup {w}" for t in ["1", "2", "3", "all"] for w in ["0.1", "0.3"]]


def heatmap(metric, title, color, fmt, fname):
    charts = []
    for arch in ARCHS:
        row = []
        for panel in PANELS:
            d = cells.filter((pl.col("arch") == arch) & (pl.col("panel") == panel))
            base = alt.Chart(d).encode(
                alt.X("head:O").sort(LR_ORDER).title("head LR" if arch == ARCHS[-1] else None).axis(labels=arch == ARCHS[-1], ticks=False, labelAngle=-40),
                alt.Y("enc:O").sort(LR_ORDER[::-1]).title("encoder LR" if panel == PANELS[0] else None).axis(labels=panel == PANELS[0], ticks=False))
            rect = base.mark_rect().encode(alt.Color(f"{metric}:Q").scale(**color).title(title))
            text = base.mark_text(fontSize=7).encode(alt.Text(f"{metric}:Q", format=fmt),
                                                      color=alt.value("#0b0b0b"))
            row.append(alt.layer(rect, text).properties(width=95, height=95, title=alt.TitleParams(
                panel if arch == ARCHS[0] else "", fontSize=10, fontWeight="normal")))
        charts.append(alt.hconcat(*row, spacing=4).properties(title=alt.TitleParams(arch, anchor="start", fontSize=11)))
    chart = (alt.vconcat(*charts, spacing=10).resolve_scale(color="shared")
             .properties(title=alt.TitleParams(f"Recipe grid, n = 5k, SSL init: {title}", fontSize=12))
             .configure_axis(labelFontSize=9, titleFontSize=10).configure_view(strokeWidth=0))
    chart.save(str(OUT / f"{fname}.svg")); chart.save(str(OUT / f"{fname}.png"), ppi=170)
    print("wrote", fname)


heatmap("val_auroc_at_sel", "val2 AUROC at selected checkpoint", dict(scheme="blues"), ".3f", "heatmap_level")
heatmap("vs_frozen", "level minus frozen SSL (same arch)", dict(scheme="redblue", domainMid=0), "+.3f", "heatmap_vs_frozen")
heatmap("amp", "mean |dAUROC| per eval interval", dict(scheme="orangered", domain=[0, 0.03], clamp=True), ".3f", "heatmap_amp")
