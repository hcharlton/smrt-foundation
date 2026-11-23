"""Supplement Fig S4: the pretrained representation against the pretraining step and against width. Reads ssl_runs (the oracle
milestone per width), ssl_probe_curves (the in-training linear probe at every 10,000-step milestone: 500k CpG training windows,
scored on val1) and the 5mC IPD floor anchor, and draws (a) the probe AUROC along pretraining, one line per encoder, the oracle
milestone a diamond; (b) the probe at that milestone against width beside the same probe on the untrained encoder (step 0)."""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
SSL_RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
SSL_CURVES = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]  # all of val3, for scale
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
WIDTH_TICKS = [128, 256, 512, 768]

df_curves = (  # panel a: the probe at every milestone of the four encoders
    pl.scan_parquet(SSL_CURVES).filter(pl.col("arch").is_in(ARCHS))
    .select("arch", "step", "probe_top1", "probe_auroc").sort("arch", "step").collect())
df_milestones = (  # per width: milestones probed, the last one, and the best probe AUROC at any of them
    df_curves.group_by("arch")
    .agg(pl.len().alias("n"), pl.col("step").max().alias("max_step"), pl.col("probe_auroc").max().alias("best_auroc_any_step"))
    .sort("arch"))
df_probe = (  # panel b: the oracle milestone (first maximum of probe top-1, from ssl_runs) and the untrained encoder, per width
    pl.concat([
        pl.read_parquet(SSL_RUNS).filter(pl.col("selected") & pl.col("arch").is_in(ARCHS))
        .select("arch", pl.lit("pretrained").alias("series"), pl.col("auto_best_step").cast(pl.Int64).alias("step"),
                pl.col("auto_best_top1").alias("top1"), pl.col("auto_best_auroc").alias("auroc"))
        .join(df_milestones.select("arch", "max_step", "best_auroc_any_step"), on="arch"),
        df_curves.filter(pl.col("step") == 0)
        .select("arch", pl.lit("random init").alias("series"), pl.col("step").cast(pl.Int64), pl.col("probe_top1").alias("top1"), pl.col("probe_auroc").alias("auroc"))
        .join(df_milestones.select("arch", "max_step"), on="arch")
        .with_columns(pl.lit(None, dtype=pl.Float64).alias("best_auroc_any_step")),
    ])
    .with_columns(pl.col("arch").str.extract(r"d(\d+)_").cast(pl.Int64).alias("d_model"))
    .select("arch", "d_model", "series", "step", "top1", "auroc", "max_step", "best_auroc_any_step")
    .sort("series", "d_model")
)
assert df_probe.height == 8, "one oracle milestone and one step-0 probe per width"
y_dom = [round(FLOOR - 0.02, 2), math.ceil(float(df_curves["probe_auroc"].max()) * 50) / 50]

pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_width_chars(200)
print(df_probe)
print(df_milestones)
print("IPD floor AUROC (all of val3):", FLOOR)

# ---- styling, cosmetic only
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
PROBE_COLORS = {"pretrained": "#eb6834", "random init": "#8a8984"}
RULE = "#9c9c9c"
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, titleFontSize=11)

# (a) the probe along pretraining, the oracle milestone a diamond
arch_color = alt.Color("arch:N").scale(domain=ARCHS, range=list(ARCH_COLOR.values())).title("encoder")
panel_a = alt.layer(
    alt.Chart(df_curves).mark_line(strokeWidth=1.4).encode(
        alt.X("step:Q").axis(format="~s").title("pretraining step"), alt.Y("probe_auroc:Q").scale(zero=False).title("val1 linear-probe AUROC"), arch_color),
    alt.Chart(df_probe.filter(pl.col("series") == "pretrained")).mark_point(shape="diamond", size=110, filled=True).encode(
        alt.X("step:Q"), alt.Y("auroc:Q"), arch_color),
).properties(width=420, height=230, title=alt.TitleParams("probe along pretraining; diamond = oracle milestone", **PANEL))

# (b) the oracle milestone against width, beside the untrained encoder; the IPD floor for scale
x_width = alt.X("d_model:Q").scale(type="log").axis(values=WIDTH_TICKS, format="d", labelAngle=0, labelOverlap=False).title("model width (d_model)")
panel_b = alt.layer(
    alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("y:Q").scale(domain=y_dom)),
    alt.Chart(df_probe).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        x_width, alt.Y("auroc:Q").scale(domain=y_dom).title("val1 linear-probe AUROC"),
        alt.Color("series:N").scale(domain=list(PROBE_COLORS), range=list(PROBE_COLORS.values())).title(None)),
).properties(width=230, height=230, title=alt.TitleParams("oracle milestone vs random init", **PANEL))

chart = (
    alt.hconcat(panel_a.properties(title=alt.TitleParams("a", **LETTER)), panel_b.properties(title=alt.TitleParams("b", **LETTER)), spacing=40)
    .resolve_scale(color="independent")
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s4_pretraining_probe.svg")))
chart.save(str(Path(__file__).with_name("s4_pretraining_probe.png")), ppi=300)
