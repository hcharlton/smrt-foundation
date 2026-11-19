"""Supplement Fig S12b, the slide version of S12. Reads probe.parquet (the in-training probe of every pretraining run of the
five SSL objective families, written by collect.py in this folder) and draws, per run, the probe AUROC at its last evaluation
minus at its first, one point per run on a family axis, offset and coloured by width, hollow where the run ended at chance.
The sign says whether training on the objective helped or hurt the transfer probe; the size is not comparable between runs."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / "report/supplement/ssl_families/probe.parquet"
CHANCE = 0.55  # a run whose last probe AUROC is below this ended at chance
FAMILY_LABEL = {  # x axis, in this order
    "autoencoder": "in-place masked AE (kept)",
    "mae": "sparse-encoder MAE",
    "inputmask": "contrastive masked pred.",
    "simclr_augment": "SimCLR augmentation",
    "simclr_neighbour": "SimCLR neighbour",
}

df_runs = (
    pl.scan_parquet(PROBE)
    .filter(pl.col("step") > 0)
    .sort("run", "step")
    .group_by("family", "arch", "run")
    .agg(
        pl.col("step").first().alias("first_step"),
        pl.col("step").last().alias("last_step"),
        pl.col("probe_auroc").first().alias("first_probe"),
        pl.col("probe_auroc").last().alias("last_probe"))
    .with_columns(
        (pl.col("last_probe") - pl.col("first_probe")).alias("last_minus_first"),
        (pl.col("last_probe") < CHANCE).alias("ended_at_chance"),
        pl.col("family").replace_strict(FAMILY_LABEL).alias("objective"))
    .sort("family", "arch", "run")
    .collect()
)
assert (df_runs["first_step"] == 10_000).all()

df_untrained = (
    pl.scan_parquet(PROBE)
    .filter(pl.col("step") == 0)
    .select("arch", "run", "probe_top1", "probe_auroc")
    .sort("arch", "run")
    .collect()
)

pl.Config.set_tbl_rows(50)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_fmt_str_lengths(50)
print(df_runs)
print(df_runs.group_by("family").agg(
    pl.len().alias("runs"),
    (pl.col("last_minus_first") > 0).sum().alias("rose"),
    pl.col("ended_at_chance").sum().alias("at_chance"),
    pl.col("last_minus_first").median().alias("median_change")).sort("family"))
print(df_untrained)

# ---- styling, cosmetic only
WIDTH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
width = alt.Scale(domain=list(WIDTH_COLOR), range=list(WIDTH_COLOR.values()))

chart = alt.Chart(df_runs).mark_point(size=90, filled=True, strokeWidth=1.5).encode(
    alt.X("objective").sort(list(FAMILY_LABEL.values())).title(None).axis(labelAngle=0),
    alt.XOffset("arch"),
    alt.Y("last_minus_first").title("last probe - first probe (AUROC)"),
    alt.Stroke("arch").title("width").scale(width),
    fill=alt.condition(alt.datum.ended_at_chance, alt.value("white"), alt.Fill("arch").title("width").scale(width)),
).properties(
    width=720,
    height=320,
)

chart.save(str(Path(__file__).with_name("s12b_ssl_families_direction.svg")))
chart.save(str(Path(__file__).with_name("s12b_ssl_families_direction.png")), ppi=300)
