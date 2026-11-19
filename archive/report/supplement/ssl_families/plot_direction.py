"""Supplement Fig S12b, the slide version of S12: for every pretraining run of the five SSL objective families, the
in-training probe AUROC at the run's last evaluation minus at its first (10,000 steps). One point per run, x = objective
family, offset and coloured by width; a hollow point ended at chance (last AUROC below CHANCE). The sign says whether
training on the objective helped or hurt the transfer probe; the size is not comparable between runs (budgets differ
thirty-fold). AUROC rather than the top-1 of S12: top-1 at a 0.5 threshold moves with the probe head's calibration (the
untrained encoders printed below differ by up to 0.06 in top-1 and 0.003 in AUROC at one width). Methodology 2026-10-14.
Source: probe.parquet beside this script, written by collect.py in this folder.

  python report/supplement/ssl_families/plot_direction.py
"""

from pathlib import Path

import altair as alt
import polars as pl

data_path = Path(__file__).with_name("probe.parquet")

CHANCE = 0.55  # a run whose last probe AUROC is below this ended at chance
FAMILY_LABEL = {  # x axis, in this order
    "autoencoder": "in-place masked AE (kept)",
    "mae": "sparse-encoder MAE",
    "inputmask": "contrastive masked pred.",
    "simclr_augment": "SimCLR augmentation",
    "simclr_neighbour": "SimCLR neighbour",
}
WIDTH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}

df_runs = (
    pl.scan_parquet(data_path)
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
    pl.scan_parquet(data_path)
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
