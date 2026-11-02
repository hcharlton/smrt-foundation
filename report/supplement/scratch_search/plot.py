"""Supplement Fig S13: the from-scratch baseline at its own best recipe against the baseline as reported, 5mC val3 AUROC at
1k / 5k / 10k. One point per (width, size, replicate): x the manuscript recipe (finetune_stable_joint_cpgv3, random init), y the
winner of the recipe search in that cell (finetune_scratch_tuned_cpgv3, same chunk and seed), dashed identity. Points on the
line mean the search changed nothing, so every paired lift in the main figures stands. Printed: the lifts against both baselines."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
SIZES = [1000, 5000, 10000]
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
SERIES = {  # (experiment, init_name) -> series, as in the main figures, plus the tuned baseline
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint_cpgv3", "random"): "from scratch",
    ("finetune_scratch_tuned_cpgv3", "random"): "tuned from scratch",
}
REPS = {1000: 5, 5000: 5, 10000: 3}

df_runs = (  # the four series' val3 AUROC per (width, size, replicate), one row per replicate
    pl.scan_parquet(METRICS)
    .filter(pl.col("size").is_in(SIZES))
    .join(pl.LazyFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()]),
          on=["experiment", "init_name"])
    .select("arch", "size", "rep", "series", "test_auroc")
    .collect()
    .pivot(on="series", index=["arch", "size", "rep"], values="test_auroc")
    .with_columns((pl.col("tuned from scratch") - pl.col("from scratch")).alias("tuned_minus_manuscript"),
                  pl.col("arch").replace_strict(ARCH_LABEL).alias("width"))
    .sort("arch", "size", "rep")
)
assert df_runs.height == 4 * sum(REPS.values()) and df_runs.null_count().sum_horizontal().item() == 0, df_runs.height

df_cells = (  # the tuned baseline against the reported one per cell
    df_runs.group_by("arch", "size")
    .agg(pl.col("from scratch").mean().alias("manuscript"), pl.col("tuned from scratch").mean().alias("tuned"),
         pl.col("tuned_minus_manuscript").mean().alias("tuned_minus_manuscript"),
         (pl.col("tuned_minus_manuscript") > 0).sum().alias("tuned_above"), pl.len().alias("pairs"))
    .sort("arch", "size")
)

df_lifts = (  # the paired lifts of the two pretrained series against each baseline: the numbers the text quotes
    pl.concat([df_runs.select("arch", "size", pl.lit(series).alias("series"), pl.lit(baseline).alias("baseline"),
                              (pl.col(series) - pl.col(scratch)).alias("lift"))
               for series in ["frozen SSL", "SSL fine-tuned"]
               for baseline, scratch in {"manuscript": "from scratch", "tuned": "tuned from scratch"}.items()])
    .group_by("series", "baseline", "arch", "size")
    .agg(pl.col("lift").mean().alias("mean_lift"), (pl.col("lift") > 0).sum().alias("positive"), pl.len().alias("pairs"))
    .sort("series", "baseline", "arch", "size")
)

pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(200)
print(df_cells)
print(df_lifts)
print(pl.DataFrame({"tuned_minus_manuscript_mean": [df_runs["tuned_minus_manuscript"].mean()],
                    "tuned_minus_manuscript_sd": [df_runs["tuned_minus_manuscript"].std()],
                    "tuned_above": [(df_runs["tuned_minus_manuscript"] > 0).sum()], "pairs": [df_runs.height]}))

# ---- styling, cosmetic only ----------------------------------------------------------------------------------------
WIDTH_COLOR = {"d128 (1.2M)": "#b7d3f6", "d256 (8.0M)": "#6da7ec", "d512 (32M)": "#2a78d6", "d768 (72M)": "#104281"}
POINT = dict(size=70, filled=True, opacity=0.9)
IDENTITY = dict(strokeDash=[6, 4], color="#9c9c9c")
SIDE = 300
LABEL = dict(labelFontSize=12, titleFontSize=13)
# --------------------------------------------------------------------------------------------------------------------

lo = min(df_runs["from scratch"].min(), df_runs["tuned from scratch"].min()) - 0.01
hi = max(df_runs["from scratch"].max(), df_runs["tuned from scratch"].max()) + 0.01
points = alt.Chart(df_runs).mark_point(**POINT).encode(
    alt.X("from scratch").title("from scratch, manuscript recipe (val3 AUROC)").scale(domain=[lo, hi], zero=False).axis(**LABEL),
    alt.Y("tuned from scratch").title("from scratch, search winner (val3 AUROC)").scale(domain=[lo, hi], zero=False).axis(**LABEL),
    alt.Color("width:N").title("width").sort(list(WIDTH_COLOR)).scale(domain=list(WIDTH_COLOR), range=list(WIDTH_COLOR.values())),
)
identity = alt.Chart(pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(**IDENTITY).encode(alt.X("x"), alt.Y("y"))
chart = (identity + points).properties(width=SIDE, height=SIDE).configure_view(stroke=None)

chart.save(str(Path(__file__).with_name("s13_scratch_search.svg")))
chart.save(str(Path(__file__).with_name("s13_scratch_search.png")), ppi=300)
print("wrote", Path(__file__).with_name("s13_scratch_search.svg"))
