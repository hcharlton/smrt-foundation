"""Supplement Fig S13: the from-scratch baseline at its own searched recipe against the baseline of the main figures, 5mC val3
AUROC at 1k, 2k, 5k and 10k. Reads ft_results; one point per (width, rung, partition): x the stable recipe on a random init,
y the search winner of that (width, rung) on the same label rows and seed, dashed identity. Points on the line mean the
search changed nothing. Printed: the cells, and the lifts of the two pretrained series against both baselines."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
RUNGS = ["1k", "2k", "5k", "10k"]  # the rungs the search covers
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
SERIES = {  # (experiment, init) -> series, as in the main figures, plus the tuned baseline
    ("cpg_frozen", "ssl"): "frozen SSL",
    ("cpg_finetune", "ssl"): "SSL fine-tuned",
    ("cpg_finetune", "random"): "from scratch",
    ("cpg_scratch_tuned", "random"): "tuned from scratch",
}

df_runs = (  # the four series' val3 AUROC per (width, rung, partition), one row per partition
    pl.scan_parquet(RESULTS)
    .filter((pl.col("rule") == "selected") & pl.col("rung").is_in(RUNGS))
    .join(pl.LazyFrame([{"experiment": e, "init": i, "series": s} for (e, i), s in SERIES.items()]), on=["experiment", "init"])
    .select("arch", "rung", "rung_labels", "partition", "series", "auroc")
    .collect()
    .pivot(on="series", index=["arch", "rung", "rung_labels", "partition"], values="auroc")
    .with_columns((pl.col("tuned from scratch") - pl.col("from scratch")).alias("tuned_minus_stable"),
                  pl.col("arch").replace_strict(ARCH_LABEL).alias("width"))
    .sort("arch", "rung_labels", "partition")
)
assert df_runs.height == 4 * 4 * 25 and df_runs.null_count().sum_horizontal().item() == 0, df_runs.height

df_cells = (  # the tuned baseline against the stable-recipe one per cell
    df_runs.group_by("arch", "rung", "rung_labels")
    .agg(pl.col("from scratch").mean().alias("stable"), pl.col("tuned from scratch").mean().alias("tuned"),
         pl.col("tuned_minus_stable").mean().alias("tuned_minus_stable"),
         (pl.col("tuned_minus_stable") > 0).sum().alias("tuned_above"), pl.len().alias("pairs"))
    .sort("arch", "rung_labels")
)

df_lifts = (  # the paired lifts of the two pretrained series against each baseline: the numbers the text quotes
    pl.concat([df_runs.select("arch", "rung", "rung_labels", pl.lit(series).alias("series"), pl.lit(baseline).alias("baseline"),
                              (pl.col(series) - pl.col(scratch)).alias("lift"))
               for series in ["frozen SSL", "SSL fine-tuned"]
               for baseline, scratch in {"stable": "from scratch", "tuned": "tuned from scratch"}.items()])
    .group_by("series", "baseline", "arch", "rung", "rung_labels")
    .agg(pl.col("lift").mean().alias("mean_lift"), (pl.col("lift") > 0).sum().alias("positive"), pl.len().alias("pairs"))
    .sort("series", "baseline", "arch", "rung_labels")
)

pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(200)
print(df_cells)
print(df_lifts)
print(pl.DataFrame({"tuned_minus_stable_mean": [df_runs["tuned_minus_stable"].mean()],
                    "tuned_minus_stable_sd": [df_runs["tuned_minus_stable"].std()],
                    "tuned_above": [(df_runs["tuned_minus_stable"] > 0).sum()], "pairs": [df_runs.height]}))

# ---- styling, cosmetic only
WIDTH_COLOR = {"d128 (1.2M)": "#b7d3f6", "d256 (8.0M)": "#6da7ec", "d512 (32M)": "#2a78d6", "d768 (72M)": "#104281"}
POINT = dict(size=40, filled=True, opacity=0.8)
IDENTITY = dict(strokeDash=[6, 4], color="#9c9c9c")
SIDE = 300
LABEL = dict(labelFontSize=12, titleFontSize=13)

lo = min(df_runs["from scratch"].min(), df_runs["tuned from scratch"].min()) - 0.01
hi = max(df_runs["from scratch"].max(), df_runs["tuned from scratch"].max()) + 0.01
points = alt.Chart(df_runs).mark_point(**POINT).encode(
    alt.X("from scratch").title("from scratch, stable recipe (val3 AUROC)").scale(domain=[lo, hi], zero=False).axis(**LABEL),
    alt.Y("tuned from scratch").title("from scratch, search winner (val3 AUROC)").scale(domain=[lo, hi], zero=False).axis(**LABEL),
    alt.Color("width:N").title("width").sort(list(WIDTH_COLOR)).scale(domain=list(WIDTH_COLOR), range=list(WIDTH_COLOR.values())),
)
identity = alt.Chart(pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(**IDENTITY).encode(alt.X("x"), alt.Y("y"))
chart = (identity + points).properties(width=SIDE, height=SIDE).configure_view(stroke=None)

chart.save(str(Path(__file__).with_name("s13_scratch_search.svg")))
chart.save(str(Path(__file__).with_name("s13_scratch_search.png")), ppi=300)
