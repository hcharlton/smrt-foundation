"""val2 AUROC trajectories at n = 5k for a handful of end-to-end recipes from
the grid (SSL init, 600 steps, val2 200k rows) against the frozen SSL readout
(finetune_frozen_full, rep 0, 200 steps, val2 1M rows) and the early-stopped ladder
recipe as run inside the grid. One panel per architecture.

  python analysis/5mc_recipe_grid_selection/plot_trajectories.py
"""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
RECIPES = {  # recipe -> label, drawn in this order
    "h3em3_e3em4_w0.1_topall": "early-stopped: head 3e-3, enc 3e-4, w0.1, all",
    "h3em3_e3em5_w0.3_topall": "head 3e-3, enc 3e-5, w0.3, all",
    "h3em3_e1em4_w0.3_topall": "head 3e-3, enc 1e-4, w0.3, all",
    "h3em4_e3em5_w0.1_top1": "head 3e-4, enc 3e-5, w0.1, top 1 (passes gate)",
    "h1em4_e3em5_w0.1_top1": "head 1e-4, enc 3e-5, w0.1, top 1 (passes gate)",
}
COLORS = ["#4a3aa7", "#2a78d6", "#1baf7a", "#eda100", "#e34948"]

grid = (pl.read_parquet(ROOT / "data/02_analysis/finetune_recipe_grid_curves.parquet")
        .filter((pl.col("init_name") == "ssl_58_best") & pl.col("recipe").is_in(list(RECIPES)))
        .with_columns(pl.col("recipe").replace_strict(RECIPES, return_dtype=pl.Utf8).alias("series"), pl.lit("end-to-end").alias("kind"))
        .select("arch", "series", "kind", "step", "val_auroc"))
frozen = (pl.read_parquet(ROOT / "data/02_analysis/finetune_frozen_full_curves.parquet")
          .filter((pl.col("init_name") == "ssl_58_best") & (pl.col("size") == 5000) & (pl.col("rep") == 0))
          .with_columns(pl.lit("frozen SSL (full budget)").alias("series"), pl.lit("frozen").alias("kind"))
          .select("arch", "series", "kind", "step", "val_auroc"))
curves = pl.concat([grid, frozen])
order = list(RECIPES.values()) + ["frozen SSL (full budget)"]
color = alt.Color("series:N").scale(domain=order, range=COLORS + ["#eb6834"]).title(None)


def panel(arch, first):
    d = curves.filter(pl.col("arch") == arch)
    return alt.Chart(d).mark_line(strokeWidth=1.6).encode(
        alt.X("step:Q").title("training step"),
        alt.Y("val_auroc:Q").scale(zero=False).title("val2 AUROC" if first else None),
        color, alt.StrokeDash("kind:N").scale(domain=["end-to-end", "frozen"], range=[[1, 0], [5, 3]]).legend(None),
    ).properties(width=230, height=200, title=alt.TitleParams(arch, fontWeight="normal"))


chart = (alt.hconcat(*[panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=8)
         .properties(title=alt.TitleParams("n = 5k, SSL init: selected grid recipes vs the frozen readout (dashed)", fontSize=12))
         .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec").configure_legend(labelFontSize=10)
         .configure_view(strokeWidth=0))
chart.save(str(OUT / "trajectories_5k.svg")); chart.save(str(OUT / "trajectories_5k.png"), ppi=200)
print("wrote trajectories_5k")
