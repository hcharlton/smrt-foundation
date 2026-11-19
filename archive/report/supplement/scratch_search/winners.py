"""The winner per (width, size) of the from-scratch recipe search (finetune_scratch_search_cpgv3) on val2: reads the
search's runs parquet and the stable arm's, takes the highest val2 AUROC at the accuracy-selected step per cell (the
arms' own rule; ties by the lower step), prints the winners, the per-cell range over the 40 recipes, the axis marginals
and the collapse count, and writes winners.parquet beside this script (gwf target s13_scratch_search_select).
Named winners.py, not select.py: a script's own directory heads sys.path and would shadow the stdlib module select."""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
SEARCH = ROOT / "data/02_analysis/finetune_scratch_search_cpgv3_runs.parquet"
ARM = ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_runs.parquet"
OUT = Path(__file__).with_name("winners.parquet")
NAME = r"^lr([0-9.]+em\d+)_wd([0-9.]+)_bs(\d+)$"  # the recipe name is the recipe's definition (scripts/utils/recipe_grid.py)
SIZES = [1000, 5000, 10000]
N_RECIPES = 40
CHANCE = 0.55  # a run whose selected checkpoint scores below this on val2 collapsed

df_runs = (  # one row per search run: the recipe decoded from its name, checked against the trainer's own columns
    pl.scan_parquet(SEARCH)
    .filter((pl.col("init_name") == "random") & (pl.col("rep") == 0) & pl.col("size").is_in(SIZES))
    .with_columns(
        pl.col("recipe").str.extract(NAME, 1).str.replace("em", "e-").cast(pl.Float64).alias("lr_name"),
        pl.col("recipe").str.extract(NAME, 2).cast(pl.Float64).alias("weight_decay"),
        pl.col("recipe").str.extract(NAME, 3).cast(pl.Int64).alias("batch_size"))
    .select("arch", "size", "recipe", "lr_name", "max_lr", "weight_decay", "batch_size", "train_bs",
            "val_auroc_at_sel", "sel_step", "best_val_auroc", "best_auroc_step", "final_val_auroc", "reached_end")
    .sort("arch", "size", "recipe")
    .collect()
)
assert df_runs.height == 4 * len(SIZES) * N_RECIPES, df_runs.height
assert df_runs["weight_decay"].null_count() == 0 and df_runs["batch_size"].null_count() == 0
assert (df_runs["lr_name"] == df_runs["max_lr"]).all(), "recipe name and the trainer's max_lr disagree"
assert (df_runs["batch_size"] == df_runs["train_bs"]).all(), "recipe name and the trainer's batch disagree"
assert df_runs["reached_end"].all(), "a run stopped short of its 40,000-step budget (walltime kill?): rerun it after deleting its run dir"

df_arm = (  # the manuscript recipe's own rep-0 random run per cell, val2 AUROC at its selected step (1M rows)
    pl.scan_parquet(ARM)
    .filter((pl.col("init_name") == "random") & (pl.col("rep") == 0) & pl.col("size").is_in(SIZES))
    .select("arch", "size", pl.col("val_auroc_at_sel").alias("arm_val2_auroc"), pl.col("sel_step").alias("arm_step"))
    .collect()
)
assert df_arm.height == 4 * len(SIZES), df_arm.height

df_winners = (  # the winner per cell and its margin over the manuscript recipe
    df_runs.sort(["val_auroc_at_sel", "sel_step"], descending=[True, False])
    .group_by("arch", "size", maintain_order=True).first()
    .select("arch", "size", "recipe", "max_lr", "weight_decay", "batch_size",
            pl.col("val_auroc_at_sel").alias("val2_auroc"), pl.col("sel_step").alias("step"), "best_val_auroc")
    .join(df_arm, on=["arch", "size"])
    .with_columns((pl.col("val2_auroc") - pl.col("arm_val2_auroc")).alias("margin"))
    .sort("arch", "size")
)
assert df_winners.height == 4 * len(SIZES) and df_winners["margin"].null_count() == 0

df_cells = (  # the spread of the 40 recipes per cell beside the manuscript recipe
    df_runs.group_by("arch", "size")
    .agg(pl.col("val_auroc_at_sel").min().alias("min"), pl.col("val_auroc_at_sel").median().alias("median"),
         pl.col("val_auroc_at_sel").max().alias("max"), (pl.col("val_auroc_at_sel") < CHANCE).sum().alias("collapsed"))
    .join(df_arm.select("arch", "size", "arm_val2_auroc"), on=["arch", "size"])
    .sort("arch", "size")
)

df_marginals = pl.concat([  # mean val2 AUROC per axis value and width, over the other two axes and the three sizes
    df_runs.group_by("arch", pl.col(axis).cast(pl.Utf8).alias("value")).agg(pl.col("val_auroc_at_sel").mean().alias("mean"))
    .with_columns(pl.lit(axis).alias("axis"))
    for axis in ["max_lr", "weight_decay", "batch_size"]
]).select("axis", "value", "arch", "mean").sort("axis", "value", "arch")

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_width_chars(200)
print(df_winners)
print(df_cells)
print(df_marginals.pivot(on="arch", index=["axis", "value"], values="mean"))
print("E1 winner margin over the manuscript recipe within [0, 0.03] in every cell:",
      bool(((df_winners["margin"] >= 0) & (df_winners["margin"] <= 0.03)).all()))
print("E4 collapsed runs (val2 AUROC below", CHANCE, "at the selected step):", int(df_cells["collapsed"].sum()))

df_winners.write_parquet(OUT)
print("wrote", OUT)
