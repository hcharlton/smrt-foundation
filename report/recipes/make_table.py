"""Supplementary Table 5: the fine-tune recipes. The two recipes are the constants of smrt_foundation/config.py (STABLE: encoder
and head trained; FROZEN: the head on cached features of the frozen encoder), printed field by field; the steps, evaluations
and batch per rung and the parameter counts per width are read from ft_runs, the searched from-scratch recipes from
scratch_winners. Writes st5_recipes.csv and st5_recipes.md beside this script."""

import sys
from dataclasses import asdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the registry is the single definition of a recipe

from smrt_foundation import config  # noqa: E402  (smrt_foundation/config.py: standard library only)

RUNS = ROOT / "data/02_analysis/ft_runs.parquet"
WINNERS = ROOT / "data/02_analysis/scratch_winners.parquet"
RECIPES = {"stable": config.STABLE, "frozen": config.FROZEN}  # the recipe of the fine-tuned and from-scratch series, and of the frozen series

df_fields = (  # one row per field of the recipe dataclass, one column per recipe; * where FROZEN differs from STABLE
    pl.DataFrame([{"field": field, **{name: str(asdict(recipe)[field]) for name, recipe in RECIPES.items()}} for field in asdict(config.STABLE)])
    .with_columns(pl.when(pl.col("frozen") != pl.col("stable")).then(pl.col("frozen") + " *").otherwise(pl.col("frozen")).alias("frozen"))
)
df_steps = (  # what the recipe's rule gives per rung, as the runs recorded it (the same on both benchmarks)
    pl.scan_parquet(RUNS).filter(pl.col("experiment").is_in(["cpg_finetune", "cpg_frozen", "m6a_finetune", "m6a_frozen"]))
    .group_by("recipe", "rung", "rung_labels")
    .agg(pl.col("total_steps").unique().alias("steps"), pl.col("n_evals").unique().alias("evaluations"), pl.col("batch_size").unique().alias("batch"))
    .with_columns(pl.col("steps", "evaluations", "batch").list.len().name.suffix("_values"))
    .sort("recipe", "rung_labels")
    .collect()
)
assert df_steps.height == 2 * 13 and (df_steps.select(pl.col("^.*_values$")).to_numpy() == 1).all(), "a rung with two step budgets, schedules or batches"
df_steps = df_steps.select("recipe", "rung", "rung_labels", pl.col("steps", "evaluations", "batch").list.first())
df_params = (  # parameters per width: the classifier, and what each recipe trains (the head is Linear(d, d/2), GELU, Linear(d/2, 1))
    pl.scan_parquet(RUNS).filter(pl.col("experiment") == "cpg_finetune")
    .group_by("arch").agg(pl.col("n_params").unique().first().alias("classifier"))
    .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
    .with_columns((pl.col("d_model") * pl.col("d_model") // 2 + pl.col("d_model") + 1).alias("head"))
    .with_columns((pl.col("classifier") - pl.col("head")).alias("encoder"), pl.col("classifier").alias("trained, stable"), pl.col("head").alias("trained, frozen"))
    .sort("d_model")
    .collect()
)
df_winners = (  # the from-scratch recipe search: the winner per width and rung
    pl.scan_parquet(WINNERS).filter(pl.col("winner"))
    .with_columns(pl.col("rung").replace_strict({r: i for i, r in enumerate(config.SEARCH.rungs)}, return_dtype=pl.Int64).alias("order"))
    .sort("arch", "order")
    .select("arch", "rung", "recipe", pl.col("mean").alias("selection_half_auroc"))
    .collect()
)
assert df_winners.height == 16

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)
print(df_fields)
print(df_steps.pivot(on="recipe", index=["rung", "rung_labels"], values=["steps", "evaluations", "batch"]))
print(df_params)
print(df_winners)

pl.concat([df_fields.select(pl.lit("recipe field").alias("table"), pl.col("field").alias("row"), "stable", "frozen"),
           df_steps.pivot(on="recipe", index="rung", values="steps").select(pl.lit("steps per rung").alias("table"), pl.col("rung").alias("row"), pl.col("stable").cast(pl.Utf8), pl.col("frozen").cast(pl.Utf8)),
           df_params.select(pl.lit("trained parameters per width").alias("table"), pl.col("arch").alias("row"), pl.col("trained, stable").cast(pl.Utf8).alias("stable"), pl.col("trained, frozen").cast(pl.Utf8).alias("frozen"))],
          ).write_csv(Path(__file__).with_name("st5_recipes.csv"))

search = config.SEARCH
lines = ["# Fine-tune recipes", "", "## The two recipes (smrt_foundation/config.py; * = differs from the stable recipe)", "",
         "| field | stable (SSL fine-tuned, from scratch) | frozen (frozen SSL, frozen random) |", "|---|---|---|"]
lines += [f"| {r['field']} | {r['stable']} | {r['frozen']} |" for r in df_fields.iter_rows(named=True)]
lines += ["", "Loop: batches drawn with replacement, AdamW with a head group and an encoder group, cosine schedule with warmup, no early stopping; "
          "the reported state is the one with the first maximum of AUROC on the selection half.", "",
          "## Steps, evaluations and batch per rung", "", "| rung | stable: steps / evaluations / batch | frozen: steps / evaluations / batch |", "|---|---|---|"]
lines += [f"| {s['rung']} | {s['steps']:,} / {s['evaluations']} / {s['batch']} | {f['steps']:,} / {f['evaluations']} / {f['batch']} |"
          for s, f in zip(df_steps.filter(pl.col("recipe") == "stable").iter_rows(named=True), df_steps.filter(pl.col("recipe") == "frozen").iter_rows(named=True))]
lines += ["", "## Parameters per width", "", "| width | encoder | head | trained, stable | trained, frozen |", "|---|---|---|---|---|"]
lines += [f"| {r['arch']} | {r['encoder']:,} | {r['head']:,} | {r['trained, stable']:,} | {r['trained, frozen']:,} |" for r in df_params.iter_rows(named=True)]
lines += ["", "## From-scratch recipe search (5mC)", "",
          f"Grid: learning rate {', '.join(f'{v:g}' for v in search.max_lr)} (head and encoder alike) x weight decay {', '.join(f'{v:g}' for v in search.weight_decay)} "
          f"x batch {', '.join(str(v) for v in search.batch_size)}; {search.steps:,} steps, first evaluation at step {search.first_eval_step}; "
          f"rungs {', '.join(search.rungs)}; three label partitions no arm reads (replicates {search.replicates[0]} to {search.replicates[-1]}). "
          "The winner has the highest mean selection-half AUROC over the three.", "",
          "| width | rung | winner | mean selection-half AUROC |", "|---|---|---|---|"]
lines += [f"| {r['arch']} | {r['rung']} | {r['recipe']} | {r['selection_half_auroc']:.4f} |" for r in df_winners.iter_rows(named=True)]
Path(__file__).with_name("st5_recipes.md").write_text("\n".join(lines) + "\n")
