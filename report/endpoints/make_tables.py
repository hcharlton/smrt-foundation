"""Supplementary Table 1: every cell of both benchmarks. One row per (benchmark, comparison, width, rung): mean and SD over the
replicates of the endpoint of series a and of series b (selected state, 1M-row val3 subset; 5mC AUROC, m6A AUPRC at natural
prevalence), their paired difference on the shared label partitions and its sign count. Reads ft_results; writes
st1_endpoints.csv and st1_endpoints.md beside this script."""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
COMPARISONS = {  # block of the table -> ((recipe arm, init) of a, (recipe arm, init) of b)
    "SSL fine-tuned vs from scratch": (("finetune", "ssl"), ("finetune", "random")),
    "frozen SSL vs from scratch": (("frozen", "ssl"), ("finetune", "random")),
    "frozen SSL vs frozen random": (("frozen", "ssl"), ("frozen", "random")),
    "SSL fine-tuned vs frozen SSL": (("finetune", "ssl"), ("frozen", "ssl")),
}
BENCHMARKS = {"cpg": ("5mC", "val3 AUROC"), "m6a": ("m6A", "val3 AUPRC (natural prevalence)")}
SIDES = [{"experiment": f"{b}_{arm}", "init": init, "comparison": c, "side": side}  # which runs enter which side of which block
         for b in BENCHMARKS for c, sides in COMPARISONS.items() for side, (arm, init) in zip("ab", sides)]
CELL = ["benchmark", "comparison", "arch", "rung", "rung_labels", "labels_spent"]

df_table = (
    pl.scan_parquet(RESULTS).filter(pl.col("rule") == "selected")
    .join(pl.LazyFrame(SIDES), on=["experiment", "init"])
    .with_columns(pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
    .group_by(*CELL, "partition")
    .agg(pl.col("score").filter(pl.col("side") == "a").first().alias("a"), pl.col("score").filter(pl.col("side") == "b").first().alias("b"))
    .group_by(*CELL)
    .agg(pl.col("a").mean().alias("a_mean"), pl.col("a").std().alias("a_sd"), pl.col("b").mean().alias("b_mean"), pl.col("b").std().alias("b_sd"),
         (pl.col("a") - pl.col("b")).mean().alias("lift_mean"), (pl.col("a") - pl.col("b")).std().alias("lift_sd"),
         (pl.col("a") > pl.col("b")).sum().alias("positive"), (pl.col("a") - pl.col("b")).count().alias("pairs"))
    .with_columns(pl.col("benchmark").replace_strict({b: metric for b, (_, metric) in BENCHMARKS.items()}).alias("metric"),
                  pl.col("benchmark").replace_strict({b: name for b, (name, _) in BENCHMARKS.items()}))
    .sort("benchmark", "comparison", "arch", "rung_labels")
    .select("benchmark", "comparison", "metric", "arch", "rung", "labels_spent", "a_mean", "a_sd", "b_mean", "b_sd", "lift_mean", "lift_sd", "positive", "pairs")
    .collect()
)
assert df_table.height == 2 * 4 * 4 * 13 and df_table["pairs"].sum() == 4 * (820 + 816), "a cell or a pair is missing"

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_width_chars(250)
print(df_table.filter(pl.col("rung") == "1k"))
print(df_table.group_by("benchmark", "comparison").agg(pl.col("positive").sum(), pl.col("pairs").sum(), (pl.col("lift_mean") > 0).sum().alias("cells_positive"),
                                                       pl.len().alias("cells")).sort("benchmark", "comparison"))

df_table.write_csv(Path(__file__).with_name("st1_endpoints.csv"), float_precision=6)

lines = []
for (benchmark, comparison, metric), df_block in df_table.group_by("benchmark", "comparison", "metric", maintain_order=True):
    a, b = comparison.split(" vs ")
    lines += [f"## {benchmark}, {comparison} ({metric})", "",
              f"| width | labels | labels spent | {a} | {b} | {a} - {b} | positive / pairs |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['arch']} | {r['rung']} | {r['labels_spent']:,} | {r['a_mean']:.4f} +- {r['a_sd']:.4f} | {r['b_mean']:.4f} +- {r['b_sd']:.4f} "
              f"| {r['lift_mean']:+.4f} +- {r['lift_sd']:.4f} | {r['positive']}/{r['pairs']} |" for r in df_block.iter_rows(named=True)]
    lines += [""]
Path(__file__).with_name("st1_endpoints.md").write_text("\n".join(lines))
