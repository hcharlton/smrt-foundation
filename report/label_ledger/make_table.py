"""Supplementary Table 4: the label ledger. What a run of each rung spends and where the rows come from: read from the
persisted tables every run asserts (partitions.parquet, endpoints.parquet) and the molecule sizes of smrt_foundation/config.py.
Per benchmark, design and rung: labels for training and for selection, replicates, the stride of each class block and about how
many molecules a class contributes to the training half. Writes st4_label_ledger.csv and st4_label_ledger.md beside this script."""

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the registry is the single definition of the molecule sizes

from smrt_foundation import config  # noqa: E402  (smrt_foundation/config.py: standard library only)

PARTITIONS = ROOT / "data/02_analysis/partitions.parquet"
ENDPOINTS = ROOT / "data/02_analysis/endpoints.parquet"
DESIGNS = {"spread": "one per molecule (main design)", "consecutive": "consecutive windows (arm)"}
SEARCH_REPLICATES = list(config.SEARCH.replicates)  # the partitions only the from-scratch recipe search reads
train_pos = (pl.col("half") == "train") & (pl.col("label") == "pos")

df_ledger = (  # one row per benchmark, design, use and rung
    pl.scan_parquet(PARTITIONS)
    .with_columns(pl.when(pl.col("rep").is_in(SEARCH_REPLICATES)).then(pl.lit("recipe search")).otherwise(pl.lit("arms")).alias("use"))
    .group_by("benchmark", "layout", "use", "rung", "rung_labels")
    .agg(pl.col("rep").n_unique().alias("replicates"),
         (2 * pl.col("length").filter(train_pos).first()).alias("training_labels"),
         (2 * pl.col("length").filter((pl.col("half") == "select") & (pl.col("label") == "pos")).first()).alias("selection_labels"),
         pl.col("stride").filter(pl.col("label") == "pos").first().alias("stride_pos"),
         pl.col("stride").filter(pl.col("label") == "neg").first().alias("stride_neg"),
         pl.col("stride").n_unique().alias("strides_in_cell"),
         pl.col("pool_rows").filter(pl.col("label") == "pos").first().alias("pool_rows_pos"),
         pl.col("pool_rows").filter(pl.col("label") == "neg").first().alias("pool_rows_neg"))
    .join(pl.LazyFrame([{"benchmark": b.name, "molecule_rows_pos": b.pos_molecule_rows, "molecule_rows_neg": b.neg_molecule_rows}
                        for b in (config.CPG, config.M6A)]), on="benchmark")
    .with_columns((pl.col("training_labels") + pl.col("selection_labels")).alias("labels_spent"),
                  # rows of a block are `stride` apart; a molecule holds `molecule_rows` consecutive rows, so it contributes molecule_rows / stride of them (at least one)
                  (pl.col("training_labels") / 2 * pl.min_horizontal("stride_pos", "molecule_rows_pos") / pl.col("molecule_rows_pos")).round(1).alias("molecules_pos_train"),
                  (pl.col("training_labels") / 2 * pl.min_horizontal("stride_neg", "molecule_rows_neg") / pl.col("molecule_rows_neg")).round(1).alias("molecules_neg_train"))
    .sort("benchmark", "layout", "use", "rung_labels")
    .select("benchmark", "layout", "use", "rung", "rung_labels", "training_labels", "selection_labels", "labels_spent", "replicates",
            "stride_pos", "stride_neg", "molecule_rows_pos", "molecule_rows_neg", "molecules_pos_train", "molecules_neg_train", "pool_rows_pos", "pool_rows_neg", "strides_in_cell")
    .collect()
)
assert (df_ledger["strides_in_cell"] <= 2).all(), "the replicates of a rung do not share one stride per class"
assert df_ledger.filter(pl.col("use") == "arms")["replicates"].sum() == 205 + 204 + 125 + 125, "the partitions of the arms are not the registry's"
df_endpoints = pl.read_parquet(ENDPOINTS)  # the val3 rows every run is scored on, one block per class

pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(260)
print(df_ledger.drop("strides_in_cell"))
print(df_endpoints)

df_ledger.drop("strides_in_cell").write_csv(Path(__file__).with_name("st4_label_ledger.csv"))

lines = ["# Label ledger", "",
         "A rung of n labels spends n / 2 on training and min(n / 2, 1,000,000) on selecting the pretraining milestone and the step, class-balanced. "
         "A class block takes every `stride`-th row of its pool; molecules are approximate (rows x min(stride, rows per molecule) / rows per molecule; "
         f"rows per molecule: 5mC {config.CPG.pos_molecule_rows} in either class, m6A {config.M6A.pos_molecule_rows} positive and {config.M6A.neg_molecule_rows} negative).", ""]
for (benchmark, layout, use), df_block in df_ledger.group_by("benchmark", "layout", "use", maintain_order=True):
    lines += [f"## {'5mC' if benchmark == 'cpg' else 'm6A'}, {DESIGNS[layout]}, {use}", "",
              "| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['rung']} | {r['training_labels']:,} | {r['selection_labels']:,} | {r['labels_spent']:,} | {r['replicates']} | {r['stride_pos']} / {r['stride_neg']} "
              f"| {r['molecules_pos_train']:,.1f} / {r['molecules_neg_train']:,.1f} |" for r in df_block.iter_rows(named=True)]
    lines += [""]
lines += ["## Endpoint (val3, scored once per run; nothing is selected on it)", "",
          "| benchmark | subset | class | rows | stride | rows of the class in val3 |", "|---|---|---|---|---|---|"]
lines += [f"| {'5mC' if r['benchmark'] == 'cpg' else 'm6A'} | {r['subset']} | {r['label']} | {r['length']:,} | {r['stride']} | {r['pool_rows']:,} |" for r in df_endpoints.iter_rows(named=True)]
lines += ["", f"The from-scratch recipe search reads the partitions of replicates {SEARCH_REPLICATES[0]} to {SEARCH_REPLICATES[-1]}, which no arm reads: "
          f"per width and rung, {len(SEARCH_REPLICATES)} label budgets of the rung beside the budget of a run."]
Path(__file__).with_name("st4_label_ledger.md").write_text("\n".join(lines) + "\n")
