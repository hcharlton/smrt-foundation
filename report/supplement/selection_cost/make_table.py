"""What the selection half of a label budget buys, as tables: the numbers behind Fig S9, both benchmarks, every width and rung.

Input: every scored state of every run (ft_results), the selected step of every run (ft_runs) and every evaluation of
every run on its nested selection budgets (ft_records).
Output: one csv per kind of statistic, beside this script.

Words used below
  selected   the state with the first maximum of AUROC on the selection half of the run's label budget.
  last       the state after the final step of the schedule; no label chooses it.
  score      the endpoint on the 1M-row val3 subset: 5mC AUROC, m6A AUPRC at natural prevalence.

Files written
  same_run.csv        per cell: mean score at the selected and at the last step of the same runs, and their difference
  lifts.csv           per cell: the paired lift of a pretrained series over from scratch at the selected and at the last step
  equal_spend.csv     selected at rung n minus last at rung 2n (which trains on the n labels rung n spends), with its standard
                      error; the last-step side starts from the last milestone, so no label is spent on a choice
  nested_budget.csv   per cell and nested selection budget: the full-half AUROC lost had the step been picked on that budget
  selected_step.csv   per cell: where the selected step lies in the schedule (median, minimum, maximum over replicates)
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
RUNS = ROOT / "data/02_analysis/ft_runs.parquet"
RECORDS = ROOT / "data/02_analysis/ft_records.parquet"

BENCHMARKS = ["cpg", "m6a"]
SERIES = {("frozen", "ssl"): "frozen SSL", ("finetune", "ssl"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}  # (recipe arm, init) -> series
NO_CHOICE = {("frozen", "ssl_last"): "frozen SSL", ("finetune", "ssl_last"): "SSL fine-tuned", ("finetune", "random"): "from scratch"}
KEY = pl.DataFrame([{"experiment": f"{b}_{arm}", "init": i, "series": s} for b in BENCHMARKS for (arm, i), s in SERIES.items()])
KEY_NO_CHOICE = pl.DataFrame([{"experiment": f"{b}_{arm}", "init": i, "series": s} for b in BENCHMARKS for (arm, i), s in NO_CHOICE.items()])
PAIRS = pl.DataFrame({"rung": ["1k", "5k", "50k", "500k"], "rung_2n": ["2k", "10k", "100k", "1M"]})
CELL = ["benchmark", "series", "arch", "rung", "rung_labels", "labels_spent"]
score = pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc")


# 1. the same runs at their selected and at their last step
states = (pl.read_parquet(RESULTS).join(KEY, on=["experiment", "init"])
          .select(*CELL, "partition", "rule", score.alias("score")))
same_run = (states.pivot(on="rule", index=CELL + ["partition"], values="score")
            .group_by(CELL)
            .agg(pl.col("selected").mean(), pl.col("last").mean(), (pl.col("selected") - pl.col("last")).mean().alias("selected_minus_last"),
                 (pl.col("selected") > pl.col("last")).sum().alias("n_pos"), pl.len().alias("n"))
            .sort("benchmark", "series", "arch", "rung_labels"))


# 2. the lift of a pretrained series over from scratch on the same partition, at both steps
wide = states.pivot(on="series", index=["benchmark", "arch", "rung", "rung_labels", "labels_spent", "partition", "rule"], values="score")
lifts = (pl.concat([wide.select("benchmark", "arch", "rung", "rung_labels", "labels_spent", "rule", pl.lit(a).alias("a"), pl.lit("from scratch").alias("b"),
                                (pl.col(a) - pl.col("from scratch")).alias("lift")) for a in ("SSL fine-tuned", "frozen SSL")])
         .group_by("benchmark", "a", "b", "arch", "rung", "rung_labels", "labels_spent", "rule")
         .agg(pl.col("lift").mean())
         .pivot(on="rule", index=["benchmark", "a", "b", "arch", "rung", "rung_labels", "labels_spent"], values="lift")
         .rename({"selected": "lift_at_selected", "last": "lift_at_last"})
         .with_columns((pl.col("lift_at_selected") - pl.col("lift_at_last")).alias("selected_minus_last"))
         .sort("benchmark", "a", "arch", "rung_labels"))


# 3. equal spend: half the labels held for selection (rung n, selected) against all of them trained on (rung 2n, last milestone, last step)
selected_n = (states.filter(pl.col("rule") == "selected").group_by(CELL)
              .agg(pl.col("score").mean().alias("selected_n"), (pl.col("score").var() / pl.len()).alias("var_n"), pl.len().alias("runs_n")))
last_2n = (pl.read_parquet(RESULTS).filter(pl.col("rule") == "last").join(KEY_NO_CHOICE, on=["experiment", "init"])
           .group_by("benchmark", "series", "arch", pl.col("rung").alias("rung_2n"))
           .agg(score.mean().alias("last_2n"), (score.var() / pl.len()).alias("var_2n"), pl.len().alias("runs_2n")))
equal_spend = (selected_n.join(PAIRS, on="rung").join(last_2n, on=["benchmark", "series", "arch", "rung_2n"])
               .with_columns((pl.col("selected_n") - pl.col("last_2n")).alias("difference"), (pl.col("var_n") + pl.col("var_2n")).sqrt().alias("se"))
               .select(*CELL, "rung_2n", "selected_n", "runs_n", "last_2n", "runs_2n", "difference", "se")
               .sort("benchmark", "series", "arch", "rung_labels"))
assert equal_spend.height == 2 * 3 * 4 * 4


# 4. nested selection budgets: the step each budget picks, read on the full selection half
records = pl.read_parquet(RECORDS).join(KEY, on=["experiment", "init"])
picked = (records.group_by(CELL + ["partition", "budget_rows"])
          .agg(pl.col("step").sort_by([pl.col("sel_auroc").fill_nan(-1.0), pl.col("step")], descending=[True, False]).first().alias("step")))  # first maximum
full = records.filter(pl.col("is_full_budget")).select("benchmark", "series", "arch", "partition", "step", pl.col("sel_auroc").alias("full_auroc"))
nested_budget = (picked.join(full, on=["benchmark", "series", "arch", "partition", "step"])
                 .with_columns((pl.col("full_auroc").max().over("benchmark", "series", "arch", "partition") - pl.col("full_auroc")).alias("lost"))
                 .group_by(CELL + ["budget_rows"])
                 .agg(pl.col("lost").mean().alias("mean_lost"), pl.col("lost").max().alias("max_lost"), (pl.col("lost") == 0).sum().alias("n_same_step_value"), pl.len().alias("n"))
                 .sort("benchmark", "series", "arch", "rung_labels", "budget_rows"))


# 5. where the selected step lies in the schedule
selected_step = (pl.read_parquet(RUNS).join(KEY, on=["experiment", "init"])
                 .with_columns((pl.col("selected_step") / pl.col("total_steps")).alias("share"))
                 .group_by(CELL)
                 .agg(pl.col("total_steps").first(), pl.col("share").median().alias("median"), pl.col("share").min().alias("min"), pl.col("share").max().alias("max"),
                      (pl.col("share") == 1).sum().alias("n_at_last_step"), pl.len().alias("n"))
                 .sort("benchmark", "series", "arch", "rung_labels"))

files = {
    "same_run.csv": same_run,
    "lifts.csv": lifts,
    "equal_spend.csv": equal_spend,
    "nested_budget.csv": nested_budget,
    "selected_step.csv": selected_step,
}
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
for name, frame in files.items():
    frame.with_columns(pl.col(pl.Float64).round(5)).write_csv(OUT / name)
    print(name)
    print(frame)
print(f"wrote {len(files)} csv files to {OUT}")
