"""What selecting the checkpoint inside a fine-tune run is worth.

Every reported run is scored on val3 with the checkpoint that had the highest
val2 accuracy among the run's evaluations (31 to 40 per run, each on 1,000,000
class-balanced val2 rows). A run that could not spend those labels would stop
at the end of its step budget. This sheet scores the same runs three ways.

Input: the selected step and the val3 score of every run (the two collected
parquets), and every val2 evaluation of every run (the four curves parquets).
Output: one csv per kind of statistic, beside this script.

The three scorings
  val3_selected  the reported score: val3, selected checkpoint.
                 5mC = AUROC on 1,000,000 class-balanced rows.
                 m6A = AUPR at natural prevalence on the full split.
  val2_selected  val2 at the selected step, read from the run's trajectory.
  val2_final     val2 at the last evaluation, which is the last step of the
                 budget. No validation label chooses this checkpoint.
                 5mC = val2 AUROC, m6A = val2 AUPR, both on the balanced rows.

Words used below (as in report/results_numbers/make.py)
  run        one fine-tune. rep r = label chunk r and seed 42 + r, shared by
             every width and series. 5 replicates at 1k and 5k, 3 at 10k, 1 at
             100k and 8M.
  cell       one series at one width and one train size.
  lift       score of series a minus score of series b in the same replicate.

Files written
  runs.csv              one row per run: selected step, last step, the three scores
  cells.csv             per cell: where the selected step lies in the budget, the mean of
                        each score, and the mean of val2_selected minus val2_final
  lifts.csv             per cell: mean lift and positive pairs under each scoring
  sign_totals.csv       positive pairs over every width and train size, under each scoring
  label_efficiency.csv  labels from scratch needs to reach the level a pretrained series
                        has at 1k, under each scoring (the rule of results_numbers)

Limits of the numbers
  val2_selected against val2_final is the cost of giving up the selection: same
  run, same split, same metric. val3_selected against either val2 column also
  changes the split (both are held out by read), and on m6A the prevalence
  (balanced val2, natural val3), so the m6A val3 and val2 lifts are not on one
  scale. The fine-tune kept no final-step checkpoint, so the final step has no
  val3 score.
  The val2 AUPR of the m6A arms was computed during training on a float32
  sigmoid, whose ties lower it for confident models (methodology 2026-09-29);
  the val3 column is ranked by logit and does not carry them. A checkpoint
  trained for longer is more confident, so the ties are expected to weigh more
  on val2_final than on val2_selected: on m6A the difference between the two
  is an upper reading of the cost.
  The frozen arm and the end-to-end arm have their own step budgets (100 and
  120 steps at 1k): the final step of a run is the end of its own budget.
  Pairs from different widths share their label chunks, so a count over 60
  pairs is a description, not a test. At 100k and 8M a mean is a single run.

  python report/supplement/selection_cost/make_table.py
"""

import math
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

RUNS_5MC = ROOT / "data/02_analysis/ft_metrics.parquet"
RUNS_M6A = ROOT / "data/02_analysis/pred_metrics.parquet"
CURVES = {  # every val2 evaluation of every run, from scripts/grid_collect.py
    "finetune_frozen_full_cpgv3": ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet",
    "finetune_stable_joint_cpgv3": ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet",
    "m6a_frozen_full": ROOT / "data/02_analysis/m6a_frozen_full_curves.parquet",
    "m6a_stable_joint": ROOT / "data/02_analysis/m6a_stable_joint_curves.parquet",
}

SERIES = pl.DataFrame(
    [("5mC", "finetune_frozen_full_cpgv3", "ssl_58_best", "frozen SSL"),
     ("5mC", "finetune_stable_joint_cpgv3", "ssl_58_best", "SSL fine-tuned"),
     ("5mC", "finetune_stable_joint_cpgv3", "random", "from scratch"),
     ("m6A", "m6a_frozen_full", "ssl_58_best", "frozen SSL"),
     ("m6A", "m6a_stable_joint", "ssl_58_best", "SSL fine-tuned"),
     ("m6A", "m6a_stable_joint", "random", "from scratch")],
    schema=["benchmark", "experiment", "init_name", "series"], orient="row")

LIFTS = [("SSL fine-tuned", "from scratch"),   # a minus b
         ("frozen SSL", "from scratch")]
SCORINGS = ["val3_selected", "val2_selected", "val2_final"]
RUN = ["benchmark", "series", "arch", "size", "rep"]
CELL = ["benchmark", "series", "arch", "size"]


# 1. the reported runs: selected step and val3 score of the selected checkpoint
reported_5mc = (pl.read_parquet(RUNS_5MC)
                .join(SERIES.filter(pl.col("benchmark") == "5mC"), on=["experiment", "init_name"])
                .select(*RUN, pl.col("step").alias("selected_step"), pl.col("test_auroc").alias("val3_selected")))
reported_m6a = (pl.read_parquet(RUNS_M6A)
                .filter((pl.col("split") == "val3") & pl.col("natural"))
                .join(SERIES.filter(pl.col("benchmark") == "m6A"), on=["experiment", "init_name"])
                .select(*RUN, pl.col("step").alias("selected_step"), pl.col("auprc").alias("val3_selected")))
reported = pl.concat([reported_5mc, reported_m6a])


# 2. the val2 trajectory of every run; the metric is AUROC for 5mC and AUPR for m6A
curves = pl.concat([pl.read_parquet(path)
                    .select(pl.lit(experiment).alias("experiment"), "init_name", "arch",
                            pl.col("size").cast(pl.Int64), pl.col("rep").cast(pl.Int64), "step", "val_auroc", "val_auprc")
                    for experiment, path in CURVES.items()])
curves = (curves.join(SERIES, on=["experiment", "init_name"])
          .with_columns(pl.when(pl.col("benchmark") == "5mC").then(pl.col("val_auroc")).otherwise(pl.col("val_auprc")).alias("val2"))
          .select(*RUN, "step", "val2"))

at_selected = curves.rename({"step": "selected_step", "val2": "val2_selected"})
at_final = curves.group_by(RUN).agg(pl.col("step").max().alias("last_step"),
                                    pl.col("val2").sort_by("step").last().alias("val2_final"))


# 3. runs: one row per fine-tune, the three scores side by side
runs = (reported.join(at_selected, on=RUN + ["selected_step"]).join(at_final, on=RUN)
        .with_columns((pl.col("selected_step") / pl.col("last_step")).alias("selected_share"),
                      (pl.col("val2_selected") - pl.col("val2_final")).alias("selected_minus_final"))
        .select(*RUN, "selected_step", "last_step", "selected_share", *SCORINGS, "selected_minus_final")
        .sort(RUN))
assert runs.height == reported.height == 360, "a selected step is missing from a trajectory, or a run is missing"
assert runs.group_by(CELL).agg(pl.col("last_step").n_unique())["last_step"].max() == 1, "replicates of a cell end on different steps"


# 4. cells: where the selection falls in the budget and what it is worth on val2
cells = (runs.group_by(CELL)
         .agg(pl.len().alias("n"),
              pl.col("last_step").first(),
              pl.col("selected_step").min().alias("selected_step_min"),
              pl.col("selected_step").median().alias("selected_step_median"),
              pl.col("selected_step").max().alias("selected_step_max"),
              pl.col("selected_share").mean(),
              pl.col(SCORINGS).mean(),
              pl.col("selected_minus_final").mean())
         .sort(CELL))


# 5. lifts: a minus b inside each replicate under each scoring, then the mean and the positive pairs of each cell
scores = runs.unpivot(on=SCORINGS, index=RUN, variable_name="scoring", value_name="score")
pairs = []
for a, b in LIFTS:
    runs_a = scores.filter(pl.col("series") == a).rename({"score": "score_a"}).drop("series")
    runs_b = scores.filter(pl.col("series") == b).rename({"score": "score_b"}).drop("series")
    pairs.append(runs_a.join(runs_b, on=["benchmark", "arch", "size", "rep", "scoring"])
                 .with_columns(pl.lit(a).alias("a"), pl.lit(b).alias("b"),
                               (pl.col("score_a") - pl.col("score_b")).alias("lift")))
pairs = pl.concat(pairs)

lifts = (pairs.group_by("benchmark", "a", "b", "arch", "size", "scoring")
         .agg(pl.col("lift").mean().alias("lift"),
              (pl.col("lift") > 0).sum().alias("n_pos"),
              pl.len().alias("n")))
lifts_wide = (lifts.pivot(on="scoring", index=["benchmark", "a", "b", "arch", "size", "n"], values=["lift", "n_pos"])
              .select("benchmark", "a", "b", "arch", "size", "n",
                      *[f"lift_{s}" for s in SCORINGS], *[f"n_pos_{s}" for s in SCORINGS])
              .sort("benchmark", "a", "b", "arch", "size"))


# 6. sign totals: positive pairs over every width and train size, one column per scoring
sign_totals = (lifts.group_by("benchmark", "a", "b", "scoring")
               .agg(pl.col("n_pos").sum(), pl.col("n").sum())
               .pivot(on="scoring", index=["benchmark", "a", "b", "n"], values="n_pos")
               .select("benchmark", "a", "b", "n", *[pl.col(s).alias(f"n_pos_{s}") for s in SCORINGS])
               .sort("benchmark", "a", "b"))


# 7. label efficiency under each scoring: how many labels from scratch needs to
#    reach the level a pretrained series has with 1,000 labels. Straight line in
#    log(labels) between the two rungs of the from-scratch curve that bracket that
#    level (the rule of report/results_numbers/make.py).
#    Empty labels_needed: from scratch is already there at 1k, or never gets there.
levels = scores.group_by("benchmark", "series", "arch", "size", "scoring").agg(pl.col("score").mean().alias("mean"))
label_efficiency = []
for benchmark in ("5mC", "m6A"):
    for arch in ("d128_L4", "d256_L8", "d512_L8", "d768_L8"):
        for series in ("frozen SSL", "SSL fine-tuned"):
            for scoring in SCORINGS:
                here = levels.filter((pl.col("benchmark") == benchmark) & (pl.col("arch") == arch) & (pl.col("scoring") == scoring))
                scratch = here.filter(pl.col("series") == "from scratch").sort("size")
                sizes, means = scratch["size"].to_list(), scratch["mean"].to_list()
                target = here.filter((pl.col("series") == series) & (pl.col("size") == 1000))["mean"][0]
                labels, lower, upper = None, None, None
                for i in range(len(sizes) - 1):
                    if means[i] < target <= means[i + 1]:
                        share = (target - means[i]) / (means[i + 1] - means[i])
                        labels = math.exp(math.log(sizes[i]) + share * math.log(sizes[i + 1] / sizes[i]))
                        lower, upper = sizes[i], sizes[i + 1]
                        break
                label_efficiency.append({"benchmark": benchmark, "arch": arch, "series": series, "scoring": scoring,
                                         "level_at_1k": target, "labels_needed": labels, "lower_rung": lower,
                                         "upper_rung": upper, "multiplier": None if labels is None else labels / 1000})
label_efficiency = pl.DataFrame(label_efficiency)


files = {
    "runs.csv": runs,
    "cells.csv": cells,
    "lifts.csv": lifts_wide,
    "sign_totals.csv": sign_totals,
    "label_efficiency.csv": label_efficiency,
}
for name, frame in files.items():
    frame.with_columns(pl.col(pl.Float64).round(3)).write_csv(OUT / name)
print(f"wrote {len(files)} csv files to {OUT}")
