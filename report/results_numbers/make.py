"""Every statistic the manuscript quotes, computed in one place.

Input: one row per fine-tune run and scored state (ft_results) and the no-model anchors.
Output: one csv per kind of statistic, beside this script.

Words used below
  run        one fine-tune on a label budget of n: n / 2 labels train it, min(n / 2, 1M) select its
             pretraining milestone and its step. Scored once, at the selected step, on 1,000,000 val3 rows.
             5mC score = AUROC on class-balanced rows. m6A score = AUPRC at natural prevalence.
  partition  the label rows of one replicate of one rung, about one window per molecule, and seed 42 +
             replicate. Every width and every series reads the same partition. 25 replicates up to
             50k labels, 5 from 100k (m6A: 4 at 5M).
  cell       one series at one width and one rung.
  lift       score of series a minus score of series b on the same partition.

Files written
  levels.csv            mean score of a cell over its replicates; one column per rung
  lifts.csv             mean lift of a cell over its replicates; one column per rung
  sign_counts.csv       per width: how many pairs have a positive lift, for 1k to 10k and for 30k to 5M
  sign_totals.csv       the same count over every width and rung, and the cells with a positive mean
  width_rise.csv        mean lift at d768 minus mean lift at d128, for the rungs 1k to 10k
  label_efficiency.csv  labels from scratch has to spend to reach the level a pretrained series has at 1k
  above_floor.csv       runs with 1,000 labels that score at or above the no-model floor
  anchors.csv           the floors and the m6A reference model, on all of val3

Limits of the numbers
  Pairs from different widths share their label partitions, so a count over all pairs is a
  description, not a test. Means are never taken across widths. The from-scratch series runs the
  recipe of the pretrained series; "tuned from scratch" is its searched recipe, 5mC, 1k to 10k only.
"""

import json
import math
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

RESULTS = ROOT / "data/02_analysis/ft_results.parquet"
FLOOR_5MC = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]
FLOOR_M6A = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]
REFERENCE_M6A = json.loads((ROOT / "analysis/m6a_reference_cnn/stats.json").read_text())["reference_cnn"]["aupr"]

SERIES = pl.DataFrame(
    [("cpg_frozen", "ssl", "frozen SSL"),
     ("cpg_frozen", "random", "frozen random"),
     ("cpg_finetune", "ssl", "SSL fine-tuned"),
     ("cpg_finetune", "random", "from scratch"),
     ("cpg_scratch_tuned", "random", "tuned from scratch"),
     ("m6a_frozen", "ssl", "frozen SSL"),
     ("m6a_frozen", "random", "frozen random"),
     ("m6a_finetune", "ssl", "SSL fine-tuned"),
     ("m6a_finetune", "random", "from scratch")],
    schema=["experiment", "init", "series"], orient="row")

LIFTS = [("SSL fine-tuned", "from scratch"),   # a minus b
         ("frozen SSL", "from scratch"),
         ("SSL fine-tuned", "frozen SSL"),
         ("frozen SSL", "frozen random"),
         ("SSL fine-tuned", "tuned from scratch"),
         ("frozen SSL", "tuned from scratch")]

FLOORS = pl.DataFrame({"benchmark": ["5mC", "m6A"], "floor": [FLOOR_5MC, FLOOR_M6A]})
RUNGS = ["1k", "2k", "3k", "5k", "10k", "30k", "50k", "100k", "300k", "500k", "1M", "3M", "5M"]
UP_TO_10K = pl.col("rung_labels") <= 10000
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]


# 1. runs: one row per fine-tune, the selected state on the val3 subset in the benchmark's metric
runs = (pl.read_parquet(RESULTS)
        .filter(pl.col("rule") == "selected")
        .join(SERIES, on=["experiment", "init"])
        .with_columns(pl.col("benchmark").replace_strict({"cpg": "5mC", "m6a": "m6A"}),
                      pl.when(pl.col("benchmark") == "cpg").then("auroc").otherwise("auprc").alias("score"))
        .select("benchmark", "series", "arch", "rung", "rung_labels", "labels_spent", "partition", "score"))
assert runs.height == 4 * 820 + 400 + 4 * 816, runs.height


# 2. levels: mean score of each cell over its replicates
levels = (runs.group_by("benchmark", "series", "arch", "rung", "rung_labels", "labels_spent")
          .agg(pl.col("score").mean().alias("mean"))
          .sort("benchmark", "series", "arch", "rung_labels"))


# 3. lifts: a minus b on each partition, then the mean and the positive pairs of each cell
pairs = []
for a, b in LIFTS:
    runs_a = runs.filter(pl.col("series") == a).rename({"score": "score_a"}).drop("series")
    runs_b = runs.filter(pl.col("series") == b).select("benchmark", "arch", "partition", pl.col("score").alias("score_b"))
    pairs.append(runs_a.join(runs_b, on=["benchmark", "arch", "partition"])
                 .with_columns(pl.lit(a).alias("a"), pl.lit(b).alias("b"),
                               (pl.col("score_a") - pl.col("score_b")).alias("lift")))
pairs = pl.concat(pairs)

lifts = (pairs.group_by("benchmark", "a", "b", "arch", "rung", "rung_labels")
         .agg(pl.col("lift").mean().alias("mean"),
              (pl.col("lift") > 0).sum().alias("n_pos"),
              pl.len().alias("n"))
         .sort("benchmark", "a", "b", "arch", "rung_labels"))


# 4. sign counts: positive pairs per width, for the small rungs and for the large ones;
#    then the total over every width and rung, with the cells whose mean lift is positive
sign_counts = (lifts.group_by("benchmark", "a", "b", "arch")
               .agg(pl.col("n_pos").filter(UP_TO_10K).sum().alias("n_pos_1k_to_10k"),
                    pl.col("n").filter(UP_TO_10K).sum().alias("n_1k_to_10k"),
                    pl.col("n_pos").filter(~UP_TO_10K).sum().alias("n_pos_30k_to_5M"),
                    pl.col("n").filter(~UP_TO_10K).sum().alias("n_30k_to_5M"))
               .sort("benchmark", "a", "b", "arch"))
sign_totals = (lifts.group_by("benchmark", "a", "b")
               .agg(pl.col("n_pos").sum(), pl.col("n").sum(),
                    (pl.col("mean") > 0).sum().alias("cells_pos"), pl.len().alias("cells"))
               .sort("benchmark", "a", "b"))


# 5. rise of the lift over width: mean lift at d768 minus mean lift at d128, for 1k to 10k
widest = lifts.filter(pl.col("arch") == "d768_L8").select("benchmark", "a", "b", "rung", "rung_labels", pl.col("mean").alias("lift_d768"))
narrowest = lifts.filter(pl.col("arch") == "d128_L4").select("benchmark", "a", "b", "rung", pl.col("mean").alias("lift_d128"))
width_rise = (widest.join(narrowest, on=["benchmark", "a", "b", "rung"])
              .filter(UP_TO_10K & (pl.col("b") == "from scratch"))
              .with_columns((pl.col("lift_d768") - pl.col("lift_d128")).alias("rise"))
              .sort("benchmark", "a", "rung_labels")
              .drop("rung_labels"))


# 6. label efficiency: how many labels from scratch has to spend to reach the level a
#    pretrained series has with 1,000 labels. Straight line in log(labels spent) between
#    the two rungs of the from-scratch curve that bracket that level.
#    Empty labels_needed: from scratch is already there at 1k, or never gets there.
label_efficiency = []
for benchmark in ("5mC", "m6A"):
    for arch in ARCHS:
        here = levels.filter((pl.col("benchmark") == benchmark) & (pl.col("arch") == arch))
        scratch = here.filter(pl.col("series") == "from scratch").sort("labels_spent")
        spent, means = scratch["labels_spent"].to_list(), scratch["mean"].to_list()
        for series in ("frozen SSL", "SSL fine-tuned"):
            target = here.filter((pl.col("series") == series) & (pl.col("rung") == "1k"))["mean"][0]
            labels, lower, upper = None, None, None
            for i in range(len(spent) - 1):
                if means[i] < target <= means[i + 1]:
                    share = (target - means[i]) / (means[i + 1] - means[i])
                    labels = math.exp(math.log(spent[i]) + share * math.log(spent[i + 1] / spent[i]))
                    lower, upper = spent[i], spent[i + 1]
                    break
            label_efficiency.append({"benchmark": benchmark, "arch": arch, "series": series, "level_at_1k": target,
                                     "labels_needed": labels, "lower_rung": lower, "upper_rung": upper,
                                     "multiplier": None if labels is None else labels / 1000})
label_efficiency = pl.DataFrame(label_efficiency, schema_overrides={"labels_needed": pl.Float64, "lower_rung": pl.Int64, "upper_rung": pl.Int64, "multiplier": pl.Float64})


# 7. runs at or above the no-model floor, with 1,000 labels
above_floor = (runs.filter(pl.col("rung") == "1k")
               .join(FLOORS, on="benchmark")
               .group_by("benchmark", "series", "arch", "floor")
               .agg((pl.col("score") >= pl.col("floor")).sum().alias("n_above"), pl.len().alias("n"))
               .sort("benchmark", "series", "arch"))

anchors = pl.DataFrame({"anchor": ["5mC floor, val3 AUROC", "m6A floor, val3 AUPR", "m6A reference CNN, val3 AUPR"],
                        "value": [FLOOR_5MC, FLOOR_M6A, REFERENCE_M6A]})


# 8. levels and lifts are written wide: one row per cell's series and width, one column per rung
levels_wide = (levels.pivot(on="rung", index=["benchmark", "series", "arch"], values="mean")
               .select("benchmark", "series", "arch", *RUNGS)
               .sort("benchmark", "series", "arch"))
lifts_wide = (lifts.pivot(on="rung", index=["benchmark", "a", "b", "arch"], values="mean")
              .select("benchmark", "a", "b", "arch", *RUNGS)
              .sort("benchmark", "a", "b", "arch"))

files = {
    "levels.csv": levels_wide,
    "lifts.csv": lifts_wide,
    "sign_counts.csv": sign_counts,
    "sign_totals.csv": sign_totals,
    "width_rise.csv": width_rise,
    "label_efficiency.csv": label_efficiency,
    "above_floor.csv": above_floor,
    "anchors.csv": anchors,
}
pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(250)
for name, frame in files.items():
    frame.with_columns(pl.col(pl.Float64).round(4)).write_csv(OUT / name)
    print(name)
    print(frame)
print(f"wrote {len(files)} csv files to {OUT}")
