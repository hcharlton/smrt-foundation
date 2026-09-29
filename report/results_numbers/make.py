"""Every statistic the manuscript quotes, computed in one place.

Input: one row per fine-tune run (the two collected parquets) and the no-model floors.
Output: one csv per kind of statistic, beside this script.

Words used below
  run        one fine-tune, scored once on val3 with its val2-selected checkpoint.
             5mC score = AUROC on 1,000,000 class-balanced rows.
             m6A score = AUPR at natural prevalence on the full split.
  replicate  rep r = label chunk r and seed 42 + r. Every width and every series
             uses the same chunk for the same r. There are 5 replicates at 1k and
             5k, 3 at 10k, and 1 at 100k and 8M.
  cell       one series at one width and one train size.
  lift       score of series a minus score of series b in the same replicate.

Files written
  levels.csv            mean score of a cell over its replicates; one column per train size
  lifts.csv             mean lift of a cell over its replicates; one column per train size
  sign_counts.csv       per width: how many pairs have a positive lift, for 1k to 10k and for 100k and 8M
  sign_totals.csv       the same count over every width and train size
  width_rise.csv        5mC: mean lift at d768 minus mean lift at d128, for 1k, 5k and 10k
  label_efficiency.csv  labels from scratch needs to reach the level a pretrained series has at 1k
  above_floor.csv       runs with 1,000 labels that score at or above the no-model floor
  anchors.csv           the floors and the m6A reference model

Limits of the numbers
  Pairs from different widths share their label chunks, so a count over 60 pairs is
  a description, not a test. Means are never taken across widths. At 100k and 8M a
  mean is a single run.

  python report/results_numbers/make.py
"""

import json
import math
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

RUNS_5MC = ROOT / "data/02_analysis/ft_metrics.parquet"
RUNS_M6A = ROOT / "data/02_analysis/pred_metrics.parquet"
FLOOR_5MC = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]
FLOOR_M6A = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]
REFERENCE_M6A = json.loads((ROOT / "analysis/m6a_pilot_vs_floor/stats.json").read_text())["reference_cnn"]["aupr"]

SERIES = pl.DataFrame(
    [("5mC", "finetune_frozen_full_cpgv3", "ssl_58_best", "frozen SSL"),
     ("5mC", "finetune_frozen_full_cpgv3", "random", "frozen random"),
     ("5mC", "finetune_stable_joint_cpgv3", "ssl_58_best", "SSL fine-tuned"),
     ("5mC", "finetune_stable_joint_cpgv3", "random", "from scratch"),
     ("m6A", "m6a_frozen_full", "ssl_58_best", "frozen SSL"),
     ("m6A", "m6a_frozen_full", "random", "frozen random"),
     ("m6A", "m6a_stable_joint", "ssl_58_best", "SSL fine-tuned"),
     ("m6A", "m6a_stable_joint", "random", "from scratch")],
    schema=["benchmark", "experiment", "init_name", "series"], orient="row")

LIFTS = [("SSL fine-tuned", "from scratch"),   # a minus b
         ("frozen SSL", "from scratch"),
         ("SSL fine-tuned", "frozen SSL"),
         ("frozen SSL", "frozen random")]

FLOORS = pl.DataFrame({"benchmark": ["5mC", "m6A"], "floor": [FLOOR_5MC, FLOOR_M6A]})
SIZE_NAMES = {"1000": "1k", "5000": "5k", "10000": "10k", "100000": "100k", "8000000": "8M"}
UP_TO_10K = pl.col("size") <= 10000
KEEP = ["benchmark", "series", "arch", "size", "rep", "score"]


# 1. runs: one row per fine-tune
runs_5mc = (pl.read_parquet(RUNS_5MC)
            .join(SERIES.filter(pl.col("benchmark") == "5mC"), on=["experiment", "init_name"])
            .with_columns(pl.col("test_auroc").alias("score"))
            .select(KEEP))
runs_m6a = (pl.read_parquet(RUNS_M6A)
            .filter((pl.col("split") == "val3") & pl.col("natural"))
            .join(SERIES.filter(pl.col("benchmark") == "m6A"), on=["experiment", "init_name"])
            .with_columns(pl.col("auprc").alias("score"))
            .select(KEEP))
runs = pl.concat([runs_5mc, runs_m6a])


# 2. levels: mean score of each cell over its replicates
levels = (runs.group_by("benchmark", "series", "arch", "size")
          .agg(pl.col("score").mean().alias("mean"))
          .sort("benchmark", "series", "arch", "size"))


# 3. lifts: a minus b inside each replicate, then the mean and the positive pairs of each cell
pairs = []
for a, b in LIFTS:
    runs_a = runs.filter(pl.col("series") == a).rename({"score": "score_a"}).drop("series")
    runs_b = runs.filter(pl.col("series") == b).rename({"score": "score_b"}).drop("series")
    pairs.append(runs_a.join(runs_b, on=["benchmark", "arch", "size", "rep"])
                 .with_columns(pl.lit(a).alias("a"), pl.lit(b).alias("b"),
                               (pl.col("score_a") - pl.col("score_b")).alias("lift")))
pairs = pl.concat(pairs)

lifts = (pairs.group_by("benchmark", "a", "b", "arch", "size")
         .agg(pl.col("lift").mean().alias("mean"),
              (pl.col("lift") > 0).sum().alias("n_pos"),
              pl.len().alias("n"))
         .sort("benchmark", "a", "b", "arch", "size"))


# 4. sign counts: positive pairs per width, for the small train sizes and for the two large ones;
#    then the total over every width and train size
sign_counts = (lifts.group_by("benchmark", "a", "b", "arch")
               .agg(pl.col("n_pos").filter(UP_TO_10K).sum().alias("n_pos_1k_to_10k"),
                    pl.col("n").filter(UP_TO_10K).sum().alias("n_1k_to_10k"),
                    pl.col("n_pos").filter(~UP_TO_10K).sum().alias("n_pos_100k_and_8M"),
                    pl.col("n").filter(~UP_TO_10K).sum().alias("n_100k_and_8M"))
               .sort("benchmark", "a", "b", "arch"))
sign_totals = (lifts.group_by("benchmark", "a", "b")
               .agg(pl.col("n_pos").sum(), pl.col("n").sum())
               .sort("benchmark", "a", "b"))


# 5. rise of the lift over width (5mC): mean lift at d768 minus mean lift at d128, for 1k, 5k and 10k
widest = lifts.filter(pl.col("arch") == "d768_L8").select("benchmark", "a", "b", "size", pl.col("mean").alias("lift_d768"))
narrowest = lifts.filter(pl.col("arch") == "d128_L4").select("benchmark", "a", "b", "size", pl.col("mean").alias("lift_d128"))
width_rise = (widest.join(narrowest, on=["benchmark", "a", "b", "size"])
              .filter(UP_TO_10K & (pl.col("b") == "from scratch") & (pl.col("benchmark") == "5mC"))
              .with_columns((pl.col("lift_d768") - pl.col("lift_d128")).alias("rise"))
              .sort("a", "size"))


# 6. label efficiency: how many labels from scratch needs to reach the level a
#    pretrained series has with 1,000 labels. Straight line in log(labels) between
#    the two rungs of the from-scratch curve that bracket that level.
#    Empty labels_needed: from scratch is already there at 1k, or never gets there.
label_efficiency = []
for benchmark in ("5mC", "m6A"):
    for arch in ("d128_L4", "d256_L8", "d512_L8", "d768_L8"):
        here = levels.filter((pl.col("benchmark") == benchmark) & (pl.col("arch") == arch))
        scratch = here.filter(pl.col("series") == "from scratch").sort("size")
        sizes, means = scratch["size"].to_list(), scratch["mean"].to_list()
        for series in ("frozen SSL", "SSL fine-tuned"):
            target = here.filter((pl.col("series") == series) & (pl.col("size") == 1000))["mean"][0]
            labels, lower, upper = None, None, None
            for i in range(len(sizes) - 1):
                if means[i] < target <= means[i + 1]:
                    share = (target - means[i]) / (means[i + 1] - means[i])
                    labels = math.exp(math.log(sizes[i]) + share * math.log(sizes[i + 1] / sizes[i]))
                    lower, upper = sizes[i], sizes[i + 1]
                    break
            label_efficiency.append({"benchmark": benchmark, "arch": arch, "series": series, "level_at_1k": target,
                                     "labels_needed": labels, "lower_rung": lower, "upper_rung": upper,
                                     "multiplier": None if labels is None else labels / 1000})
label_efficiency = pl.DataFrame(label_efficiency)


# 7. runs at or above the no-model floor, with 1,000 labels
above_floor = (runs.filter(pl.col("size") == 1000)
               .join(FLOORS, on="benchmark")
               .group_by("benchmark", "series", "floor")
               .agg((pl.col("score") >= pl.col("floor")).sum().alias("n_above"), pl.len().alias("n"))
               .sort("benchmark", "series"))

anchors = pl.DataFrame({"anchor": ["5mC floor, val3 AUROC", "m6A floor, val3 AUPR", "m6A reference CNN, val3 AUPR"],
                        "value": [FLOOR_5MC, FLOOR_M6A, REFERENCE_M6A]})


# 8. levels and lifts are written wide: one row per cell's series and width, one column per train size
levels_wide = (levels.filter(pl.col("series") != "frozen random")
               .pivot(on="size", index=["benchmark", "series", "arch"], values="mean", sort_columns=True)
               .rename(SIZE_NAMES)
               .sort("benchmark", "series", "arch"))
lifts_wide = (lifts.pivot(on="size", index=["benchmark", "a", "b", "arch"], values="mean", sort_columns=True)
              .rename(SIZE_NAMES)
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
for name, frame in files.items():
    frame.with_columns(pl.col(pl.Float64).round(3)).write_csv(OUT / name)
print(f"wrote {len(files)} csv files to {OUT}")
