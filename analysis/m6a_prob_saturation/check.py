"""Is the collected m6A endpoint lowered by ties in the stored probability column?

One hypothesis: scripts/pred_collect.py ranked each dump by its `prob` column (until 2026-09-29; it ranks by
logit since), which scripts/predict.py writes as a
float32 sigmoid of the logit; in float32 1 + exp(-x) rounds to 1 for x >= 24 ln 2 = 16.64, so every row with a
logit above that carries prob = 1.0 exactly and the ranking inside that group is lost. average_precision_score
treats a tie group as one threshold, so the precision of the whole group is assigned to all of its recall; AUPR is
top-weighted and drops, AUROC barely moves. A confident model (a long-trained or memorised checkpoint, a
fine-tuned encoder at 1k) has most of its positives in the group. The `logit` column of the same dump is not
affected. Found 2026-09-29 while building the by-strand test of analysis/m6a_strand_view_alignment.

Per natural-prevalence val3 dump of the two manuscript arms (m6a_stable_joint, m6a_frozen_full; the dump paths are
the `path` column of data/02_analysis/pred_metrics.parquet): AUPR and AUROC ranked by prob and by logit, which
of the two the collected value reproduces (prob in the run of 2026-09-29 13:20 that measured the defect, logit
once the collector is fixed), the share of rows and of positives with prob = 1.0, the largest logit. Then the
Fig 3 levels (mean over replicates per series, architecture and rung) under both rankings and the paired lifts'
sign counts under both. Nothing here replaces pred_metrics.parquet: this is the measurement of the defect.

Outputs saturation.parquet (one row per dump) and stats.json beside this script. CPU, 8 workers, about 5 min.
gwf target analysis_m6a_prob_saturation.
"""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
ARMS = ["m6a_stable_joint", "m6a_frozen_full"]
SERIES = {("m6a_frozen_full", "ssl_58_best"): "frozen SSL", ("m6a_frozen_full", "random"): "frozen random",
          ("m6a_stable_joint", "ssl_58_best"): "SSL fine-tuned", ("m6a_stable_joint", "random"): "from scratch"}
LIFTS = {"frozen SSL minus from scratch": ("frozen SSL", "from scratch"), "SSL fine-tuned minus from scratch": ("SSL fine-tuned", "from scratch"),
         "frozen SSL minus frozen random": ("frozen SSL", "frozen random")}
SATURATION_LOGIT = 24 * np.log(2)  # float32: 1 + exp(-x) rounds to 1 from here on
MOVED = 0.001  # a dump counts as affected when its AUPR moves by more than this
WORKERS = 8


def dump_row(path):
    d = pl.read_parquet(path, columns=["label", "logit", "prob"])
    y, logit, prob = d["label"].to_numpy(), d["logit"].to_numpy().astype(np.float64), d["prob"].to_numpy().astype(np.float64)
    return {"path": path, "aupr_prob": float(average_precision_score(y, prob)), "aupr_logit": float(average_precision_score(y, logit)),
            "auroc_prob": float(roc_auc_score(y, prob)), "auroc_logit": float(roc_auc_score(y, logit)),
            "share_rows_prob_is_1": float((prob == 1.0).mean()), "share_positives_prob_is_1": float((prob[y == 1] == 1.0).mean()),
            "logit_max": float(logit.max())}


if __name__ == "__main__":
    collected = (pl.scan_parquet(PRED_METRICS)
                 .filter(pl.col("experiment").is_in(ARMS) & (pl.col("split") == "val3") & pl.col("natural"))
                 .select("experiment", "init_name", "arch", "size", "rep", "step", pl.col("auprc").alias("aupr_collected"), "path").collect())
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        measured = pl.DataFrame(list(pool.map(dump_row, collected["path"].to_list(), chunksize=1)))
    series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
    dumps = (collected.join(measured, on="path").join(series, on=["experiment", "init_name"])
             .with_columns((pl.col("aupr_logit") - pl.col("aupr_prob")).alias("aupr_logit_minus_prob"),
                           (pl.col("auroc_logit") - pl.col("auroc_prob")).alias("auroc_logit_minus_prob"))
             .sort("series", "arch", "size", "rep"))
    collected_is = [r for r in ("prob", "logit") if (dumps[f"aupr_{r}"] - dumps["aupr_collected"]).abs().max() < 1e-9]
    assert len(collected_is) == 1, f"the collected AUPR reproduces {collected_is or 'neither ranking'}"
    dumps.write_parquet(OUT / "saturation.parquet")

    levels = (dumps.group_by("series", "arch", "size")
              .agg(pl.len().alias("reps"), pl.col("aupr_prob").mean(), pl.col("aupr_logit").mean(),
                   pl.col("share_positives_prob_is_1").max().alias("max_share_positives_prob_is_1"))
              .with_columns((pl.col("aupr_logit") - pl.col("aupr_prob")).alias("aupr_logit_minus_prob")).sort("series", "arch", "size"))
    lifts = {}
    for name, (a, b) in LIFTS.items():
        pair = (dumps.filter(pl.col("series") == a).select("arch", "size", "rep", pl.col("aupr_prob").alias("a_prob"), pl.col("aupr_logit").alias("a_logit"))
                .join(dumps.filter(pl.col("series") == b).select("arch", "size", "rep", pl.col("aupr_prob").alias("b_prob"), pl.col("aupr_logit").alias("b_logit")),
                      on=["arch", "size", "rep"]))
        lifts[name] = {"pairs": pair.height,
                       "positive_ranked_by_prob": int((pair["a_prob"] > pair["b_prob"]).sum()), "positive_ranked_by_logit": int((pair["a_logit"] > pair["b_logit"]).sum()),
                       "by_cell": (pair.group_by("arch", "size").agg((pl.col("a_prob") - pl.col("b_prob")).mean().alias("lift_prob"),
                                                                     (pl.col("a_logit") - pl.col("b_logit")).mean().alias("lift_logit"))
                                   .sort("arch", "size").to_dicts())}
    affected = dumps.filter(pl.col("aupr_logit_minus_prob").abs() > MOVED)
    stats = {
        "hypothesis": "the collected m6A AUPR is lowered by ties at prob = 1.0 in the float32 prob column; ranking by logit removes them",
        "sources": {"pred_metrics": str(PRED_METRICS.relative_to(ROOT)), "arms": ARMS},
        "saturation_logit_float32": float(SATURATION_LOGIT),
        "collected_value_is_ranked_by": collected_is[0],
        "dumps": dumps.height,
        "dumps_with_any_row_at_prob_1": int((dumps["share_rows_prob_is_1"] > 0).sum()),
        "dumps_moved_by_more_than_0.001_aupr": affected.height,
        "moved_by_series": {r["series"]: r["len"] for r in affected.group_by("series").len().sort("series").to_dicts()},
        "moved_by_size": {str(r["size"]): r["len"] for r in affected.group_by("size").len().sort("size").to_dicts()},
        "largest_moves": (dumps.sort("aupr_logit_minus_prob", descending=True).head(15)
                          .select("series", "arch", "size", "rep", "step", "aupr_prob", "aupr_logit", "aupr_logit_minus_prob",
                                  "auroc_logit_minus_prob", "share_positives_prob_is_1", "logit_max").to_dicts()),
        "levels": levels.to_dicts(),
        "lifts": lifts,
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{dumps.height} dumps, the collected value is the {collected_is[0]} ranking; {stats['dumps_with_any_row_at_prob_1']} with rows at "
          f"prob = 1.0, {affected.height} moved by more than {MOVED} AUPR")
    print(dumps.sort("aupr_logit_minus_prob", descending=True).head(15)
          .select("series", "arch", "size", "rep", "aupr_prob", "aupr_logit", "share_positives_prob_is_1"))
    for name, l in lifts.items():
        print(f"{name}: positive in {l['positive_ranked_by_prob']} of {l['pairs']} pairs ranked by prob, {l['positive_ranked_by_logit']} ranked by logit")
    print(f"wrote {OUT}/saturation.parquet and stats.json")
