"""Supplementary Table 1: every cell of both benchmarks, all three arms.

One row per (benchmark, arm, architecture, train size): mean and sd of the
val3 endpoint per init, the paired SSL-minus-random lift (both inits share the
label chunk and seed within a replicate), and the sign count. Arms: frozen
readout and end-to-end (stable); the early-stopped arm is superseded and not
tabulated (methodology 2026-09-28). The stable arm's within-arm block is
Fig 2b / Fig 3c. 5mC rows are the corrected-store arms (cpg_{pos,neg}_v3.memmap;
the v2-store table is kept in report_v2/) and use the val3 AUROC from
data/02_analysis/ft_metrics.parquet; m6A rows use the natural-prevalence val3
AUPR from data/02_analysis/pred_metrics.parquet and are omitted with a note
until that parquet exists (the balanced fteval metric is never used for m6A).
A cross-arm block pairs frozen SSL against the stable arm's from scratch on
both benchmarks (Fig 2a / Fig 3b). Cells listed in FOOTNOTES get a
bracketed marker and a note under their block in the markdown only; the csv
is unmarked. Writes st1_endpoints.csv and st1_endpoints.md beside this script.

  python report/endpoints/make_tables.py
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FT_METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
ARMS = {  # experiment -> (benchmark, arm); 5mC = the corrected-store arms (cpg_{pos,neg}_v3.memmap)
    "finetune_frozen_full_cpgv3": ("5mC", "frozen readout"),
    "finetune_stable_joint_cpgv3": ("5mC", "end-to-end (stable)"),
    "m6a_frozen_full": ("m6A", "frozen readout"),
    "m6a_stable_joint": ("m6A", "end-to-end (stable)"),
}
FROM_SCRATCH_ARM = "end-to-end (stable)"  # the from-scratch baseline of Figs 1c, 2 and 3
FOOTNOTES = {  # (benchmark, arm, arch, size) -> note under the block, marked on the random / from-scratch cell and the lift (md only)
    ("m6A", "end-to-end (stable)", "d512_L8", 100000):
        "random d512_L8 at 100,000 (single run): the val2-accuracy-selected checkpoint is a memorised model (0.911 AUPR); "
        "its AUROC-selected sibling (step 1,302 of 11,760) scores 0.9945 vs 0.9910 balanced val2 AUROC and has no "
        "natural-prevalence dump. Drawn hollow in Fig 3.",
    ("m6A", "frozen SSL vs from scratch (stable)", "d512_L8", 100000):
        "from scratch d512_L8 at 100,000 is the accuracy-selection artifact noted under the m6A end-to-end (stable) block; "
        "drawn hollow in Fig 3.",
}
ARCH_ORDER = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]

arms = pl.DataFrame([{"experiment": e, "benchmark": b, "arm": a} for e, (b, a) in ARMS.items()])
runs = [pl.read_parquet(FT_METRICS).join(arms.filter(pl.col("benchmark") == "5mC"), on="experiment")
          .select("benchmark", "arm", "arch", "size", "rep", "init_name", pl.col("test_auroc").alias("value"), pl.lit("val3 AUROC").alias("metric"))]
if PRED_METRICS.exists():
    runs.append(pl.read_parquet(PRED_METRICS).filter((pl.col("split") == "val3") & pl.col("natural"))
                  .join(arms.filter(pl.col("benchmark") == "m6A"), on="experiment")
                  .select("benchmark", "arm", "arch", "size", "rep", "init_name", pl.col("auprc").alias("value"), pl.lit("val3 AUPR (natural prevalence)").alias("metric")))
else:
    print(f"note: {PRED_METRICS} absent, m6A rows omitted")
runs = pl.concat(runs)


def summarise(df, a, b, keys):
    """Per-cell mean/sd/n of series a and b plus the paired a - b lift."""
    wide = df.pivot(on="series", index=keys + ["rep"], values="value").drop_nulls()
    levels = df.group_by(keys + ["series"]).agg(pl.col("value").mean().alias("mean"), pl.col("value").std().alias("sd"), pl.len().alias("n"))
    out = (levels.filter(pl.col("series") == a).drop("series").rename({"mean": "a_mean", "sd": "a_sd", "n": "a_n"})
           .join(levels.filter(pl.col("series") == b).drop("series").rename({"mean": "b_mean", "sd": "b_sd", "n": "b_n"}), on=keys)
           .join(wide.with_columns((pl.col(a) - pl.col(b)).alias("lift")).group_by(keys)
                 .agg(pl.col("lift").mean().alias("lift_mean"), pl.col("lift").std().alias("lift_sd"),
                      (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_pairs")), on=keys))
    return out.with_columns(pl.lit(a).alias("a"), pl.lit(b).alias("b"))


keys = ["benchmark", "arm", "metric", "arch", "size"]
within = summarise(runs.with_columns(pl.col("init_name").alias("series")), "ssl_58_best", "random", keys)
cross = summarise(  # both benchmarks: frozen SSL against the stable arm's random init, paired on chunk + seed
    runs.filter(((pl.col("arm") == "frozen readout") & (pl.col("init_name") == "ssl_58_best"))
                | ((pl.col("arm") == FROM_SCRATCH_ARM) & (pl.col("init_name") == "random")))
    .with_columns(pl.when(pl.col("arm") == "frozen readout").then(pl.lit("frozen SSL")).otherwise(pl.lit("from scratch")).alias("series"),
                  pl.lit("frozen SSL vs from scratch (stable)").alias("arm")),
    "frozen SSL", "from scratch", keys)
table = (pl.concat([within, cross])
         .with_columns(pl.col("arch").replace_strict({a: i for i, a in enumerate(ARCH_ORDER)}, return_dtype=pl.Int64).alias("arch_rank"))
         .sort("benchmark", "arm", "arch_rank", "size").drop("arch_rank")
         .select("benchmark", "arm", "metric", "arch", "size", "a", "a_mean", "a_sd", "a_n", "b", "b_mean", "b_sd", "b_n",
                 "lift_mean", "lift_sd", "n_pos", "n_pairs"))
table.write_csv(OUT / "st1_endpoints.csv")


def cell(mean, sd):
    return f"{mean:.4f}" if sd is None else f"{mean:.4f} +- {sd:.4f}"


lines = []
for (benchmark, arm, metric), block in table.group_by(["benchmark", "arm", "metric"], maintain_order=True):
    a, b = block["a"][0], block["b"][0]
    lines += [f"## {benchmark}, {arm} ({metric})", "",
              f"| arch | n | {a} | {b} | {a} - {b} | positive / pairs |", "|---|---|---|---|---|---|"]
    notes = []
    for r in block.iter_rows(named=True):
        mark = ""
        if (benchmark, arm, r["arch"], r["size"]) in FOOTNOTES:
            mark = f" [{chr(97 + len(notes))}]"
            notes.append(f"{mark.strip()} {FOOTNOTES[(benchmark, arm, r['arch'], r['size'])]}")
        lines.append(f"| {r['arch']} | {r['size']:,} | {cell(r['a_mean'], r['a_sd'])} | {cell(r['b_mean'], r['b_sd'])}{mark} "
                     f"| {cell(r['lift_mean'], r['lift_sd'])}{mark} | {r['n_pos']}/{r['n_pairs']} |")
    lines += ([""] + notes if notes else []) + [""]
(OUT / "st1_endpoints.md").write_text("\n".join(lines))
print(f"{table.height} rows -> {OUT}/st1_endpoints.csv, st1_endpoints.md")
print(table.filter(pl.col("size") == 1000).select("benchmark", "arm", "arch", "a", "b", pl.col("lift_mean").round(4), "n_pos", "n_pairs"))
