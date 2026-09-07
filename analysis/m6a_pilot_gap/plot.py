"""SSL-minus-random finetuning gap on m6A, per train size: the m6A analogue
of the CpG lift curve, pilot-era d768_L8 only by design. Metrics are AUPR
and AUROC at natural prevalence on full val3 (12.9% pos), read since
2026-09-07 from data/02_analysis/pred_metrics.parquet (scripts/pred_collect.py
over the m6a_grid_2_2 dumps; non-natural dumps skipped). A size appears only
when both inits have a dump at the same rep; the gap is paired per rep, and
sizes with several reps draw the mean with min-max whiskers. Gap > 0 = SSL
ahead.

  python analysis/m6a_pilot_gap/plot.py
"""

import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
EXPERIMENT, ARCH = "m6a_grid_2_2", "d768_L8"

if not PRED_METRICS.exists():
    sys.exit(f"{PRED_METRICS} absent - run pred_collect first")
pm = (pl.read_parquet(PRED_METRICS)
        .filter((pl.col("split") == "val3") & (pl.col("experiment") == EXPERIMENT)
                & (pl.col("arch") == ARCH) & pl.col("natural")))
if pm.is_empty():
    sys.exit(f"no natural-prevalence {ARCH} dumps for {EXPERIMENT} in {PRED_METRICS}")
per_rep = pl.concat([
    (pm.pivot(values=col, index=["size", "rep"], on="init_name")
       .filter(pl.col("ssl_58_best").is_not_null() & pl.col("random").is_not_null())
       .select(pl.col("size").alias("n"), "rep", pl.lit(label).alias("metric"),
               (pl.col("ssl_58_best") - pl.col("random")).alias("gap")))
    for col, label in (("auprc", "AUPR"), ("auroc", "AUROC"))
]).sort(["metric", "n", "rep"])
gaps = (per_rep.group_by(["n", "metric"])
               .agg(pl.col("gap").mean().alias("gap"), pl.col("gap").min().alias("gap_min"),
                    pl.col("gap").max().alias("gap_max"), (pl.col("gap") > 0).sum().alias("n_pos"),
                    pl.len().alias("n_reps"))
               .sort(["metric", "n"]))
ns = sorted(gaps["n"].unique())
print(gaps.with_columns(pl.col("gap").round(4)))

base = alt.Chart(gaps).encode(
    alt.X("n:Q", title="train size", scale=alt.Scale(type="log", padding=24),
          axis=alt.Axis(values=ns, format="~s")),
    alt.Y("gap:Q", title="ssl_58_best - random"),
    alt.Color("metric:N", title=None,
              scale=alt.Scale(domain=["AUPR", "AUROC"], range=["#1f77b4", "#ff7f0e"]),
              legend=alt.Legend(orient="bottom")),
)
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
replicated = gaps.filter(pl.col("n_reps") > 1)
whiskers = alt.Chart(replicated).mark_rule(strokeWidth=1.6).encode(
    alt.X("n:Q"), alt.Y("gap_min:Q"), alt.Y2("gap_max:Q"), alt.Color("metric:N", legend=None))
layers = [zero, base.mark_line(point=True),
          base.mark_text(dy=-11, fontSize=9).encode(text=alt.Text("gap:Q", format="+.4f"))]
if replicated.height:
    layers.insert(1, whiskers)
chart = alt.layer(*layers).properties(
    title=alt.TitleParams("m6A finetuning gap: SSL init minus random",
                          subtitle=f"{ARCH}, full val3 at natural prevalence; > 0 = SSL ahead; "
                                   "whiskers = min-max over reps where replicated"),
    width=420, height=280,
).configure_axis(grid=True)

chart.save(str(OUT / "m6a_pilot_gap.svg"))
chart.save(str(OUT / "m6a_pilot_gap.png"), ppi=150)
print(f"wrote {OUT}/m6a_pilot_gap.svg/.png")
