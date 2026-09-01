"""SSL-minus-random finetuning gap on m6A, per train size: the m6A analogue
of the CpG lift curve. Metrics from the pilot's natural-prevalence
preds_val3.parquet dumps (full val3, 12.9% pos); balanced dumps are skipped,
and a size appears only when both inits have a dump. Gap > 0 = SSL ahead.
Single-run per point by design: dumps exist only for rep 0, so replicate
spread is not visible here - see the fteval-based collection parquet.

  python report/m6a_pilot_gap/plot.py
"""

from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXP = ROOT / "scripts/experiments/m6a_grid_2_2"  # renamed from m6a_pilot_2_2

scores = {}
for p in sorted(EXP.glob("*/d768_L8/n*/preds_val3.parquet")):
    init, n = p.parts[-4], int(p.parts[-2][1:])
    df = pl.scan_parquet(p).select("label", "prob").collect()
    y, s = df["label"].to_numpy(), df["prob"].to_numpy()
    if 0.35 < y.mean() < 0.65:  # balanced dump: not commensurable, skip
        print(f"skip {init}/n{n}: balanced dump")
        continue
    scores[(init, n)] = {"AUPR": average_precision_score(y, s),
                         "AUROC": roc_auc_score(y, s)}
    print(f"{init}/n{n}: AUPR {scores[(init, n)]['AUPR']:.4f} "
          f"AUROC {scores[(init, n)]['AUROC']:.4f}")

ns = sorted({n for _, n in scores
             if ("random", n) in scores and ("ssl_58_best", n) in scores})
gaps = pl.DataFrame([
    {"n": n, "metric": m,
     "gap": scores[("ssl_58_best", n)][m] - scores[("random", n)][m]}
    for n in ns for m in ("AUPR", "AUROC")])
print(gaps)

base = alt.Chart(gaps).encode(
    alt.X("n:Q", title="train size", scale=alt.Scale(type="log", padding=24),
          axis=alt.Axis(values=ns, format="~s")),
    alt.Y("gap:Q", title="ssl_58_best - random"),
    alt.Color("metric:N", title=None,
              scale=alt.Scale(domain=["AUPR", "AUROC"],
                              range=["#1f77b4", "#ff7f0e"]),
              legend=alt.Legend(orient="bottom")),
)
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(
    strokeDash=[4, 4], color="gray").encode(y="y:Q")
chart = (zero + base.mark_line(point=True)
         + base.mark_text(dy=-11, fontSize=9).encode(
             text=alt.Text("gap:Q", format="+.4f"))
).properties(
    title=alt.TitleParams("m6A finetuning gap: SSL init minus random",
                          subtitle="d768_L8, full val3 at natural prevalence; "
                                   "> 0 = SSL ahead"),
    width=420, height=280,
).configure_axis(grid=True)

chart.save(str(OUT / "m6a_pilot_gap.svg"))
chart.save(str(OUT / "m6a_pilot_gap.png"), ppi=150)
print(f"wrote {OUT}/m6a_pilot_gap.svg/.png")
