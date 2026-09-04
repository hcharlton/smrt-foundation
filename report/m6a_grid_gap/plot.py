"""SSL-minus-random val3 AUPR gap vs train size, per architecture.

The m6A counterpart of report/5mc_grid_gap, on the full m6a_grid_2_2 grid
(4 archs x 2 inits x 5 sizes). Each benchmark's gap figure reads its own
pre-registered val3 endpoint artifact: 5mC reads the fteval rows; here the
endpoints are AUPR at natural prevalence on FULL val3 from the
preds_val3.parquet dumps (methodology 2026-08-27/28; fteval's balanced
AUPR is barred from m6A tables). A dump whose positive rate looks balanced
(0.35-0.65) is skipped with a note; a (arch, size) gap is emitted only
when BOTH inits have a dump. Dashed rule at zero.

Single-run per cell by design: prediction dumps exist only for rep 0, so
there are no whiskers here (unlike the replicate-aware 5mc_grid_gap); the
m6A replicate spread lives in the fteval collection
(data/02_analysis/ft_metrics.parquet) as a run-stability measure.
report/m6a_pilot_gap stays the pilot-era d768-only figure (AUPR + AUROC);
this one is the per-arch grid view.

Outputs (m6a_grid_gap.svg / .png, stats.json) land beside this script.

  python report/m6a_grid_gap/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
EXP = ROOT / "scripts/experiments/m6a_grid_2_2"


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split("_")[0].lstrip("d")))


scores = {}
for p in sorted(EXP.glob("*/*/n*/preds_val3.parquet")):
    init, arch, n = p.parts[-4], p.parts[-3], int(p.parts[-2][1:])
    df = pl.scan_parquet(p).select("label", "prob").collect()
    y, s = df["label"].to_numpy(), df["prob"].to_numpy()
    if 0.35 < y.mean() < 0.65:  # balanced dump: not commensurable, skip
        print(f"skip {init}/{arch}/n{n}: balanced dump")
        continue
    scores[(init, arch, n)] = average_precision_score(y, s)
if not scores:
    raise SystemExit(f"no natural-prevalence dumps under {EXP}/*/*/n*/")

gaps = pl.DataFrame([
    {"arch": arch, "size": n,
     "gap": scores[("ssl_58_best", arch, n)] - scores[("random", arch, n)]}
    for (init, arch, n) in scores if init == "random"
    and ("ssl_58_best", arch, n) in scores
]).sort(["arch", "size"])
sizes = sorted(gaps["size"].unique())
order = arch_order(gaps["arch"].unique())
print(gaps.with_columns(pl.col("gap").round(4)))

zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(
    strokeDash=[5, 4], color="#9c9c9c").encode(y="y:Q")
lines = (
    alt.Chart(gaps)
    .mark_line(point=True)
    .encode(
        alt.X("size:Q").scale(type="log")
           .axis(values=sizes, format="~s", labelAngle=-35)
           .title("labelled training examples"),
        alt.Y("gap:Q").title("AUPR gap (ssl_58_best - random), full val3"),
        alt.Color("arch:N", sort=order).title("architecture"),
        tooltip=["arch", "size", alt.Tooltip("gap:Q", format=".4f")],
    )
)
chart = (
    alt.layer(zero, lines)
    .properties(width=360, height=280,
                title="m6A: SSL lift vs labelled data size")
)
for ext in ("svg", "png"):
    chart.save(OUT_DIR / f"m6a_grid_gap.{ext}")
    print(f"saved m6a_grid_gap.{ext}")
stats = {"source": str(EXP.relative_to(ROOT)) + "/*/*/n*/preds_val3.parquet",
         "metric": "AUPR gap at natural prevalence on full val3 "
                   "(preds_val3 dumps; fteval balanced AUPR barred)",
         "replicates": "single run per cell (rep-0 dumps only); replicate "
                       "spread lives in the fteval collection",
         "rows": gaps.to_dicts()}
(OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
print("saved stats.json")
