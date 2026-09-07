"""SSL-minus-random val3 AUPR gap vs train size, per architecture.

The m6A counterpart of analysis/5mc_grid_gap. Each benchmark's gap figure
reads its own pre-registered val3 endpoint artifact: 5mC reads the fteval
rows; here the endpoints are AUPR at natural prevalence on FULL val3
(methodology 2026-08-27/28; fteval's balanced AUPR is barred from m6A
tables), read since 2026-09-07 from the collection parquet
data/02_analysis/pred_metrics.parquet (scripts/pred_collect.py over the
preds_val3 dumps, one row per dump with provenance). Fixed path, no glob.
Dumps flagged non-natural (positive rate inside 0.35-0.65) are skipped with
a note; a gap needs BOTH inits at the same (arch, size, rep).

Replicates (2026-09-04 retrofit): the gap is PAIRED per replicate - both
inits at rep r train on the same disjoint chunk - so cells with several
reps draw the mean gap with min-max whiskers and faint per-rep points, and
the stats carry sd and sign consistency (n_pos of n_reps).

Recipes: one panel per recipe, same y. Left, the landed joint recipe
(m6a_grid_2_2); right, the full-budget frozen readout (m6a_frozen_full,
2026-09-04) once its dumps have landed, where the paired gap is a pure
feature-quality comparison. analysis/m6a_pilot_gap stays the pilot-era
d768-only figure (AUPR + AUROC); this one is the per-arch grid view.

Outputs (m6a_grid_gap.svg / .png, stats.json) land beside this script.

  python analysis/m6a_grid_gap/plot.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
RECIPES = {  # panel title -> experiment, drawn left to right
    "joint (m6a_grid_2_2)": "m6a_grid_2_2",
    "frozen readout, full budget (m6a_frozen_full)": "m6a_frozen_full",
}


def arch_order(archs):
    return sorted(archs, key=lambda a: int(a.split("_")[0].lstrip("d")))


def paired_gaps(pm, recipe, experiment):
    """(per_rep, agg) for one experiment; None when it has no natural dumps."""
    sub = pm.filter(pl.col("experiment") == experiment)
    for r in sub.filter(~pl.col("natural")).iter_rows(named=True):
        print(f"skip {experiment}/{r['init_name']}/{r['arch']}/n{r['size']} rep {r['rep']}: balanced dump")
    sub = sub.filter(pl.col("natural"))
    if sub.is_empty():
        return None
    per_rep = (sub.pivot(values="auprc", index=["arch", "size", "rep"], on="init_name")
                  .filter(pl.col("ssl_58_best").is_not_null() & pl.col("random").is_not_null())
                  .with_columns((pl.col("ssl_58_best") - pl.col("random")).alias("gap"),
                                pl.lit(recipe).alias("recipe"))
                  .sort(["arch", "size", "rep"]))
    agg = (per_rep.group_by(["recipe", "arch", "size"])
                  .agg(pl.col("gap").mean().alias("gap"), pl.col("gap").std().alias("gap_sd"),
                       pl.col("gap").min().alias("gap_min"), pl.col("gap").max().alias("gap_max"),
                       (pl.col("gap") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
                  .sort(["arch", "size"]))
    return per_rep, agg


if not PRED_METRICS.exists():
    sys.exit(f"{PRED_METRICS} absent - run pred_collect first")
pm = pl.read_parquet(PRED_METRICS).filter(pl.col("split") == "val3")
loaded = {}
for recipe, experiment in RECIPES.items():
    got = paired_gaps(pm, recipe, experiment)
    if got is None:
        print(f"note: no natural-prevalence dumps for {experiment}, no {recipe!r} panel")
        continue
    loaded[recipe] = got
if not loaded:
    sys.exit("no natural-prevalence dumps for any recipe")
per_rep_all = pl.concat([pr for pr, _ in loaded.values()])
agg_all = pl.concat([ag for _, ag in loaded.values()])
sizes = sorted(agg_all["size"].unique())
order = arch_order(agg_all["arch"].unique())
for recipe, (_, agg) in loaded.items():
    print(f"== {recipe}")
    print(agg.select("arch", "size", pl.col("gap").round(4), "n_pos", "n_reps"))

y_title = "AUPR gap (ssl_58_best - random), full val3"
y_lim = [float(min(agg_all["gap_min"].min(), 0.0)) - 0.005, float(agg_all["gap_max"].max()) + 0.005]
x = (alt.X("size:Q").scale(type="log").axis(values=sizes, format="~s", labelAngle=-35)
        .title("labelled training examples"))
color = alt.Color("arch:N", sort=order).title("architecture")
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[5, 4], color="#9c9c9c").encode(y="y:Q")


def panel(recipe, per_rep, agg):
    y = alt.Y("gap:Q").scale(domain=y_lim).title(y_title)
    lines = alt.Chart(agg).mark_line(point=True).encode(
        x, y, color, tooltip=["arch", "size", alt.Tooltip("gap:Q", format=".4f"), "n_pos:Q", "n_reps:Q"])
    replicated = agg.filter(pl.col("n_reps") > 1)
    whiskers = alt.Chart(replicated).mark_rule(strokeWidth=1.6).encode(
        x, alt.Y("gap_min:Q").scale(domain=y_lim).title(y_title), alt.Y2("gap_max:Q"), color)
    points = (alt.Chart(per_rep.join(replicated.select("arch", "size"), on=["arch", "size"], how="inner"))
                 .mark_point(size=14, opacity=0.45, filled=True)
                 .encode(x, y, color, tooltip=["arch", "size", "rep:Q", alt.Tooltip("gap:Q", format=".4f")]))
    layers = [zero, whiskers, points, lines] if replicated.height else [zero, lines]
    return alt.layer(*layers).properties(width=300, height=280, title=recipe)


chart = (alt.hconcat(*[panel(r, pr, ag) for r, (pr, ag) in loaded.items()])
            .properties(title="m6A: SSL lift vs labelled data size, by recipe"))
for ext in ("svg", "png"):
    chart.save(OUT_DIR / f"m6a_grid_gap.{ext}")
    print(f"saved m6a_grid_gap.{ext}")
stats = {"source": str(PRED_METRICS.relative_to(ROOT)),
         "experiments": {r: e for r, e in RECIPES.items() if r in loaded},
         "metric": "AUPR gap at natural prevalence on full val3 (pred_collect over the "
                   "preds_val3 dumps; fteval balanced AUPR barred)",
         "replicates": "gap paired per rep (both inits share the chunk); mean over reps, "
                       "whiskers = min-max, n_pos = reps with positive gap; n_reps 1 = single dump",
         "rows": agg_all.to_dicts(),
         "rep_rows": per_rep_all.to_dicts()}
(OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
print("saved stats.json")
