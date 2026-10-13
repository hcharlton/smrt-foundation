"""m6A AUPR vs model size, one cross-section per train size - the m6A
counterpart of analysis/5mc_model_size_scaling.

Endpoint discipline: the m6A benchmark's pre-registered endpoint is AUPR
at natural prevalence on FULL val3 (methodology 2026-08-27/28), computed
from the natural-prevalence prediction dumps, never from the fteval CSV,
whose balanced AUPR is barred from m6A tables (docs/fiberseq_m6a_dataset.md).
Since 2026-09-07 the per-dump numbers come from the collection parquet
data/02_analysis/pred_metrics.parquet (scripts/pred_collect.py, gwf target
pred_collect): one row per dump with provenance, `natural` = positive rate
outside 0.35-0.65 (the old balanced-dump guard), AUPR and AUROC. No run-dir
globbing here; a missing parquet is a hard stop.

Series: random and ssl_58_best under the joint recipe (m6a_grid_2_2, the
early-stopped grid), plus both inits under the full-budget frozen readout
(m6a_frozen_full, 2026-09-04) once its dumps have landed. Replicates
(2026-09-04 retrofit): one dump per rep, so a cell with several reps draws
the mean with min-max whiskers and faint per-rep points, exactly as the 5mC
cross-section; a cell with one dump is a bare point. AUROC is kept in the
stats files, not plotted (secondary, near-saturated).

Dashed rules: the no-model IPD floor (analysis/m6a_ipd_floor) and the
fibertools reference CNN (analysis/m6a_pilot_vs_floor/stats.json). Series
colors match the 5mC cross-section. Outputs
(m6a_aupr_vs_model_size_n<train-size>.svg / .png, stats_n<train-size>.json)
land beside this script, one set per train size present.

  python analysis/m6a_model_size_scaling/plot.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
EXPERIMENTS = {"m6a_grid_2_2": "", "m6a_frozen_full": " (frozen)"}  # experiment -> series suffix
FLOOR_STATS = ROOT / "analysis/m6a_ipd_floor/stats.json"
REF_STATS = ROOT / "analysis/m6a_pilot_vs_floor/stats.json"
SERIES_COLORS = {"random": "#4c78a8", "ssl_58_best": "#f58518",
                 "random (frozen)": "#72b7b2", "ssl_58_best (frozen)": "#54a24b"}
RULE_COLORS = {"IPD floor": "#9c9c9c", "their CNN": "#444444"}

if not PRED_METRICS.exists():
    sys.exit(f"{PRED_METRICS} absent - run pred_collect first")
pm = (pl.read_parquet(PRED_METRICS)
      .filter((pl.col("split") == "val3") & pl.col("experiment").is_in(list(EXPERIMENTS))))
for r in pm.filter(~pl.col("natural")).iter_rows(named=True):
    print(f"skip {r['experiment']}/{r['init_name']}/{r['arch']}/n{r['size']} rep {r['rep']}: balanced dump")
pm = pm.filter(pl.col("natural"))
if pm.is_empty():
    sys.exit(f"no natural-prevalence dumps for {list(EXPERIMENTS)} in {PRED_METRICS}")
suffix = pl.DataFrame({"experiment": list(EXPERIMENTS), "suffix": list(EXPERIMENTS.values())})
df = (pm.join(suffix, on="experiment")
        .with_columns((pl.col("init_name") + pl.col("suffix")).alias("series"),
                      pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
        .select("series", "experiment", "init_name", "arch", "d_model", "size", "rep",
                pl.col("auprc").alias("aupr"), "auroc", "n_rows", "prevalence", "step")
        .sort(["series", "d_model", "size", "rep"]))
for exp, n in df.group_by("experiment").len().sort("experiment").iter_rows():
    print(f"{exp}: {n} natural-prevalence dumps")

anchors = {}
if FLOOR_STATS.exists():
    anchors["IPD floor"] = json.loads(FLOOR_STATS.read_text())["floor"]["aupr"]
else:
    print(f"note: {FLOOR_STATS} absent, no floor rule")
if REF_STATS.exists():
    ref = json.loads(REF_STATS.read_text()).get("reference_cnn")
    if ref:
        anchors["their CNN"] = ref["aupr"]
else:
    print(f"note: {REF_STATS} absent, no reference rule")

y_title = "AUPR (full val3, natural prevalence)"
for train_size in sorted(df["size"].unique()):
    sub = df.filter(pl.col("size") == train_size)
    agg = (sub.group_by(["series", "arch", "d_model"])
              .agg(pl.col("aupr").mean().alias("aupr"), pl.col("aupr").std().alias("aupr_sd"),
                   pl.col("aupr").min().alias("aupr_min"), pl.col("aupr").max().alias("aupr_max"),
                   pl.col("auroc").mean().alias("auroc"), pl.len().alias("n_reps"))
              .sort(["series", "d_model"]))
    for (series,), rows in sorted(agg.group_by("series"), key=lambda kv: kv[0]):
        reps = ", ".join(f"{a}x{n}" for a, n in rows.select("arch", "n_reps").iter_rows())
        print(f"n={train_size}: {series}: {len(rows)} archs ({reps})")
    domain = [s for s in SERIES_COLORS if s in agg["series"].unique()]
    color = (alt.Color("series:N", sort=domain)
                .scale(domain=domain, range=[SERIES_COLORS[s] for s in domain]).title("series"))
    x = (alt.X("d_model:Q").scale(type="log")
            .axis(values=sorted(agg["d_model"].unique()), labelAngle=-35).title("model size (d_model)"))
    lines = alt.Chart(agg).mark_line(point=True).encode(
        x, alt.Y("aupr:Q").scale(zero=False).title(y_title), color,
        tooltip=["arch", "series", alt.Tooltip("aupr:Q", format=".4f"), "n_reps:Q"])
    replicated = agg.filter(pl.col("n_reps") > 1)
    rep_points = sub.join(replicated.select("series", "arch"), on=["series", "arch"], how="inner")
    whiskers = alt.Chart(replicated).mark_rule(strokeWidth=1.6).encode(
        x, alt.Y("aupr_min:Q").title(y_title), alt.Y2("aupr_max:Q"), color)
    points = alt.Chart(rep_points).mark_point(size=14, opacity=0.45, filled=True).encode(
        x, alt.Y("aupr:Q").title(y_title), color,
        tooltip=["arch", "series", "rep:Q", alt.Tooltip("aupr:Q", format=".4f")])
    layers = []
    for name, val in anchors.items():
        rdf = pl.DataFrame({"y": [val], "label": [name]})
        layers.append(alt.Chart(rdf).mark_rule(strokeDash=[4, 4], color=RULE_COLORS[name]).encode(y="y:Q"))
        layers.append(alt.Chart(rdf).mark_text(align="left", baseline="bottom", dy=-3, fontSize=9,
                                               color=RULE_COLORS[name])
                      .encode(x=alt.value(6), y="y:Q", text="label:N"))
    layers += [whiskers, points, lines] if replicated.height else [lines]
    chart = alt.layer(*layers).properties(
        width=340, height=280, title=f"m6A AUPR vs model size, n_train = {train_size:,}")
    for ext in ("svg", "png"):
        out = OUT_DIR / f"m6a_aupr_vs_model_size_n{train_size}.{ext}"
        chart.save(out)
        print(f"saved {out}")
    stats = {"train_size": train_size,
             "metric": "AUPR at natural prevalence on full val3 (pred_collect over the "
                       "preds_val3 dumps; AUROC secondary)",
             "replicates": "mean over reps; whiskers = min-max; a cell with n_reps 1 is a "
                           "single dump (rep 0)",
             "sources": {"pred_metrics": str(PRED_METRICS.relative_to(ROOT)),
                         "experiments": EXPERIMENTS,
                         "floor": str(FLOOR_STATS.relative_to(ROOT)),
                         "reference": str(REF_STATS.relative_to(ROOT))},
             "anchors": anchors,
             "rows": agg.to_dicts(),
             "rep_rows": sub.to_dicts()}
    stats_out = OUT_DIR / f"stats_n{train_size}.json"
    stats_out.write_text(json.dumps(stats, indent=2))
    print(f"saved {stats_out}")
