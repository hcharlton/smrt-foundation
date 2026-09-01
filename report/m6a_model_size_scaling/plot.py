"""m6A AUPR vs model size, one cross-section per train size - the m6A
counterpart of report/5mc_model_size_scaling.

Endpoint discipline: the m6A benchmark's pre-registered endpoint is AUPR
at natural prevalence on FULL val3 (methodology 2026-08-27/28), so every
point here is computed from the natural-prevalence preds_val3.parquet
dumps - NOT from the fteval CSV, whose balanced AUPR is barred from m6A
tables (docs/fiberseq_m6a_dataset.md). A dump whose positive rate looks
balanced (0.35-0.65) is skipped with a note. AUROC is recorded in the
stats files but not plotted (secondary, near-saturated).

Replicates: prediction dumps exist only for rep 0 (the canonical runs), so
this figure stays SINGLE-RUN per cell by design; the replicate spread lives
in the fteval-based collection (data/02_analysis/ft_metrics.parquet) as a
run-stability measure, not as this figure's pre-registered endpoint. The
n* glob never matches replicate dirs (n<size>_r<rep>) because they hold no
parquets.

Dashed rules: the no-model IPD floor (report/m6a_ipd_floor: best single
window position, which for m6A is the center T; every m6A figure draws
the floor) and the fibertools reference CNN (from
report/m6a_pilot_vs_floor/stats.json). Series colors match the 5mC
cross-section.

DISCOVERY-DRIVEN: globs the experiment dir, so today each series is a
single d768_L8 point; a multi-arch m6A grid extends the figure with no
edits. Outputs (m6a_aupr_vs_model_size_n<train-size>.svg / .png,
stats_n<train-size>.json) land beside this script, one set per train
size present.

  python report/m6a_model_size_scaling/plot.py
"""

import json
import re
from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
EXP = ROOT / "scripts/experiments/m6a_grid_2_2"
FLOOR_STATS = ROOT / "report/m6a_ipd_floor/stats.json"
REF_STATS = ROOT / "report/m6a_pilot_vs_floor/stats.json"
SERIES_COLORS = {"random": "#4c78a8", "ssl_58_best": "#f58518"}
RULE_COLORS = {"IPD floor": "#9c9c9c", "their CNN": "#444444"}

rows = []
for p in sorted(EXP.glob("*/*/n*/preds_val3.parquet")):
    init, arch, n = p.parts[-4], p.parts[-3], int(p.parts[-2][1:])
    df = pl.scan_parquet(p).select("label", "prob").collect()
    y, s = df["label"].to_numpy(), df["prob"].to_numpy()
    if 0.35 < y.mean() < 0.65:  # balanced dump: not commensurable, skip
        print(f"skip {init}/{arch}/n{n}: balanced dump")
        continue
    rows.append({"series": init, "arch": arch, "size": n,
                 "d_model": int(re.match(r"^d(\d+)", arch).group(1)),
                 "aupr": average_precision_score(y, s),
                 "auroc": roc_auc_score(y, s)})
    print(f"{init}/{arch}/n{n}: AUPR {rows[-1]['aupr']:.4f} "
          f"AUROC {rows[-1]['auroc']:.4f}")
if not rows:
    raise SystemExit(f"no natural-prevalence dumps under {EXP}/*/*/n*/")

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

frame = pl.DataFrame(rows).sort("d_model")
for train_size in sorted(frame["size"].unique()):
    sub = frame.filter(pl.col("size") == train_size)
    domain = [s for s in SERIES_COLORS if s in sub["series"].unique()]
    lines = alt.Chart(sub).mark_line(point=True).encode(
        alt.X("d_model:Q")
           .scale(type="log")
           .axis(values=sorted(sub["d_model"].unique()), labelAngle=-35)
           .title("model size (d_model)"),
        alt.Y("aupr:Q").scale(zero=False)
           .title("AUPR (full val3, natural prevalence)"),
        alt.Color("series:N", sort=domain)
           .scale(domain=domain, range=[SERIES_COLORS[s] for s in domain])
           .title("series"),
        tooltip=["arch", "series", alt.Tooltip("aupr:Q", format=".4f")],
    )
    layers = []
    for name, val in anchors.items():
        rdf = pl.DataFrame({"y": [val], "label": [name]})
        layers.append(alt.Chart(rdf).mark_rule(
            strokeDash=[4, 4], color=RULE_COLORS[name]).encode(y="y:Q"))
        layers.append(alt.Chart(rdf).mark_text(
            align="left", baseline="bottom", dy=-3, fontSize=9,
            color=RULE_COLORS[name],
        ).encode(x=alt.value(6), y="y:Q", text="label:N"))
    chart = alt.layer(*layers, lines).properties(
        width=340, height=280,
        title=f"m6A AUPR vs model size, n_train = {train_size:,}",
    )

    for ext in ("svg", "png"):
        out = OUT_DIR / f"m6a_aupr_vs_model_size_n{train_size}.{ext}"
        chart.save(out)
        print(f"saved {out}")
    stats = {"train_size": train_size,
             "metric": "AUPR at natural prevalence on full val3 "
                       "(preds_val3 dumps; AUROC secondary)",
             "replicates": "single run per cell (rep-0 dumps only); "
                           "replicate spread lives in the fteval collection",
             "sources": {"preds": str(EXP.relative_to(ROOT)) + "/*/*/n*/preds_val3.parquet",
                         "floor": str(FLOOR_STATS.relative_to(ROOT)),
                         "reference": str(REF_STATS.relative_to(ROOT))},
             "anchors": anchors,
             "rows": sub.sort(["series", "d_model"]).to_dicts()}
    stats_out = OUT_DIR / f"stats_n{train_size}.json"
    stats_out.write_text(json.dumps(stats, indent=2))
    print(f"saved {stats_out}")
