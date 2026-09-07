"""Manuscript Fig 4: m6A label efficiency of the frozen readout (twin of Fig 2).

(a) AUPR at natural prevalence (12.9%) on the full val3 split vs number of
    labelled training windows, one panel per architecture. Series as in Fig 2:
    frozen SSL, frozen random, from scratch. Mean over replicates, whiskers =
    min-max. Dashed grey rule = no-model IPD floor (rank by the centre-T IPD
    codec), dashed dark rule = the fibertools reference CNN scored on the same
    rows. The dotted black segment marks the number of from-scratch labels that
    match frozen SSL at n = 1k (log-linear interpolation between rungs).
(b) Paired lift frozen SSL minus frozen random.
(c) Paired lift frozen SSL minus from scratch.

The m6A endpoint is never the balanced fteval metric: every number here comes
from the natural-prevalence prediction dumps collected by scripts/pred_collect.py
into data/02_analysis/pred_metrics.parquet (one row per dump). If the frozen
series is missing the parquet has not been rebuilt since the frozen dumps
landed. Outputs land beside this script.

  python report/m6a_label_efficiency/plot.py
"""

import json
import math
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]
REFERENCE = json.loads((ROOT / "analysis/m6a_pilot_vs_floor/stats.json").read_text())["reference_cnn"]["aupr"]
SERIES = {  # (experiment, init_name) -> series label
    ("m6a_frozen_full", "ssl_58_best"): "frozen SSL",
    ("m6a_frozen_full", "random"): "frozen random",
    ("m6a_grid_2_2", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "frozen random": "#8a8984", "from scratch": "#4a3aa7"}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)",
              "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
REFERENCE_N = 1000

# ---------------------------------------------------------------- data
if not PRED_METRICS.exists():
    sys.exit(f"{PRED_METRICS} absent: run the pred_collect target first")
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
runs = (
    pl.read_parquet(PRED_METRICS)
    .filter((pl.col("split") == "val3") & pl.col("natural"))  # natural prevalence only, never balanced dumps
    .join(series, on=["experiment", "init_name"])
    .select("series", "arch", "size", "rep", pl.col("auprc").alias("aupr"))
)
for s in COLORS:
    if runs.filter(pl.col("series") == s).is_empty():
        print(f"note: no dumps for series {s!r}")
level = (
    runs.group_by("series", "arch", "size")
    .agg(pl.col("aupr").mean().alias("mean"), pl.col("aupr").std().alias("sd"),
         pl.col("aupr").min().alias("lo"), pl.col("aupr").max().alias("hi"),
         pl.len().alias("n_reps"))
    .sort("series", "arch", "size")
)


def paired_lift(a, b):
    """Per-replicate difference a - b and its per-(arch, size) summary; empty when a series is missing."""
    if not set(runs["series"].unique()) >= {a, b}:
        empty = pl.DataFrame(schema={"arch": pl.Utf8, "size": pl.Int64, "rep": pl.Int64, "lift": pl.Float64})
        return empty, empty.group_by("arch", "size").agg(
            pl.col("lift").mean().alias("mean"), pl.col("lift").std().alias("sd"), pl.col("lift").min().alias("lo"),
            pl.col("lift").max().alias("hi"), (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
    per_rep = (
        runs.filter(pl.col("series").is_in([a, b]))
        .pivot(on="series", index=["arch", "size", "rep"], values="aupr")
        .drop_nulls()
        .select("arch", "size", "rep", (pl.col(a) - pl.col(b)).alias("lift"))
        .sort("arch", "size", "rep")
    )
    agg = (
        per_rep.group_by("arch", "size")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").std().alias("sd"),
             pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
             (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
        .sort("arch", "size")
    )
    return per_rep, agg


def labels_needed(target, curve):
    """Smallest n at which a mean curve [(n, mean), ...] reaches target, interpolating
    in log(n) between adjacent rungs. Returns (n, censored) with censored = 'low' when
    already above at the first rung, 'high' when never reached."""
    if curve[0][1] >= target:
        return curve[0][0], "low"
    for (n0, m0), (n1, m1) in zip(curve, curve[1:]):
        if m1 >= target:
            frac = (target - m0) / (m1 - m0)
            return math.exp(math.log(n0) + frac * (math.log(n1) - math.log(n0))), None
    return curve[-1][0], "high"


multipliers = []
for arch in ARCHS:
    ref = level.filter((pl.col("series") == "frozen SSL") & (pl.col("arch") == arch) & (pl.col("size") == REFERENCE_N))
    if ref.is_empty():
        continue
    target = ref["mean"][0]
    for baseline in ("from scratch", "frozen random"):
        curve = (level.filter((pl.col("series") == baseline) & (pl.col("arch") == arch))
                 .sort("size").select("size", "mean").rows())
        if not curve:
            continue
        n_star, censored = labels_needed(target, curve)
        multipliers.append({"arch": arch, "baseline": baseline, "target_aupr": target,
                            "labels_needed": n_star, "multiplier": n_star / REFERENCE_N, "censored": censored})
mult = pl.DataFrame(multipliers) if multipliers else pl.DataFrame(
    schema={"arch": pl.Utf8, "baseline": pl.Utf8, "target_aupr": pl.Float64,
            "labels_needed": pl.Float64, "multiplier": pl.Float64, "censored": pl.Utf8})

lift_random_rep, lift_random = paired_lift("frozen SSL", "frozen random")
lift_scratch_rep, lift_scratch = paired_lift("frozen SSL", "from scratch")

print(level.filter(pl.col("size") == REFERENCE_N).pivot(on="series", index="arch", values="mean"))
print(mult.filter(pl.col("baseline") == "from scratch").select("arch", "multiplier", "censored"))

# ---------------------------------------------------------------- panels
x_n = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s").title("labelled windows")
y_dom = [math.floor(float(min(level["lo"].min(), FLOOR)) * 50) / 50, 1.0]
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arch_color = alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("architecture")
zero_rule = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(y="y:Q")
anchors = pl.DataFrame({"y": [FLOOR, REFERENCE], "label": ["IPD floor", "reference CNN"],
                        "color": ["#9c9c9c", "#444444"]})


def level_panel(arch, first):
    d = level.filter(pl.col("arch") == arch)
    x = x_n.axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False)
    # every y channel in the layer carries the domain, or the shared scale snaps back to zero
    rules = alt.Chart(anchors).mark_rule(strokeDash=[4, 4]).encode(
        alt.Y("y:Q").scale(domain=y_dom), alt.Color("color:N").scale(None).legend(None))
    rule_text = alt.Chart(anchors).mark_text(align="left", baseline="bottom", dy=-2, fontSize=9).encode(
        alt.X(value=3), alt.Y("y:Q").scale(domain=y_dom), alt.Text("label:N"), alt.Color("color:N").scale(None).legend(None))
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUPR, natural prevalence" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
        x, y, series_color)
    reach = mult.filter((pl.col("arch") == arch) & (pl.col("baseline") == "from scratch")
                        & pl.col("censored").is_null()).with_columns(
        pl.lit(REFERENCE_N).alias("x"), pl.format("{}x", pl.col("multiplier").round(0).cast(pl.Int64)).alias("label"))
    segment = alt.Chart(reach).mark_rule(strokeDash=[2, 2], color="#0b0b0b").encode(
        alt.X("x:Q"), alt.X2("labels_needed:Q"), alt.Y("target_aupr:Q").scale(domain=y_dom))
    label = alt.Chart(reach).mark_text(align="left", dx=3, dy=-9, fontSize=10, color="#0b0b0b").encode(
        alt.X("labels_needed:Q"), alt.Y("target_aupr:Q").scale(domain=y_dom), alt.Text("label:N"))
    layers = [rules, rule_text if first else rules, whiskers, lines, segment, label]
    return alt.layer(*layers).properties(
        width=170, height=185, title=alt.TitleParams(ARCH_LABEL[arch], fontWeight="normal"))


def lift_panel(agg, y_title):
    whiskers = alt.Chart(agg.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x_n, alt.Y("lo:Q"), alt.Y2("hi:Q"), arch_color)
    lines = alt.Chart(agg).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
        x_n, alt.Y("mean:Q").title(y_title), arch_color)
    return alt.layer(zero_rule, whiskers, lines).properties(width=290, height=200)


top = alt.hconcat(*[level_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(
    title=alt.TitleParams("a", anchor="start", fontWeight="bold", fontSize=13))
bottom = alt.hconcat(
    lift_panel(lift_random, "frozen SSL minus frozen random (val3 AUPR)").properties(
        title=alt.TitleParams("b", anchor="start", fontWeight="bold", fontSize=13)),
    lift_panel(lift_scratch, "frozen SSL minus from scratch (val3 AUPR)").properties(
        title=alt.TitleParams("c", anchor="start", fontWeight="bold", fontSize=13)),
    spacing=40)
chart = (
    alt.vconcat(top, bottom, spacing=24)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig4_m6a_label_efficiency.svg"))
chart.save(str(OUT / "fig4_m6a_label_efficiency.png"), ppi=300)

stats = {
    "metric": "AUPR at natural prevalence on full val3 from the prediction dumps; mean over reps, whiskers min-max",
    "source": str(PRED_METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "anchors": {"ipd_floor_aupr": FLOOR, "reference_cnn_aupr": REFERENCE},
    "levels": level.to_dicts(),
    "lift_frozen_ssl_minus_frozen_random": lift_random.to_dicts(),
    "lift_frozen_ssl_minus_from_scratch": lift_scratch.to_dicts(),
    "per_rep_lifts": {"frozen_random": lift_random_rep.to_dicts(), "from_scratch": lift_scratch_rep.to_dicts()},
    "label_efficiency": {"reference_n": REFERENCE_N,
                         "rule": "log-linear interpolation of the baseline mean curve between adjacent rungs",
                         "rows": multipliers},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig4_m6a_label_efficiency.svg/.png and stats.json")
