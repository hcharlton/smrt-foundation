"""Manuscript Fig 3: m6A label efficiency under both readouts (twin of Fig 1c and Fig 2a, b).

(a) AUPR at natural prevalence (12.9%) on the full val3 split vs number of
    labelled training windows, one panel per architecture. Series as in Fig 1c,
    all full-budget arms with no early stopping: frozen SSL (m6a_frozen_full),
    SSL fine-tuned (m6a_stable_joint, ssl init) and from scratch
    (m6a_stable_joint, random init). Mean over replicates, whiskers = min-max.
    Dashed grey rule = no-model IPD floor (rank by the centre-T IPD codec),
    dashed dark rule = the fibertools reference CNN scored on the same rows.
(b) Paired lift frozen SSL minus from scratch.
(c) Paired lift SSL fine-tuned minus from scratch.
    The early-stopped grid (m6a_grid_2_2) is not drawn; the frozen random
    control is a supplement figure.
    The from-scratch d512 cell at 100k is drawn hollow in every panel: its
    val2-accuracy-selected checkpoint is a memorised model (ARTIFACTS below;
    stats.json flags the rows). Both lifts at that cell subtract it.

The m6A endpoint is never the balanced fteval metric: every number here comes
from the natural-prevalence prediction dumps collected by scripts/pred_collect.py
into data/02_analysis/pred_metrics.parquet (one row per dump). If a series is
missing the parquet has not been rebuilt since its dumps landed. stats.json
carries the label-efficiency estimate (n at which from scratch reaches each
SSL series' level at n = 1k, log-linear between rungs); not drawn, quote it
with its bracketing rungs. The 1k budget (120 steps) under-trains the
from-scratch side on m6A (log row 2026-09-08, filled 09-10). Outputs land
beside this script.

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
SERIES = {  # (experiment, init_name) -> series label; every arm full budget, no early stop
    ("m6a_frozen_full", "ssl_58_best"): "frozen SSL",
    ("m6a_stable_joint", "ssl_58_best"): "SSL fine-tuned",
    ("m6a_stable_joint", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)",
              "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
REFERENCE_N = 1000
ARTIFACTS = {  # (series, arch, size) -> why the cell is drawn hollow; stats.json carries the same text
    ("from scratch", "d512_L8", 100000): (
        "single run; the checkpoint selected by val2 accuracy is a memorised model (0.911 AUPR). The AUROC-selected "
        "checkpoint of the same run (step 1,302 of 11,760) scores 0.9945 vs 0.9910 balanced val2 AUROC and has no "
        "natural-prevalence dump (negative_results 2026-09-10). Both lifts at this cell subtract the same value."),
}
artifact_keys = pl.DataFrame([{"series": s, "arch": a, "size": n, "artifact": True} for (s, a, n) in ARTIFACTS],
                             schema={"series": pl.Utf8, "arch": pl.Utf8, "size": pl.Int64, "artifact": pl.Boolean})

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
    .join(artifact_keys, on=["series", "arch", "size"], how="left").with_columns(pl.col("artifact").fill_null(False))
)


def paired_lift(a, b):
    """Per-replicate difference a - b and its per-(arch, size) summary; empty when a series is missing."""
    if not set(runs["series"].unique()) >= {a, b}:
        empty = pl.DataFrame(schema={"arch": pl.Utf8, "size": pl.Int64, "rep": pl.Int64, "lift": pl.Float64})
        return empty, empty.group_by("arch", "size").agg(
            pl.col("lift").mean().alias("mean"), pl.col("lift").std().alias("sd"), pl.col("lift").min().alias("lo"),
            pl.col("lift").max().alias("hi"), (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps")).with_columns(
            pl.lit(False).alias("artifact"))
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
        .join(artifact_keys.filter(pl.col("series") == b).drop("series"), on=["arch", "size"], how="left")
        .with_columns(pl.col("artifact").fill_null(False))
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
    curve = (level.filter((pl.col("series") == "from scratch") & (pl.col("arch") == arch))
             .sort("size").select("size", "mean").rows())
    for target_series in ("frozen SSL", "SSL fine-tuned"):
        ref = level.filter((pl.col("series") == target_series) & (pl.col("arch") == arch) & (pl.col("size") == REFERENCE_N))
        if ref.is_empty() or not curve:
            continue
        target = ref["mean"][0]
        n_star, censored = labels_needed(target, curve)
        multipliers.append({"arch": arch, "series": target_series, "baseline": "from scratch", "target_aupr": target,
                            "labels_needed": n_star, "multiplier": n_star / REFERENCE_N, "censored": censored})
mult = pl.DataFrame(multipliers) if multipliers else pl.DataFrame(
    schema={"arch": pl.Utf8, "series": pl.Utf8, "baseline": pl.Utf8, "target_aupr": pl.Float64,
            "labels_needed": pl.Float64, "multiplier": pl.Float64, "censored": pl.Utf8})

lift_frozen_rep, lift_frozen = paired_lift("frozen SSL", "from scratch")
lift_ft_rep, lift_ft = paired_lift("SSL fine-tuned", "from scratch")

print(level.filter(pl.col("size") == REFERENCE_N).pivot(on="series", index="arch", values="mean"))
print(mult.select("arch", "series", "multiplier", "censored"))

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
    # anchor rules carry their colour as a mark property: a colour encoding with a null scale in this layer
    # suppressed the row's shared series legend under altair 6.1 (found 2026-09-11; the committed script had it)
    rules = alt.layer(*[alt.Chart(anchors.filter(pl.col("label") == lab)).mark_rule(strokeDash=[4, 4], color=col).encode(
        alt.Y("y:Q").scale(domain=y_dom)) for lab, col in zip(anchors["label"], anchors["color"])])
    rule_text = alt.layer(*[alt.Chart(anchors.filter(pl.col("label") == lab)).mark_text(
        align="left", baseline="bottom", dy=-2, fontSize=9, color=col).encode(
        alt.X(value=3), alt.Y("y:Q").scale(domain=y_dom), alt.Text("label:N")) for lab, col in zip(anchors["label"], anchors["color"])])
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUPR, natural prevalence" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2).encode(x, y, series_color)
    points = alt.Chart(d.filter(~pl.col("artifact"))).mark_point(filled=True, size=28).encode(x, y, series_color)
    layers = [rules, rule_text if first else rules, whiskers, lines, points]
    flagged = d.filter(pl.col("artifact"))  # hollow marker: white disc under an unfilled point in the series colour
    if not flagged.is_empty():  # an empty layer in a facet drops the shared legend
        layers += [alt.Chart(flagged).mark_point(filled=True, color="white", size=36).encode(x, y),
                   alt.Chart(flagged).mark_point(filled=False, size=36, strokeWidth=1.8).encode(x, y, series_color)]
    return alt.layer(*layers).properties(
        width=170, height=185, title=alt.TitleParams(ARCH_LABEL[arch], fontWeight="normal"))


def lift_panel(agg, y_title):
    whiskers = alt.Chart(agg.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x_n, alt.Y("lo:Q"), alt.Y2("hi:Q"), arch_color)
    lines = alt.Chart(agg).mark_line(strokeWidth=2).encode(x_n, alt.Y("mean:Q").title(y_title), arch_color)
    points = alt.Chart(agg.filter(~pl.col("artifact"))).mark_point(filled=True, size=28).encode(x_n, alt.Y("mean:Q"), arch_color)
    layers = [zero_rule, whiskers, lines, points]
    flagged = agg.filter(pl.col("artifact"))
    if not flagged.is_empty():
        layers += [alt.Chart(flagged).mark_point(filled=True, color="white", size=36).encode(x_n, alt.Y("mean:Q")),
                   alt.Chart(flagged).mark_point(filled=False, size=36, strokeWidth=1.8).encode(x_n, alt.Y("mean:Q"), arch_color)]
    return alt.layer(*layers).properties(width=290, height=200)


top = alt.hconcat(*[level_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(
    title=alt.TitleParams("a", anchor="start", fontWeight="bold", fontSize=13))
bottom = alt.hconcat(
    lift_panel(lift_frozen, "frozen SSL minus from scratch (val3 AUPR)").properties(
        title=alt.TitleParams("b", anchor="start", fontWeight="bold", fontSize=13)),
    lift_panel(lift_ft, "SSL fine-tuned minus from scratch (val3 AUPR)").properties(
        title=alt.TitleParams("c", anchor="start", fontWeight="bold", fontSize=13)),
    spacing=40)
chart = (
    alt.vconcat(top, bottom, spacing=24)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig3_m6a_label_efficiency.svg"))
chart.save(str(OUT / "fig3_m6a_label_efficiency.png"), ppi=300)

stats = {
    "metric": "AUPR at natural prevalence on full val3 from the prediction dumps; mean over reps, whiskers min-max",
    "source": str(PRED_METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "anchors": {"ipd_floor_aupr": FLOOR, "reference_cnn_aupr": REFERENCE},
    "artifacts": [{"series": s, "arch": a, "size": n, "reason": r, "drawn": "hollow marker in panels a, b and c; rows below carry artifact = true"}
                  for (s, a, n), r in ARTIFACTS.items()],
    "levels": level.to_dicts(),
    "lift_frozen_ssl_minus_from_scratch": lift_frozen.to_dicts(),
    "lift_ssl_finetuned_minus_from_scratch": lift_ft.to_dicts(),
    "per_rep_lifts": {"frozen_ssl_minus_from_scratch": lift_frozen_rep.to_dicts(),
                      "ssl_finetuned_minus_from_scratch": lift_ft_rep.to_dicts()},
    "label_efficiency": {"reference_n": REFERENCE_N, "baseline": "from scratch",
                         "rule": "log-linear interpolation of the from-scratch mean curve between adjacent rungs",
                         "caveat": "from-scratch recipe selected for the SSL init (encoder LR 3e-5); under-trains a random encoder at 100k by about 0.02",
                         "rows": multipliers},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig3_m6a_label_efficiency.svg/.png and stats.json")
