"""Manuscript Fig 2: 5mC label efficiency of the pretrained encoder under both readouts.

(a) Held-out val3 AUROC vs number of labelled training windows, one panel per
    architecture. Three series, all full-budget arms with no early stopping:
    frozen SSL (ssl_58 encoder frozen, head trained; finetune_frozen_full),
    SSL fine-tuned (ssl_58 init, encoder and head trained end to end with the
    stable recipe; finetune_stable_joint) and from scratch (random init, the
    same stable recipe; finetune_stable_joint). Mean over replicates, whiskers
    = min-max, dashed grey rule = no-model IPD floor.
(b) Paired lift frozen SSL minus from scratch, per architecture.
(c) Paired lift SSL fine-tuned minus from scratch, per architecture.
    Lifts are paired per replicate: both runs share the label chunk and seed.
    The early-stopped grid (finetune_example) is not drawn; it is the
    supplement's instability story. The frozen random control (frozen SSL
    minus frozen random) is a supplement figure as well.

Endpoints are the val2-selected checkpoints scored once on balanced val3
(1M rows), collected in data/02_analysis/ft_metrics.parquet. stats.json also
carries a label-efficiency estimate per architecture (the n at which the
from-scratch mean curve reaches each SSL series' level at n = 1k, log-linear
between adjacent rungs); it is not drawn, because for d512 / d768 it
interpolates across the 10k-100k decade. Quote it with its bracketing rungs.
The from-scratch recipe was selected for the SSL init (encoder LR 3e-5) and
under-trains a random encoder at 100k by about 0.02 (negative_results
2026-09-10), so the rung where from scratch overtakes the frozen readout is
read with that in mind. Outputs land beside this script.

  python report/5mc_label_efficiency/plot.py
"""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
SERIES = {  # (experiment, init_name) -> series label; every arm full budget, no early stop
    ("finetune_frozen_full", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)",
              "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
REFERENCE_N = 1000  # the rung whose frozen-SSL level defines the label-efficiency target

# ---------------------------------------------------------------- data
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
runs = (
    pl.read_parquet(METRICS)
    .join(series, on=["experiment", "init_name"])
    .select("series", "arch", "size", "rep", pl.col("test_auroc").alias("auroc"))
)
level = (
    runs.group_by("series", "arch", "size")
    .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").std().alias("sd"),
         pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"),
         pl.len().alias("n_reps"))
    .sort("series", "arch", "size")
)


def paired_lift(a, b):
    """Per-replicate difference a - b and its per-(arch, size) summary."""
    per_rep = (
        runs.filter(pl.col("series").is_in([a, b]))
        .pivot(on="series", index=["arch", "size", "rep"], values="auroc")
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
    curve = (level.filter((pl.col("series") == "from scratch") & (pl.col("arch") == arch))
             .sort("size").select("size", "mean").rows())
    for target_series in ("frozen SSL", "SSL fine-tuned"):
        target = level.filter((pl.col("series") == target_series) & (pl.col("arch") == arch)
                              & (pl.col("size") == REFERENCE_N))["mean"][0]
        n_star, censored = labels_needed(target, curve)
        multipliers.append({"arch": arch, "series": target_series, "baseline": "from scratch",
                            "target_auroc": target, "labels_needed": n_star,
                            "multiplier": n_star / REFERENCE_N, "censored": censored})
mult = pl.DataFrame(multipliers)

lift_frozen_rep, lift_frozen = paired_lift("frozen SSL", "from scratch")
lift_ft_rep, lift_ft = paired_lift("SSL fine-tuned", "from scratch")

print(level.filter(pl.col("size") == REFERENCE_N).pivot(on="series", index="arch", values="mean"))
print(mult.select("arch", "series", "multiplier", "censored"))

# ---------------------------------------------------------------- panels
x_n = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s").title("labelled windows")
y_dom = [math.floor(float(min(level["lo"].min(), FLOOR)) * 50) / 50, math.ceil(float(level["hi"].max()) * 50) / 50]
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arch_color = alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("architecture")
zero_rule = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(y="y:Q")


def level_panel(arch, first):
    d = level.filter(pl.col("arch") == arch)
    x = x_n.axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False)
    # every y channel in the layer carries the domain, or the shared scale snaps back to zero
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(
        alt.Y("y:Q").scale(domain=y_dom))
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(
        x, y, series_color)
    return alt.layer(floor, whiskers, lines).properties(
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
    lift_panel(lift_frozen, "frozen SSL minus from scratch (val3 AUROC)").properties(
        title=alt.TitleParams("b", anchor="start", fontWeight="bold", fontSize=13)),
    lift_panel(lift_ft, "SSL fine-tuned minus from scratch (val3 AUROC)").properties(
        title=alt.TitleParams("c", anchor="start", fontWeight="bold", fontSize=13)),
    spacing=40)
chart = (
    alt.vconcat(top, bottom, spacing=24)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig2_5mc_label_efficiency.svg"))
chart.save(str(OUT / "fig2_5mc_label_efficiency.png"), ppi=300)

stats = {
    "metric": "val3 AUROC of the val2-selected checkpoint (balanced val3, 1M rows); mean over reps, whiskers min-max",
    "source": str(METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "ipd_floor_auroc": FLOOR,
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
print(f"wrote {OUT}/fig2_5mc_label_efficiency.svg/.png and stats.json")
