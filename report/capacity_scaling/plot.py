"""Manuscript Fig 3: the lift grows with model capacity when labels are scarce.

(a) Held-out val3 AUROC vs model width at n = 1k and n = 5k labelled windows,
    for frozen SSL, SSL fine-tuned and from scratch (the Fig 2 series: every
    arm full budget, no early stop; from scratch = the stable recipe's random
    init). Mean over replicates, whiskers = min-max, dashed rule = IPD floor.
(b) The same endpoints as paired lifts vs width at n = 1k, 5k and 10k: frozen
    SSL minus from scratch (left) and SSL fine-tuned minus from scratch
    (right), every pair sharing its label chunk and seed. Mean over
    replicates, whiskers = min-max. The rise over width is steepest at 1k and
    flattens as labels are added: the fewer the labels, the more capacity
    helps. d128 has 4 transformer layers, the others 8, so width is a size
    proxy.

Source: data/02_analysis/ft_metrics.parquet (val3 AUROC of the val2-selected
checkpoint). The pretraining-side linear probe (vs width and vs pretraining
step) is supplement S4; d1024 is not an analysis point (methodology
2026-09-11). Outputs land beside this script.

  python report/capacity_scaling/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
SERIES = {  # (experiment, init_name) -> series label; as Fig 2
    ("finetune_frozen_full", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
SIZES = (1000, 5000)  # panel a cross-sections
LIFT_SIZES = {1000: "1k", 5000: "5k", 10000: "10k"}  # panel b
N_COLORS = {"1k": "#1f1f1f", "5k": "#767676", "10k": "#b8b8b8"}  # grey ramp: the blue ramp means architecture everywhere else
LIFTS = {"frozen SSL minus from scratch": ("frozen SSL", "from scratch"),
         "SSL fine-tuned minus from scratch": ("SSL fine-tuned", "from scratch")}

# ---------------------------------------------------------------- data
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
runs = (
    pl.read_parquet(METRICS)
    .join(series, on=["experiment", "init_name"])
    .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
    .select("series", "arch", "d_model", "size", "rep", pl.col("test_auroc").alias("auroc"))
)
level = (
    runs.filter(pl.col("size").is_in(SIZES))
    .group_by("series", "arch", "d_model", "size")
    .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").std().alias("sd"),
         pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
    .sort("series", "d_model", "size")
)
lift_frames = []
for label, (a, b) in LIFTS.items():
    per_rep = (
        runs.filter(pl.col("series").is_in([a, b]) & pl.col("size").is_in(list(LIFT_SIZES)))
        .pivot(on="series", index=["arch", "d_model", "size", "rep"], values="auroc")
        .drop_nulls()  # both runs of the pair present: same chunk and seed by construction
        .select("arch", "d_model", "size", "rep", (pl.col(a) - pl.col(b)).alias("lift"))
    )
    lift_frames.append(
        per_rep.group_by("arch", "d_model", "size")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").std().alias("sd"),
             pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
             (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
        .with_columns(pl.lit(label).alias("lift_of")))
lift = (pl.concat(lift_frames)
        .with_columns(pl.col("size").replace_strict(LIFT_SIZES, return_dtype=pl.Utf8).alias("n"))
        .sort("lift_of", "size", "d_model"))
rise = (  # mean lift at the widest model minus at the narrowest, per lift and n
    lift.group_by("lift_of", "size", "n")
    .agg((pl.col("mean").filter(pl.col("d_model") == pl.col("d_model").max()).first()
          - pl.col("mean").filter(pl.col("d_model") == pl.col("d_model").min()).first()).alias("d768_minus_d128"))
    .sort("lift_of", "size")
)
print(level.filter(pl.col("size") == 1000).pivot(on="series", index="arch", values="mean"))
print(lift.pivot(on="n", index=["lift_of", "arch"], values="mean").sort("lift_of", "arch"))
print(rise)

# ---------------------------------------------------------------- panels
def x_width(values, angle=0):
    return alt.X("d_model:Q").scale(type="log").axis(values=values, format="d", labelAngle=angle, labelOverlap=False).title("model width (d_model)")


WIDTHS = sorted(runs["d_model"].unique())


def cross_section(size, first):
    d = level.filter(pl.col("size") == size)
    x = x_width(WIDTHS)
    y_dom = [0.55, 0.78]
    color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(
        alt.Y("y:Q").scale(domain=y_dom))
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        x, y, color)
    return alt.layer(floor, whiskers, lines).properties(
        width=200, height=220, title=alt.TitleParams(f"n = {size:,} labelled windows", fontWeight="normal"))


lift_dom = [min(0.0, float(lift["lo"].min())) - 0.01, float(lift["hi"].max()) + 0.01]


def lift_panel(label, first):
    d = lift.filter(pl.col("lift_of") == label)
    x = x_width(WIDTHS)
    color = alt.Color("n:N").scale(domain=list(N_COLORS), range=list(N_COLORS.values())).title("labelled windows")
    y = alt.Y("mean:Q").scale(domain=lift_dom).title("paired lift (val3 AUROC)" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(
        alt.Y("y:Q").scale(domain=lift_dom))
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(
        x, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        x, y, color)
    return alt.layer(zero, whiskers, lines).properties(
        width=200, height=220, title=alt.TitleParams(label, fontWeight="normal"))


panel_a = alt.hconcat(cross_section(SIZES[0], True), cross_section(SIZES[1], False), spacing=8).properties(
    title=alt.TitleParams("a", anchor="start", fontWeight="bold", fontSize=13))
panel_b = alt.hconcat(*[lift_panel(l, i == 0) for i, l in enumerate(LIFTS)], spacing=8).properties(
    title=alt.TitleParams("b", anchor="start", fontWeight="bold", fontSize=13))
chart = (
    alt.vconcat(panel_a, panel_b, spacing=28)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig3_capacity_scaling.svg"))
chart.save(str(OUT / "fig3_capacity_scaling.png"), ppi=300)

stats = {
    "metric": "val3 AUROC of the val2-selected checkpoint; mean over reps, whiskers min-max",
    "source": str(METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "a": {"ipd_floor_auroc": FLOOR, "rows": level.to_dicts()},
    "b": {"lifts": {k: list(v) for k, v in LIFTS.items()}, "rows": lift.to_dicts(),
          "rise_over_width": rise.to_dicts()},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig3_capacity_scaling.svg/.png and stats.json")
