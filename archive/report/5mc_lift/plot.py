"""Manuscript Fig 2: anatomy of the 5mC lift, against labels and against width.

Series and store as in Fig 1c (report/5mc_ladder; the corrected CpG store
cpg_{pos,neg}_v3.memmap): frozen SSL, SSL fine-tuned and from scratch, every
arm full budget with no early stopping. Every lift is
paired per replicate: both runs share the label chunk and seed.
(a) Frozen SSL minus from scratch vs labelled windows, one line per
    architecture; mean over replicates, whiskers = min-max, dashed zero rule.
(b) SSL fine-tuned minus from scratch, same layout.
(c) The same paired lifts vs model width at n = 1k, 5k and 10k, frozen SSL
    (left) and SSL fine-tuned (right); grey ramp for n (the blue ramp means
    architecture everywhere else). The rise from d128 to d768 is largest at
    1k and flattens as labels are added: the fewer the labels, the more
    capacity helps.
(d) Levels vs width at n = 1k and 5k for the three series, whiskers =
    min-max, dashed rule = IPD floor: from scratch is flat over width, the
    pretrained readouts rise with it. d128 has 4 transformer layers, the
    others 8, so width is a size proxy.

stats.json carries both lifts per cell with sign counts, the per-replicate
lifts, SSL fine-tuned minus frozen SSL per replicate (the two SSL series
against each other, same pairs), the rise over width per lift and n, and
the levels vs width. Source: data/02_analysis/ft_metrics.parquet (val3
AUROC of the val2-selected checkpoint); floor from analysis/5mc_ipd_floor_v3.
The m6A twin of panels a and b is Fig 3. Outputs land beside this script.

  python report/5mc_lift/plot.py
"""

import json
import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor_v3/stats.json").read_text())["floor"]["auroc"]
SERIES = {
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint_cpgv3", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
W_AB, GAP_AB, GAP_CD = 290, 40, 8  # rows c and d span the same plot width as a + b
W_CD = (2 * W_AB + GAP_AB - GAP_CD) // 2
WIDTH_SIZES = {1000: "1k", 5000: "5k", 10000: "10k"}  # panel c
N_COLORS = {"1k": "#1f1f1f", "5k": "#767676", "10k": "#b8b8b8"}
LEVEL_SIZES = (1000, 5000)  # panel d
LIFTS = {"frozen SSL minus from scratch": ("frozen SSL", "from scratch"),
         "SSL fine-tuned minus from scratch": ("SSL fine-tuned", "from scratch"),
         "SSL fine-tuned minus frozen SSL": ("SSL fine-tuned", "frozen SSL")}

# ---------------------------------------------------------------- data
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
runs = (pl.read_parquet(METRICS).join(series, on=["experiment", "init_name"])
        .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
        .select("series", "arch", "d_model", "size", "rep", pl.col("test_auroc").alias("auroc")))
level = (runs.group_by("series", "arch", "d_model", "size")
         .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").std().alias("sd"),
              pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "d_model", "size"))


def paired_lift(a, b):
    per_rep = (runs.filter(pl.col("series").is_in([a, b]))
               .pivot(on="series", index=["arch", "d_model", "size", "rep"], values="auroc")
               .drop_nulls()  # both runs present: same chunk and seed by construction
               .select("arch", "d_model", "size", "rep", (pl.col(a) - pl.col(b)).alias("lift"))
               .sort("d_model", "size", "rep"))
    agg = (per_rep.group_by("arch", "d_model", "size")
           .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").std().alias("sd"),
                pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
                (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
           .sort("d_model", "size"))
    return per_rep, agg


lifts = {label: paired_lift(a, b) for label, (a, b) in LIFTS.items()}
width_lift = pl.concat([agg.filter(pl.col("size").is_in(list(WIDTH_SIZES))).with_columns(pl.lit(label).alias("lift_of"))
                        for label, (_, agg) in lifts.items() if "minus from scratch" in label]
                       ).with_columns(pl.col("size").replace_strict(WIDTH_SIZES, return_dtype=pl.Utf8).alias("n"))
rise = (width_lift.group_by("lift_of", "size", "n")
        .agg((pl.col("mean").filter(pl.col("d_model") == pl.col("d_model").max()).first()
              - pl.col("mean").filter(pl.col("d_model") == pl.col("d_model").min()).first()).alias("d768_minus_d128"))
        .sort("lift_of", "size"))
for label, (_, agg) in lifts.items():
    print(label, "positive pairs", int(agg["n_pos"].sum()), "/", int(agg["n_reps"].sum()))
print(rise)

# ---------------------------------------------------------------- panels
WIDTHS = sorted(runs["d_model"].unique())
x_n = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s").title("labelled windows")
x_w = alt.X("d_model:Q").scale(type="log").axis(values=WIDTHS, format="d", labelAngle=0, labelOverlap=False).title("model width (d_model)")
arch_color = alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("architecture")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
n_color = alt.Color("n:N").scale(domain=list(N_COLORS), range=list(N_COLORS.values())).title("labelled windows")
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)


def zero(dom):
    return alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=dom))


def lift_vs_n(agg, y_title):
    dom = [min(0.0, float(agg["lo"].min())) - 0.01, float(agg["hi"].max()) + 0.01]
    whiskers = alt.Chart(agg.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_n, alt.Y("lo:Q").scale(domain=dom), alt.Y2("hi:Q"), arch_color)
    lines = alt.Chart(agg).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=28)).encode(x_n, alt.Y("mean:Q").scale(domain=dom).title(y_title), arch_color)
    return alt.layer(zero(dom), whiskers, lines).properties(width=W_AB, height=200)


lift_dom = [min(0.0, float(width_lift["lo"].min())) - 0.01, float(width_lift["hi"].max()) + 0.01]


def lift_vs_width(label, first):
    d = width_lift.filter(pl.col("lift_of") == label)
    y = alt.Y("mean:Q").scale(domain=lift_dom).title("paired lift (val3 AUROC)" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_w, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), n_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(x_w, y, n_color)
    return alt.layer(zero(lift_dom), whiskers, lines).properties(width=W_CD, height=200, title=alt.TitleParams(label, fontWeight="normal"))


# Panel d range from the data it draws: the IPD floor sits at the bottom edge, both bounds on a 0.02 grid.
panel_d = level.filter(pl.col("size").is_in(LEVEL_SIZES))
level_dom = [math.floor(min(float(panel_d["lo"].min()), FLOOR) * 50) / 50, math.ceil(float(panel_d["hi"].max()) * 50) / 50]


def level_vs_width(size, first):
    d = level.filter(pl.col("size") == size)
    y = alt.Y("mean:Q").scale(domain=level_dom).title("val3 AUROC" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=level_dom))
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_w, alt.Y("lo:Q").scale(domain=level_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(x_w, y, series_color)
    return alt.layer(floor, whiskers, lines).properties(width=W_CD, height=200, title=alt.TitleParams(f"n = {size:,} labelled windows", fontWeight="normal"))


row_ab = alt.hconcat(
    lift_vs_n(lifts["frozen SSL minus from scratch"][1], "frozen SSL minus from scratch (val3 AUROC)").properties(title=letter("a")),
    lift_vs_n(lifts["SSL fine-tuned minus from scratch"][1], "SSL fine-tuned minus from scratch (val3 AUROC)").properties(title=letter("b")),
    spacing=GAP_AB)
row_c = alt.hconcat(*[lift_vs_width(l, i == 0) for i, l in enumerate(k for k in LIFTS if "from scratch" in k)], spacing=GAP_CD).properties(title=letter("c"))
row_d = alt.hconcat(*[level_vs_width(s, i == 0) for i, s in enumerate(LEVEL_SIZES)], spacing=GAP_CD).properties(title=letter("d"))
chart = (
    alt.vconcat(row_ab, row_c, row_d, spacing=28)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig2_5mc_lift.svg"))
chart.save(str(OUT / "fig2_5mc_lift.png"), ppi=300)

stats = {
    "metric": "val3 AUROC of the val2-selected checkpoint (balanced val3, 1M rows); paired per replicate on chunk + seed; mean over reps, whiskers min-max",
    "source": str(METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "ipd_floor_auroc": FLOOR,
    "lift_frozen_ssl_minus_from_scratch": lifts["frozen SSL minus from scratch"][1].to_dicts(),
    "lift_ssl_finetuned_minus_from_scratch": lifts["SSL fine-tuned minus from scratch"][1].to_dicts(),
    "lift_ssl_finetuned_minus_frozen_ssl": lifts["SSL fine-tuned minus frozen SSL"][1].to_dicts(),
    "per_rep_lifts": {label.replace(" ", "_").replace("-", "_"): per_rep.to_dicts() for label, (per_rep, _) in lifts.items()},
    "rise_over_width": rise.to_dicts(),
    "levels_vs_width": level.filter(pl.col("size").is_in(LEVEL_SIZES)).to_dicts(),
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig2_5mc_lift.svg/.png and stats.json")
