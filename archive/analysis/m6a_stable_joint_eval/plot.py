"""Initial look at the stable end-to-end arm (m6a_stable_joint) on m6A against
the early-stopped arms, before anything enters report/. Natural-prevalence val3 AUPR
from data/02_analysis/pred_metrics.parquet (rerun pred_collect after the dumps
land). (a) AUPR vs labelled windows per architecture with the IPD floor and
the fibertools reference CNN; (b) paired SSL-minus-random lift per arm. A
series with no rows yet is skipped with a note.

  python analysis/m6a_stable_joint_eval/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRED = ROOT / "data/02_analysis/pred_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/m6a_ipd_floor/stats.json").read_text())["floor"]["aupr"]
REFERENCE = json.loads((ROOT / "analysis/m6a_pilot_vs_floor/stats.json").read_text())["reference_cnn"]["aupr"]
ARMS = {"m6a_stable_joint": "stable end-to-end", "m6a_grid_2_2": "early-stopped end-to-end", "m6a_frozen_full": "frozen"}
SERIES = {("stable end-to-end", "ssl_58_best"): "stable SSL fine-tuned", ("stable end-to-end", "random"): "stable from scratch",
          ("early-stopped end-to-end", "ssl_58_best"): "early-stopped SSL fine-tuned", ("early-stopped end-to-end", "random"): "early-stopped from scratch",
          ("frozen", "ssl_58_best"): "frozen SSL"}
COLORS = {"stable SSL fine-tuned": "#2a78d6", "stable from scratch": "#104281", "early-stopped SSL fine-tuned": "#e34948",
          "early-stopped from scratch": "#4a3aa7", "frozen SSL": "#eb6834"}
ARM_COLORS = {"stable end-to-end": "#2a78d6", "early-stopped end-to-end": "#e34948", "frozen": "#eb6834"}
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
LADDER = [1000, 5000, 10000, 100000, 8000000]

arms = pl.DataFrame({"experiment": list(ARMS), "arm": list(ARMS.values())})
series = pl.DataFrame([{"arm": a, "init_name": i, "series": s} for (a, i), s in SERIES.items()])
all_runs = (pl.read_parquet(PRED).filter((pl.col("split") == "val3") & pl.col("natural")).join(arms, on="experiment")
            .select("arm", "init_name", "arch", "size", "rep", pl.col("auprc").alias("aupr")))  # both inits of every arm
runs = all_runs.join(series, on=["arm", "init_name"])  # the five plotted series
for s in COLORS:
    if runs.filter(pl.col("series") == s).is_empty():
        print(f"note: no dumps yet for {s!r}")
level = (runs.group_by("series", "arch", "size")
         .agg(pl.col("aupr").mean().alias("mean"), pl.col("aupr").min().alias("lo"), pl.col("aupr").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "arch", "size"))
lift = (all_runs.pivot(on="init_name", index=["arm", "arch", "size", "rep"], values="aupr").drop_nulls()  # paired within arm
        .with_columns((pl.col("ssl_58_best") - pl.col("random")).alias("lift"))
        .group_by("arm", "arch", "size")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
             (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
        .sort("arm", "arch", "size"))
print(level.filter(pl.col("size") == 1000).pivot(on="series", index="arch", values="mean"))

x_n = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arm_color = alt.Color("arm:N").scale(domain=list(ARM_COLORS), range=list(ARM_COLORS.values())).title(None)
y_dom = [0.6, 1.0]
anchors = pl.DataFrame({"y": [FLOOR, REFERENCE], "color": ["#9c9c9c", "#444444"]})


def level_panel(arch, first):
    d = level.filter(pl.col("arch") == arch)
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUPR, natural prevalence" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    rules = alt.Chart(anchors).mark_rule(strokeDash=[4, 4]).encode(alt.Y("y:Q").scale(domain=y_dom), alt.Color("color:N").scale(None).legend(None))
    whisk = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_n, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x_n, y, series_color)
    return alt.layer(rules, whisk, lines).properties(width=170, height=190, title=alt.TitleParams(arch, fontWeight="normal"))


lift_dom = [float(lift["lo"].min()) - 0.01, float(lift["hi"].max()) + 0.01]  # shared across panels (labels hidden on 2-4)


def lift_panel(arch, first):
    d = lift.filter(pl.col("arch") == arch)
    y = alt.Y("mean:Q").scale(domain=lift_dom).title("SSL minus random, paired (val3 AUPR)" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=lift_dom))
    whisk = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_n, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), arm_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x_n, y, arm_color)
    return alt.layer(zero, whisk, lines).properties(width=170, height=170, title=alt.TitleParams(arch, fontWeight="normal"))


chart = (alt.vconcat(
            alt.hconcat(*[level_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(title=alt.TitleParams("a", anchor="start", fontWeight="bold")),
            alt.hconcat(*[lift_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(title=alt.TitleParams("b", anchor="start", fontWeight="bold")),
            spacing=20).resolve_scale(color="independent")
         .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec").configure_legend(labelFontSize=10).configure_view(strokeWidth=0))
chart.save(str(OUT / "m6a_stable_joint_eval.svg")); chart.save(str(OUT / "m6a_stable_joint_eval.png"), ppi=170)
(OUT / "stats.json").write_text(json.dumps({"levels": level.to_dicts(), "paired_lift": lift.to_dicts()}, indent=2))
print(f"wrote {OUT}/m6a_stable_joint_eval.svg/.png and stats.json")
