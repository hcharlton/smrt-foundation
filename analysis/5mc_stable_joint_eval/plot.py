"""Initial look at the stable end-to-end arm (finetune_stable_joint) on 5mC
against the early-stopped arms, before anything enters report/.

(a) val3 AUROC vs labelled windows per architecture: stable SSL fine-tuned,
    stable from scratch, early-stopped SSL fine-tuned, early-stopped from
    scratch, frozen SSL. Mean over reps, min-max whiskers, IPD floor rule.
(b) Paired SSL-minus-random lift per arm (stable vs early-stopped vs frozen).
(c) Trajectory amplitude of the SSL-init runs per arm at 1k / 5k / 10k, from
    the per-run parquets written by scripts/grid_collect.py
    (`python -m scripts.grid_collect collect --exp_dir scripts/experiments/<exp>
    --out-runs data/02_analysis/<exp>_runs.parquet --out-curves ..._curves.parquet`).
A series whose rows are not in the parquets yet is skipped with a note, so the
script runs before and after the arm lands.

  python analysis/5mc_stable_joint_eval/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
ARMS = {  # experiment -> arm label
    "finetune_stable_joint": "stable end-to-end",
    "finetune_example": "early-stopped end-to-end",
    "finetune_frozen_full": "frozen",
}
SERIES = {  # (arm, init) -> series label
    ("stable end-to-end", "ssl_58_best"): "stable SSL fine-tuned",
    ("stable end-to-end", "random"): "stable from scratch",
    ("early-stopped end-to-end", "ssl_58_best"): "early-stopped SSL fine-tuned",
    ("early-stopped end-to-end", "random"): "early-stopped from scratch",
    ("frozen", "ssl_58_best"): "frozen SSL",
}
COLORS = {"stable SSL fine-tuned": "#2a78d6", "stable from scratch": "#104281", "early-stopped SSL fine-tuned": "#e34948",
          "early-stopped from scratch": "#4a3aa7", "frozen SSL": "#eb6834"}
ARM_COLORS = {"stable end-to-end": "#2a78d6", "early-stopped end-to-end": "#e34948", "frozen": "#eb6834"}
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
LADDER = [1000, 5000, 10000, 100000, 8000000]

arms = pl.DataFrame({"experiment": list(ARMS), "arm": list(ARMS.values())})
series = pl.DataFrame([{"arm": a, "init_name": i, "series": s} for (a, i), s in SERIES.items()])
all_runs = (pl.read_parquet(METRICS).join(arms, on="experiment")
            .select("arm", "init_name", "arch", "size", "rep", pl.col("test_auroc").alias("auroc")))  # both inits of every arm
runs = all_runs.join(series, on=["arm", "init_name"])  # the five plotted series
for s in COLORS:
    if runs.filter(pl.col("series") == s).is_empty():
        print(f"note: no rows yet for {s!r}")
level = (runs.group_by("series", "arch", "size")
         .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "arch", "size"))
lift = (all_runs.pivot(on="init_name", index=["arm", "arch", "size", "rep"], values="auroc").drop_nulls()  # paired within arm
        .with_columns((pl.col("ssl_58_best") - pl.col("random")).alias("lift"))
        .group_by("arm", "arch", "size")
        .agg(pl.col("lift").mean().alias("mean"), pl.col("lift").min().alias("lo"), pl.col("lift").max().alias("hi"),
             (pl.col("lift") > 0).sum().alias("n_pos"), pl.len().alias("n_reps"))
        .sort("arm", "arch", "size"))
print(level.filter(pl.col("size") == 1000).pivot(on="series", index="arch", values="mean"))

x_n = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
arm_color = alt.Color("arm:N").scale(domain=list(ARM_COLORS), range=list(ARM_COLORS.values())).title(None)
y_dom = [0.55, 0.91]


def level_panel(arch, first):
    d = level.filter(pl.col("arch") == arch)
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=y_dom))
    whisk = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_n, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x_n, y, series_color)
    return alt.layer(floor, whisk, lines).properties(width=170, height=190, title=alt.TitleParams(arch, fontWeight="normal"))


lift_dom = [float(lift["lo"].min()) - 0.01, float(lift["hi"].max()) + 0.01]  # shared across panels (labels hidden on 2-4)


def lift_panel(arch, first):
    d = lift.filter(pl.col("arch") == arch)
    y = alt.Y("mean:Q").scale(domain=lift_dom).title("SSL minus random, paired (val3 AUROC)" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=lift_dom))
    whisk = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.2).encode(x_n, alt.Y("lo:Q").scale(domain=lift_dom), alt.Y2("hi:Q"), arm_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=26)).encode(x_n, y, arm_color)
    return alt.layer(zero, whisk, lines).properties(width=170, height=170, title=alt.TitleParams(arch, fontWeight="normal"))


rows = [alt.hconcat(*[level_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(title=alt.TitleParams("a", anchor="start", fontWeight="bold")),
        alt.hconcat(*[lift_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=6).properties(title=alt.TitleParams("b", anchor="start", fontWeight="bold"))]

# (c) trajectory amplitude of the SSL-init runs per arm, where the per-run parquets exist
amp_frames = []
for exp, arm in ARMS.items():
    p = ROOT / f"data/02_analysis/{exp}_runs.parquet"
    if p.exists():
        amp_frames.append(pl.read_parquet(p).filter((pl.col("init_name") == "ssl_58_best") & pl.col("size").is_in([1000, 5000, 10000]))
                          .select("arch", "size", "rep", "amp", "max_drop", "drawdown").with_columns(pl.lit(arm).alias("arm")))
    else:
        print(f"note: {p.name} absent, run grid_collect on {exp} for panel c")
if amp_frames:
    amp = (pl.concat(amp_frames).group_by("arm", "arch", "size")
           .agg(pl.col("amp").mean().alias("amp"), pl.col("max_drop").mean().alias("max_drop"), pl.col("drawdown").mean().alias("drawdown")).sort("arm", "arch", "size")
           .with_columns(pl.col("size").replace_strict({1000: "1k", 5000: "5k", 10000: "10k"}, return_dtype=pl.Utf8).alias("n")))
    amp_x = alt.X("n:O").sort(["1k", "5k", "10k"]).title("labelled windows").axis(labelAngle=0)
    panels = []
    for i, arch in enumerate(ARCHS):
        d = amp.filter(pl.col("arch") == arch)
        y = alt.Y("amp:Q").scale(domain=[0, 0.03]).title("mean |dAUROC| per eval interval, SSL init" if i == 0 else None)
        panels.append(alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=26)).encode(amp_x, y if i == 0 else y.axis(labels=False, ticks=False), arm_color)
                      .properties(width=170, height=150, title=alt.TitleParams(arch, fontWeight="normal")))
    rows.append(alt.hconcat(*panels, spacing=6).properties(title=alt.TitleParams("c", anchor="start", fontWeight="bold")))

chart = (alt.vconcat(*rows, spacing=20).resolve_scale(color="independent")
         .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec").configure_legend(labelFontSize=10).configure_view(strokeWidth=0))
chart.save(str(OUT / "5mc_stable_joint_eval.svg")); chart.save(str(OUT / "5mc_stable_joint_eval.png"), ppi=170)
(OUT / "stats.json").write_text(json.dumps({"levels": level.to_dicts(), "paired_lift": lift.to_dicts(),
                                            "amplitude": amp.to_dicts() if amp_frames else None}, indent=2))
print(f"wrote {OUT}/5mc_stable_joint_eval.svg/.png and stats.json")
