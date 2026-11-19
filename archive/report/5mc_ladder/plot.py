"""Manuscript Fig 1c: the 5mC label-efficiency ladder (drop-in SVG for the Fig 1 canvas).

Held-out val3 AUROC vs number of labelled training windows on the corrected
CpG store cpg_{pos,neg}_v3.memmap (docs/indexing_bug_v3.md; the v2-store
render is kept in report_v2/), one panel per architecture, three series, all
full-budget arms with no early stopping:
frozen SSL (ssl_58 encoder frozen, head trained; finetune_frozen_full_cpgv3),
SSL fine-tuned (ssl_58 init, encoder and head trained end to end with the
stable recipe; finetune_stable_joint_cpgv3) and from scratch (random init, the
same stable recipe; finetune_stable_joint_cpgv3). Mean over replicates, whiskers =
min-max, dashed grey rule = no-model IPD floor. The paired lifts and the
width cross-sections are Fig 2 (report/5mc_lift); the m6A twin is Fig 3.

Rendered at the width of the Fig 1 draw.io canvas (about 1,450 px) with
13 px labels in the default sans-serif (the renderer here has no Helvetica;
draw.io and the PDF export resolve sans-serif to Helvetica) so it is
inserted at 100 percent under the schematic rows; the panel letter is added
in draw.io. Endpoints are the
val2-selected checkpoints scored once on balanced val3 (1M rows), collected
in data/02_analysis/ft_metrics.parquet. stats.json carries the levels and a
label-efficiency estimate per architecture (the n at which the from-scratch
mean curve reaches each SSL series' level at n = 1k, log-linear between
adjacent rungs; quote it with its bracketing rungs). The from-scratch recipe
was selected for the SSL init (encoder LR 3e-5) and under-trains a random
encoder at 100k by about 0.02 (negative_results 2026-09-10). Outputs land
beside this script.

  python report/5mc_ladder/plot.py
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
SERIES = {  # (experiment, init_name) -> series label; every arm full budget, no early stop
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint_cpgv3", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
REFERENCE_N = 1000
FONT, FONT_PX = "sans-serif", 13  # 13 px matches the draw.io schematic labels; sans-serif resolves to Helvetica in draw.io
PANEL_W, PANEL_H = 285, 240

# ---------------------------------------------------------------- data
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
runs = (pl.read_parquet(METRICS).join(series, on=["experiment", "init_name"])
        .select("series", "arch", "size", "rep", pl.col("test_auroc").alias("auroc")))
level = (runs.group_by("series", "arch", "size")
         .agg(pl.col("auroc").mean().alias("mean"), pl.col("auroc").std().alias("sd"),
              pl.col("auroc").min().alias("lo"), pl.col("auroc").max().alias("hi"), pl.len().alias("n_reps"))
         .sort("series", "arch", "size"))


def labels_needed(target, curve):
    """Smallest n at which a mean curve [(n, mean), ...] reaches target, log-linear between rungs;
    censored 'low' if already above at the first rung, 'high' if never reached."""
    if curve[0][1] >= target:
        return curve[0][0], "low"
    for (n0, m0), (n1, m1) in zip(curve, curve[1:]):
        if m1 >= target:
            frac = (target - m0) / (m1 - m0)
            return math.exp(math.log(n0) + frac * (math.log(n1) - math.log(n0))), None
    return curve[-1][0], "high"


multipliers = []
for arch in ARCHS:
    curve = level.filter((pl.col("series") == "from scratch") & (pl.col("arch") == arch)).sort("size").select("size", "mean").rows()
    for target_series in ("frozen SSL", "SSL fine-tuned"):
        target = level.filter((pl.col("series") == target_series) & (pl.col("arch") == arch) & (pl.col("size") == REFERENCE_N))["mean"][0]
        n_star, censored = labels_needed(target, curve)
        multipliers.append({"arch": arch, "series": target_series, "baseline": "from scratch", "target_auroc": target,
                            "labels_needed": n_star, "multiplier": n_star / REFERENCE_N, "censored": censored})
print(level.filter(pl.col("size") == REFERENCE_N).pivot(on="series", index="arch", values="mean"))
print(pl.DataFrame(multipliers).select("arch", "series", "multiplier", "censored"))

# ---------------------------------------------------------------- panel
y_dom = [math.floor(float(min(level["lo"].min(), FLOOR)) * 50) / 50, math.ceil(float(level["hi"].max()) * 50) / 50]
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)


def level_panel(arch, first):
    d = level.filter(pl.col("arch") == arch)
    x = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")
    floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=y_dom))
    y = alt.Y("mean:Q").scale(domain=y_dom).title("val3 AUROC" if first else None)
    y = y if first else y.axis(labels=False, ticks=False)
    whiskers = alt.Chart(d.filter(pl.col("n_reps") > 1)).mark_rule(strokeWidth=1.4).encode(x, alt.Y("lo:Q").scale(domain=y_dom), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(filled=True, size=40)).encode(x, y, series_color)
    return alt.layer(floor, whiskers, lines).properties(width=PANEL_W, height=PANEL_H,
                                                        title=alt.TitleParams(ARCH_LABEL[arch], fontWeight="normal", fontSize=FONT_PX + 1))


chart = (
    alt.hconcat(*[level_panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=8)
    .configure(font=FONT)
    .configure_axis(labelFontSize=FONT_PX, titleFontSize=FONT_PX, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=FONT_PX, titleFontSize=FONT_PX, symbolStrokeWidth=2, symbolSize=120)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig1c_5mc_ladder.svg"))
chart.save(str(OUT / "fig1c_5mc_ladder.png"), ppi=300)

stats = {
    "metric": "val3 AUROC of the val2-selected checkpoint (balanced val3, 1M rows); mean over reps, whiskers min-max",
    "source": str(METRICS.relative_to(ROOT)),
    "series": {f"{e}/{i}": s for (e, i), s in SERIES.items()},
    "ipd_floor_auroc": FLOOR,
    "render": {"font": FONT, "font_px": FONT_PX, "panel_width_px": PANEL_W, "panel_height_px": PANEL_H, "use": "insert the svg at 100 percent into the Fig 1 draw.io canvas"},
    "levels": level.to_dicts(),
    "label_efficiency": {"reference_n": REFERENCE_N, "baseline": "from scratch",
                         "rule": "log-linear interpolation of the from-scratch mean curve between adjacent rungs",
                         "caveat": "from-scratch recipe selected for the SSL init (encoder LR 3e-5); under-trains a random encoder at 100k by about 0.02",
                         "rows": multipliers},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig1c_5mc_ladder.svg/.png and stats.json")
