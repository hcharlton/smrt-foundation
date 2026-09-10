"""Manuscript Fig 3: the lift grows with model capacity when labels are scarce.

(a) Held-out val3 AUROC vs model width at n = 1k and n = 5k labelled windows,
    for frozen SSL, SSL fine-tuned and from scratch (the Fig 2 series: every
    arm full budget, no early stop; from scratch = the stable recipe's random
    init). Mean over replicates, whiskers = min-max, dashed rule = IPD floor.
(b) Quality of the pretrained representation itself: val1 AUROC of a linear
    probe (Linear(d, 1) on the centre latent, 500k balanced training windows)
    at the checkpoint selected for every downstream run (argmax of probe top-1
    over the pretraining trajectory), against the same probe on the randomly
    initialised encoder (step 0). d1024 was pretrained but not fine-tuned.
    d128 has 4 transformer layers, the others 8, so width is a size proxy.

Sources: data/02_analysis/ft_metrics.parquet (a); data/02_analysis/ssl_runs.parquet
(the selected checkpoint per arch) and ssl_probe_curves.parquet (every milestone's
val1 probe), both from scripts/ssl_collect.py (b). Outputs land beside this script.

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
SSL_RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
SSL_CURVES = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
PROBE_ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8", "d1024_L8"]  # d1024 = base run + continuation
SERIES = {  # (experiment, init_name) -> series label; as Fig 2
    ("finetune_frozen_full", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
PROBE_COLORS = {"pretrained": "#eb6834", "random init": "#8a8984"}
SIZES = (1000, 5000)

# ---------------------------------------------------------------- (a) downstream cross-sections
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
level = (
    pl.read_parquet(METRICS)
    .join(series, on=["experiment", "init_name"])
    .filter(pl.col("size").is_in(SIZES))
    .with_columns(pl.col("arch").str.extract(r"^d(\d+)").cast(pl.Int64).alias("d_model"))
    .group_by("series", "arch", "d_model", "size")
    .agg(pl.col("test_auroc").mean().alias("mean"), pl.col("test_auroc").std().alias("sd"),
         pl.col("test_auroc").min().alias("lo"), pl.col("test_auroc").max().alias("hi"),
         pl.len().alias("n_reps"))
    .sort("series", "d_model", "size")
)

# ---------------------------------------------------------------- (b) pretraining probe
ssl_runs, ssl_curves = pl.read_parquet(SSL_RUNS), pl.read_parquet(SSL_CURVES)
probe_rows = []
for arch in PROBE_ARCHS:
    hist = ssl_curves.filter(pl.col("arch") == arch).sort("step")  # every segment's milestones
    selected = ssl_runs.filter((pl.col("arch") == arch) & pl.col("selected")).row(0, named=True)  # the auto_best rule
    step0 = hist.filter(pl.col("step") == 0).row(0, named=True)
    probe_rows += [
        {"arch": arch, "d_model": int(arch[1:].split("_")[0]), "series": "pretrained",
         "step": selected["auto_best_step"], "top1": selected["auto_best_top1"], "auroc": selected["auto_best_auroc"],
         "max_step": hist["step"].max(), "best_auroc": hist["probe_auroc"].max()},
        {"arch": arch, "d_model": int(arch[1:].split("_")[0]), "series": "random init",
         "step": 0, "top1": step0["probe_top1"], "auroc": step0["probe_auroc"],
         "max_step": hist["step"].max(), "best_auroc": None},
    ]
probe = pl.DataFrame(probe_rows).sort("series", "d_model")
print(probe.select("arch", "series", "step", pl.col("top1").round(4), pl.col("auroc").round(4)))

# ---------------------------------------------------------------- panels
def x_width(values, angle=0):
    return alt.X("d_model:Q").scale(type="log").axis(values=values, format="d", labelAngle=angle, labelOverlap=False).title("model width (d_model)")


def cross_section(size, first):
    d = level.filter(pl.col("size") == size)
    x = x_width(sorted(d["d_model"].unique()))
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
        width=210, height=220, title=alt.TitleParams(f"n = {size:,} labelled windows", fontWeight="normal"))


probe_panel = (
    alt.Chart(probe).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        x_width(sorted(probe["d_model"].unique()), angle=-35),
        alt.Y("auroc:Q").scale(zero=False).title("val1 linear-probe AUROC"),
        alt.Color("series:N").scale(domain=list(PROBE_COLORS), range=list(PROBE_COLORS.values())).title(None))
    .properties(width=260, height=220, title=alt.TitleParams("pretrained encoder, no labels", fontWeight="normal"))
)

panel_a = alt.hconcat(cross_section(SIZES[0], True), cross_section(SIZES[1], False), spacing=8).properties(
    title=alt.TitleParams("a", anchor="start", fontWeight="bold", fontSize=13))
panel_b = probe_panel.properties(title=alt.TitleParams("b", anchor="start", fontWeight="bold", fontSize=13))
chart = (
    alt.hconcat(panel_a, panel_b, spacing=50)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "fig3_capacity_scaling.svg"))
chart.save(str(OUT / "fig3_capacity_scaling.png"), ppi=300)

stats = {
    "a": {"metric": "val3 AUROC of the val2-selected checkpoint; mean over reps, whiskers min-max",
          "source": str(METRICS.relative_to(ROOT)), "ipd_floor_auroc": FLOOR, "rows": level.to_dicts()},
    "b": {"metric": "val1 probe AUROC / top-1 at the auto_best checkpoint (argmax probe top-1) and at step 0",
          "sources": {"runs": str(SSL_RUNS.relative_to(ROOT)), "curves": str(SSL_CURVES.relative_to(ROOT))},
          "rows": probe.to_dicts()},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/fig3_capacity_scaling.svg/.png and stats.json")
