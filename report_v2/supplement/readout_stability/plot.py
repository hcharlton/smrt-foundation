"""Supplement Fig S3: the early-stopping lottery, and what the frozen readout and
the stable recipe change about it.

(a) val2 AUROC during training at n = 1k labelled windows, d128 and d768, every
    replicate as one thin line. Solid = frozen encoder (frozen SSL, frozen
    random; 100-step budget), dashed = the early-stopped end-to-end recipe
    (encoder LR 3e-4, stops where val loss stopped improving for 8 eval
    points), dotted = the stable end-to-end recipe (encoder LR 3e-5, no early
    stop, 120-step budget; the Fig 1c series).
(b) Frozen-probe val3 AUROC of the SSL encoder before and after end-to-end
    fine-tuning with the EARLY-STOPPED recipe at n = 1k and n = 10k
    (analysis/5mc_finetune_feature_drift, computed on that arm's checkpoints):
    at 1k the d128 features get worse, at 10k every architecture improves.
(c) Within-cell spread of the val3 endpoint across replicates for the SSL
    encoder under the three recipes, averaged over the four architectures
    (whiskers = range across architectures).

Sources: data/02_analysis/finetune_{example,frozen_full,stable_joint}_curves.parquet
(every val2 eval point of every run, from scripts/grid_collect.py) for (a),
analysis/5mc_finetune_feature_drift/stats.json for (b) and
data/02_analysis/ft_metrics.parquet for (c). Outputs land beside this script.

  python report/supplement/readout_stability/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
CURVES = {"finetune_frozen_full": ROOT / "data/02_analysis/finetune_frozen_full_curves.parquet",
          "finetune_example": ROOT / "data/02_analysis/finetune_example_curves.parquet",
          "finetune_stable_joint": ROOT / "data/02_analysis/finetune_stable_joint_curves.parquet"}
DRIFT = json.loads((ROOT / "analysis/5mc_finetune_feature_drift/stats.json").read_text())["rows"]
SERIES = {  # (experiment, init_name) -> (label, recipe)
    ("finetune_frozen_full", "ssl_58_best"): ("frozen SSL", "frozen"),
    ("finetune_frozen_full", "random"): ("frozen random", "frozen"),
    ("finetune_example", "ssl_58_best"): ("SSL fine-tuned (early-stopped)", "early-stopped"),
    ("finetune_example", "random"): ("from scratch (early-stopped)", "early-stopped"),
    ("finetune_stable_joint", "ssl_58_best"): ("SSL fine-tuned (stable)", "stable"),
    ("finetune_stable_joint", "random"): ("from scratch (stable)", "stable"),
}
COLORS = {"frozen SSL": "#eb6834", "frozen random": "#8a8984",
          "SSL fine-tuned (early-stopped)": "#e34948", "from scratch (early-stopped)": "#b58cd6",
          "SSL fine-tuned (stable)": "#2a78d6", "from scratch (stable)": "#4a3aa7"}
DASH = {"frozen": [1, 0], "early-stopped": [5, 3], "stable": [2, 2]}
SPREAD = {"finetune_frozen_full": "frozen SSL", "finetune_example": "SSL fine-tuned (early-stopped)",
          "finetune_stable_joint": "SSL fine-tuned (stable)"}
TRAJ_N, TRAJ_ARCHS = 1000, ("d128_L4", "d768_L8")
SPREAD_SIZES = (1000, 5000, 10000)

# ---------------------------------------------------------------- (a) trajectories, every replicate
frames = []
for (exp, init), (label, recipe) in SERIES.items():
    runs = pl.read_parquet(CURVES[exp]).filter((pl.col("init_name") == init) & (pl.col("size") == TRAJ_N))
    for arch in TRAJ_ARCHS:
        d = runs.filter(pl.col("arch") == arch).sort("rep", "step")
        frames.append(d.select("step", "val_auroc").with_columns(
            pl.lit(label).alias("series"), pl.lit(recipe).alias("recipe"),
            pl.lit(arch).alias("arch"), d["rep"]))
traj = pl.concat(frames)
print(traj.group_by("series", "arch").agg(pl.col("rep").n_unique().alias("reps"), pl.col("step").max().alias("last_step")).sort("series", "arch"))

# ---------------------------------------------------------------- (b) feature drift (early-stopped checkpoints)
drift = pl.DataFrame(DRIFT).unpivot(index=["arch", "n"], on=["pre", "post"], variable_name="state", value_name="auroc")
drift = drift.with_columns(pl.col("state").replace({"pre": "pretrained encoder", "post": "after fine-tuning"}))

# ---------------------------------------------------------------- (c) within-cell spread of the endpoint, three recipes
spread = (
    pl.read_parquet(METRICS)
    .filter((pl.col("init_name") == "ssl_58_best") & pl.col("size").is_in(SPREAD_SIZES) & pl.col("experiment").is_in(list(SPREAD)))
    .with_columns(pl.col("experiment").replace_strict(SPREAD, return_dtype=pl.Utf8).alias("series"))
    .group_by("series", "arch", "size").agg(pl.col("test_auroc").std().alias("sd"))
    .group_by("series", "size").agg(pl.col("sd").mean().alias("mean"), pl.col("sd").min().alias("lo"), pl.col("sd").max().alias("hi"))
    .with_columns(pl.col("size").replace_strict({1000: "1k", 5000: "5k", 10000: "10k"}, return_dtype=pl.Utf8).alias("n"))
    .sort("series", "size")
)
print(spread)

# ---------------------------------------------------------------- panels
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)


def trajectory_panel(arch, first):
    d = traj.filter(pl.col("arch") == arch)
    y = alt.Y("val_auroc:Q").scale(zero=False).title("val2 AUROC" if first else None)
    return alt.Chart(d).mark_line(strokeWidth=1.2, opacity=0.8).encode(
        alt.X("step:Q").title("training step"), y if first else y.axis(labels=False, ticks=False), series_color,
        alt.StrokeDash("recipe:N").scale(domain=list(DASH), range=list(DASH.values())).legend(None),
        alt.Detail("rep:N"),
    ).properties(width=250, height=200, title=alt.TitleParams(f"{arch}, n = {TRAJ_N:,}", fontWeight="normal"))


drift_color = alt.Color("state:N").scale(domain=["pretrained encoder", "after fine-tuning"],
                                         range=[COLORS["frozen SSL"], COLORS["SSL fine-tuned (early-stopped)"]]).title(None)
drift_panels = []
for i, n in enumerate(sorted(drift["n"].unique())):
    d = drift.filter(pl.col("n") == n)
    y = alt.Y("arch:N").sort(list(dict.fromkeys(drift["arch"]))).title(None if i else "architecture")
    x = alt.X("auroc:Q").scale(zero=False).title("frozen-probe val3 AUROC")
    connector = alt.Chart(d.pivot(on="state", index="arch", values="auroc")).mark_rule(color="#9c9c9c").encode(
        y, alt.X("pretrained encoder:Q"), alt.X2("after fine-tuning:Q"))
    dots = alt.Chart(d).mark_point(filled=True, size=70).encode(x, y, drift_color)
    drift_panels.append(alt.layer(connector, dots).properties(
        width=170, height=120, title=alt.TitleParams(f"early-stopped fine-tuning at n = {n:,}", fontWeight="normal")))

spread_x = alt.X("n:O").sort(["1k", "5k", "10k"]).title("labelled windows").axis(labelAngle=0)
spread_color = alt.Color("series:N").scale(domain=list(SPREAD.values()), range=[COLORS[s] for s in SPREAD.values()]).title(None)
spread_panel = alt.layer(
    alt.Chart(spread).mark_rule(strokeWidth=1.2).encode(spread_x, alt.Y("lo:Q"), alt.Y2("hi:Q"), spread_color),
    alt.Chart(spread).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
        spread_x, alt.Y("mean:Q").title("sd of val3 AUROC over replicates"), spread_color),
).properties(width=170, height=200, title=alt.TitleParams("endpoint spread, SSL encoder", fontWeight="normal"))

letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)
row_a = alt.hconcat(trajectory_panel(TRAJ_ARCHS[0], True), trajectory_panel(TRAJ_ARCHS[1], False), spacing=8).properties(title=letter("a"))
row_b = alt.hconcat(*drift_panels, spacing=8).properties(title=letter("b"))
chart = (
    alt.vconcat(row_a, alt.hconcat(row_b, spread_panel.properties(title=letter("c")), spacing=40).resolve_scale(color="independent"), spacing=24)
    .resolve_scale(color="independent")  # panels b and c carry their own colour scales (else Vega merges the domains)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s3_readout_stability.svg"))
chart.save(str(OUT / "s3_readout_stability.png"), ppi=300)

stats = {
    "a": {"source": {exp: str(p.relative_to(ROOT)) for exp, p in CURVES.items()},
          "rows": "val2 AUROC at every eval point, all replicates at n = 1000",
          "runs": traj.group_by("series", "arch").agg(pl.col("rep").n_unique().alias("reps"),
                                                       pl.col("step").max().alias("last_step")).sort("series", "arch").to_dicts()},
    "b": {"source": "analysis/5mc_finetune_feature_drift/stats.json", "checkpoints": "finetune_example (early-stopped recipe)", "rows": DRIFT},
    "c": {"source": str(METRICS.relative_to(ROOT)), "rows": spread.to_dicts()},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/s3_readout_stability.svg/.png and stats.json")
