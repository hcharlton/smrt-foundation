"""Supplement Fig S7: what a per-read AUROC becomes once reads are averaged.

Every endpoint in this paper is a per-read, per-site, single-view score. A
site-level call averages the scores of the reads covering the site. This
figure converts measured per-read AUROC values into site-level AUROC as a
function of the number of reads averaged, under one explicit model.

Model (binormal, equal variance). Per-read scores are Gaussian with the same
standard deviation sigma in both classes and means mu_0 (unmethylated) and
mu_1 (methylated). Write d = (mu_1 - mu_0) / sigma. Then

    AUROC_1 = Phi(d / sqrt(2)),    so    d = sqrt(2) * Phi^-1(AUROC_1),

where Phi is the standard normal CDF. The mean of k reads with independent
scores keeps the class means and has standard deviation sigma / sqrt(k), so
its separation is d * sqrt(k) and

    AUROC_k = Phi(d * sqrt(k) / sqrt(2)) = Phi(sqrt(k) * Phi^-1(AUROC_1)).

The number of reads needed to reach a target site-level AUROC T is

    k(T) = (Phi^-1(T) / Phi^-1(AUROC_1))^2.

Assumptions: (1) per-read scores are binormal with equal variance; (2) the
reads covering a site are conditionally independent given the site's state;
(3) every read at the site has the same state (no heterogeneity between
molecules); (4) AUROC_1 is the balanced val3 AUROC of one strand view. Any
violation of (2) or (3) lowers the true site-level AUROC, so the curves are
what this model predicts, not a measurement. The two strand views of one
molecule are k = 2 under the same assumptions.

Inputs: data/02_analysis/ft_metrics.parquet (per-read AUROC of four cells,
mean over replicates) and analysis/5mc_ipd_floor/stats.json (the no-model
floor, drawn as a fifth curve). Outputs land beside this script.

  python report/supplement/aggregation_theory/plot.py
"""

import json
import math
from pathlib import Path
from statistics import NormalDist

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
CELLS = {  # label -> (experiment, init_name, arch, size); per-read AUROC = mean over replicates
    "d128, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d128_L4", 1000),
    "d768, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d768_L8", 1000),
    "d768, SSL fine-tuned, 10k labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 10000),
    "d768, SSL fine-tuned, 8M labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 8000000),
}
FLOOR_LABEL = "single-position IPD, no model"
K = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
TARGETS = (0.95, 0.99)
COLORS = {FLOOR_LABEL: "#8a8984", **dict(zip(CELLS, ["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]))}
Phi, Phi_inv = NormalDist().cdf, NormalDist().inv_cdf


def auroc_k(auroc_1, k):
    return Phi(math.sqrt(k) * Phi_inv(auroc_1))


def reads_needed(auroc_1, target):
    return (Phi_inv(target) / Phi_inv(auroc_1)) ** 2


# ---------------------------------------------------------------- per-read AUROC of the four cells
ft = pl.read_parquet(METRICS)
per_read = {FLOOR_LABEL: FLOOR}
for label, (exp, init, arch, size) in CELLS.items():
    per_read[label] = float(ft.filter((pl.col("experiment") == exp) & (pl.col("init_name") == init)
                                      & (pl.col("arch") == arch) & (pl.col("size") == size))["test_auroc"].mean())

curves = pl.DataFrame([{"label": label, "auroc_1": a1, "k": k, "auroc_k": auroc_k(a1, k)}
                       for label, a1 in per_read.items() for k in K])
needed = pl.DataFrame([{"label": label, "auroc_1": a1, "target": t, "reads": reads_needed(a1, t)}
                       for label, a1 in per_read.items() for t in TARGETS])
sweep = pl.DataFrame([{"auroc_1": a1 / 1000, "target": t, "reads": reads_needed(a1 / 1000, t)}
                      for a1 in range(555, 951, 5) for t in TARGETS])
print(curves.pivot(on="k", index=["label", "auroc_1"], values="auroc_k").with_columns(pl.all().exclude("label").round(3)))
print(needed.pivot(on="target", index=["label", "auroc_1"], values="reads").with_columns(pl.all().exclude("label").round(1)))

# ---------------------------------------------------------------- panels
color = alt.Color("label:N").scale(domain=list(COLORS), range=list(COLORS.values())).title("per-read score")
Y_DOM = [0.5, 1.0]
guides = alt.Chart(pl.DataFrame({"y": list(TARGETS)})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
panel_a = alt.layer(
    guides,
    alt.Chart(curves).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=30)).encode(
        alt.X("k:Q").scale(type="log", base=2).axis(values=K, format="d", labelAngle=0).title("reads averaged per site (k)"),
        alt.Y("auroc_k:Q").scale(domain=Y_DOM).title("site-level AUROC under the model"), color),
).properties(width=330, height=240, title=alt.TitleParams("dashed rules: 0.95 and 0.99", fontWeight="normal"))

target_dash = alt.StrokeDash("target:N").scale(domain=list(TARGETS), range=[[1, 0], [5, 3]]).title("target site-level AUROC")
panel_b = alt.layer(
    alt.Chart(sweep).mark_line(strokeWidth=1.6, color="#52514e").encode(
        alt.X("auroc_1:Q").scale(domain=[0.55, 0.95]).title("per-read AUROC"),
        alt.Y("reads:Q").scale(type="log", domain=[1, 300]).title("reads needed"), target_dash),
    alt.Chart(needed).mark_point(filled=True, size=70).encode(alt.X("auroc_1:Q"), alt.Y("reads:Q"), color),
).properties(width=330, height=240, title=alt.TitleParams("reads needed to reach the target", fontWeight="normal"))

letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)
chart = (
    alt.hconcat(panel_a.properties(title=letter("a")), panel_b.properties(title=letter("b")), spacing=40)
    .resolve_scale(color="shared", strokeDash="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s7_aggregation_theory.svg"))
chart.save(str(OUT / "s7_aggregation_theory.png"), ppi=300)

stats = {
    "model": "binormal, equal variance; reads conditionally independent given the site state; one state per site",
    "formula": {"auroc_k": "Phi(sqrt(k) * Phi_inv(auroc_1))", "reads_needed": "(Phi_inv(target) / Phi_inv(auroc_1))^2"},
    "source": str(METRICS.relative_to(ROOT)),
    "cells": {label: {"experiment_init_arch_size": CELLS.get(label), "auroc_1": a1, "d_prime": math.sqrt(2) * Phi_inv(a1),
                      "auroc_k": {str(k): auroc_k(a1, k) for k in K},
                      "reads_needed": {str(t): reads_needed(a1, t) for t in TARGETS}}
              for label, a1 in per_read.items()},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/s7_aggregation_theory.svg/.png and stats.json")
