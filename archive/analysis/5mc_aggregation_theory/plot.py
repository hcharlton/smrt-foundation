"""Diagnostic, not in the manuscript: what a per-read AUROC becomes once the
reads covering a site are averaged, under an explicit model whose one free
parameter is measured on the benchmark.

Status. Built 2026-09-11 as supplement figure S7 (the reply to "is a per-read
AUROC of 0.71 useful") and dropped from the manuscript the same day
(docs/methodology.md 2026-09-11): the model assumes one modification state
across the reads covering a site, which describes the benchmark libraries,
bacterial motif methylation and clonal CpGs, but not allele-specific or
cell-mixed CpGs (a fraction, not a class) and not Fiber-seq m6A, where the
per-molecule footprint is the product. The paper's claims are comparative
and do not depend on it. Kept here as the record of the calculation.

Every endpoint in this paper is a per-read, per-site, single-strand-view
score. A site-level call averages the scores of the views covering the site:
two per molecule (the forward view and its reverse complement), so m
molecules give k = 2m views. This figure converts the measured per-read
AUROC of four cells into site-level AUROC as a function of molecule
coverage.

Model (binormal, equal variance, equicorrelated views). Per-view scores are
Gaussian with the same standard deviation sigma in both classes, means mu_0
(unmethylated) and mu_1 (methylated), and a fraction rho of their variance
shared by every view at the same site. Write d = (mu_1 - mu_0) / sigma. Then

    (1)  AUROC_1 = Phi(d / sqrt 2),  so  d = sqrt 2 * Phi^-1(AUROC_1)
    (2)  var(mean of k views) = sigma^2 (rho + (1 - rho) / k)
    (3)  AUROC_k = Phi( Phi^-1(AUROC_1) / sqrt(rho + (1 - rho) / k) )
    (4)  AUROC_inf = Phi( Phi^-1(AUROC_1) / sqrt rho )          (the ceiling)

where Phi is the standard normal CDF; rho = 0 gives the independent-views
case AUROC_k = Phi(sqrt k * Phi^-1(AUROC_1)). The molecules needed for a
target T are m = (1 - rho) / (2 (v - rho)) with v = (Phi^-1(AUROC_1) /
Phi^-1(T))^2, and T is unreachable when v <= rho. The per-read AUROC at
which the ceiling reaches T is Phi(Phi^-1(T) sqrt rho): 0.699 for T = 0.95
and 0.769 for T = 0.99 at rho = 0.10.

Measured on the rep-0 val3 dumps of the same four cells (assumptions.md
beside this script; numbers from the assumptions stats.json): the binormal
shape (rank and binormal AUROC agree within 0.003 for the low-label cells),
the two-view step (a molecule is worth 1.8 to 2.0 views) and the
within-class intraclass correlation of the logit by 8-mer context, 0.05 to
0.15, which is the rho drawn here. Assumed: one state per site, and that
the 8-mer ICC is the fraction shared at a site. Those two bounds run in
opposite directions. A site shares more than its 8-mer, so the true rho is
at least the ICC; but the ICC component is a function of known sequence, so
a caller that calibrates site scores per context can remove part of it.
Panel a therefore draws a band per cell, from rho = 0 (upper edge, dashed)
to the measured rho (lower edge, solid): for a single global threshold the
site-level AUROC lies at or below the solid edge. The two-view data cannot
place it inside the band: at k = 2 the difference between rho = 0 and
rho = 0.1 is 0.01, inside the binormal fit's error, while at k = 64 it is
0.07. Only site-level alignment (parked) can. Panel b shows the ceiling
(4) against the per-read AUROC for three values of rho, with the four cells
at their measured rho.

Heterogeneous sites (the case the model does not draw). For a site whose
reads carry the methylated state with fraction f, the quantity is f and the
estimate from the mean score is f_hat = (mean s - mu_0) / (mu_1 - mu_0).
Under independence its standard error is sqrt((f (1 - f) + 1 / d'^2) / k):
the first term is the sampling noise of a perfect per-read caller, the
second what the classifier adds, so the coverage needed relative to a
perfect caller at f = 0.5 is 1 + 4 / d'^2. The shared-context component
adds an error that coverage does not remove, sqrt(rho) / d' in fraction
units, unless scores are calibrated per context. Both numbers are written
per cell to stats.json under fraction_estimation.

Inputs: ft_metrics.parquet under data/02_analysis (per-read AUROC of the
four cells, mean over replicates); the assumptions stats.json under
analysis/5mc_aggregation_assumptions (rho per cell and the two-view
numbers); the 5mC IPD floor stats.json under analysis/5mc_ipd_floor (the
no-model reference, drawn at rho = 0 only since no rho is measured for it).
Outputs land beside this script.

  python analysis/5mc_aggregation_theory/plot.py
"""

import json
import math
from pathlib import Path
from statistics import NormalDist

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
ASSUMPTIONS = json.loads((ROOT / "analysis/5mc_aggregation_assumptions/stats.json").read_text())
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
CELLS = {  # label -> (experiment, init_name, arch, size); per-read AUROC = mean over replicates
    "d128, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d128_L4", 1000),
    "d768, frozen SSL, 1k labels": ("finetune_frozen_full", "ssl_58_best", "d768_L8", 1000),
    "d768, SSL fine-tuned, 10k labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 10000),
    "d768, SSL fine-tuned, 8M labels": ("finetune_stable_joint", "ssl_58_best", "d768_L8", 8000000),
}
FLOOR_LABEL = "single-position IPD, no model"
CONTEXT = "8-mer"  # the ICC context length taken as rho
VIEWS_PER_MOLECULE = 2
MOLECULES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
TARGETS = (0.95, 0.99)
RHO_SWEEP = ("0.05", "0.10", "0.15")
COLORS = {FLOOR_LABEL: "#8a8984", **dict(zip(CELLS, ["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]))}
Phi, Phi_inv = NormalDist().cdf, NormalDist().inv_cdf


def auroc_k(auroc_1, k, rho=0.0):
    return Phi(Phi_inv(auroc_1) / math.sqrt(rho + (1 - rho) / k))


def ceiling(auroc_1, rho):
    return Phi(Phi_inv(auroc_1) / math.sqrt(rho)) if rho > 0 else 1.0


def molecules_needed(auroc_1, target, rho=0.0):
    """Molecules (2 views each) whose mean reaches the target; None when the ceiling is below it."""
    v = (Phi_inv(auroc_1) / Phi_inv(target)) ** 2
    return None if v <= rho else (1 - rho) / (VIEWS_PER_MOLECULE * (v - rho))


def min_auroc_1(target, rho):
    return Phi(Phi_inv(target) * math.sqrt(rho))


# ---------------------------------------------------------------- per-read AUROC and rho of the four cells
ft = pl.read_parquet(METRICS)
per_read, rho = {FLOOR_LABEL: FLOOR}, {}
for label, (exp, init, arch, size) in CELLS.items():
    per_read[label] = float(ft.filter((pl.col("experiment") == exp) & (pl.col("init_name") == init)
                                      & (pl.col("arch") == arch) & (pl.col("size") == size))["test_auroc"].mean())
    rho[label] = float(ASSUMPTIONS[label]["context"][CONTEXT]["rho"])

rows = []
for label, a1 in per_read.items():
    for m in MOLECULES:
        k = VIEWS_PER_MOLECULE * m
        rows.append({"label": label, "m": m, "k": k, "upper": auroc_k(a1, k),
                     "lower": auroc_k(a1, k, rho[label]) if label in rho else None})
curves = pl.DataFrame(rows)
band = curves.filter(pl.col("lower").is_not_null())
sweep = pl.DataFrame([{"auroc_1": a / 1000, "rho": r, "ceiling": ceiling(a / 1000, float(r))}
                      for a in range(550, 951, 5) for r in RHO_SWEEP])
points = pl.DataFrame([{"label": label, "auroc_1": per_read[label], "rho": rho[label], "ceiling": ceiling(per_read[label], rho[label])}
                       for label in CELLS])
print(curves.pivot(on="m", index=["label"], values="lower").with_columns(pl.all().exclude("label").round(3)))
print(points.with_columns(pl.all().exclude("label").round(3)))

# ---------------------------------------------------------------- panels
color = alt.Color("label:N").scale(domain=list(COLORS), range=list(COLORS.values())).title("per-read score")
Y_DOM = [0.5, 1.0]
x_a = alt.X("m:Q").scale(type="log", base=2).axis(values=MOLECULES, format="d", labelAngle=0).title("molecules covering the site (2 views each)")
guides = alt.Chart(pl.DataFrame({"y": list(TARGETS)})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM))
panel_a = alt.layer(
    guides,
    alt.Chart(band).mark_area(opacity=0.2).encode(x_a, alt.Y("lower:Q").scale(domain=Y_DOM), alt.Y2("upper:Q"), color),
    alt.Chart(curves).mark_line(strokeWidth=1.2, strokeDash=[4, 3]).encode(x_a, alt.Y("upper:Q").scale(domain=Y_DOM), color),
    alt.Chart(band).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=30)).encode(
        x_a, alt.Y("lower:Q").scale(domain=Y_DOM).title("site-level AUROC under the model"), color),
).properties(width=330, height=240)

rho_dash = alt.StrokeDash("rho:N").scale(domain=list(RHO_SWEEP), range=[[2, 2], [1, 0], [6, 3]]).title("shared fraction rho")
panel_b = alt.layer(
    alt.Chart(pl.DataFrame({"y": list(TARGETS)})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=Y_DOM)),
    alt.Chart(sweep).mark_line(strokeWidth=1.6, color="#52514e").encode(
        alt.X("auroc_1:Q").scale(domain=[0.55, 0.95]).title("per-read AUROC"),
        alt.Y("ceiling:Q").scale(domain=Y_DOM).title("site-level AUROC ceiling (unlimited coverage)"), rho_dash),
    alt.Chart(points).mark_point(filled=True, size=80).encode(alt.X("auroc_1:Q"), alt.Y("ceiling:Q"), color),
).properties(width=330, height=240)

letter = lambda s, sub: alt.TitleParams(s, subtitle=sub, anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=10, subtitleColor="#52514e")
chart = (
    alt.hconcat(panel_a.properties(title=letter("a", "dashed: independent views (rho = 0); solid: rho measured by 8-mer context; band between; rules at 0.95 and 0.99")),
                panel_b.properties(title=letter("b", "ceiling at unlimited coverage; cells at their measured rho")), spacing=40)
    .resolve_scale(color="shared", strokeDash="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolOpacity=1)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "aggregation_theory.svg"))
chart.save(str(OUT / "aggregation_theory.png"), ppi=300)

# ---------------------------------------------------------------- stats
cells = {}
for label, a1 in per_read.items():
    r = rho.get(label)
    entry = {"experiment_init_arch_size": CELLS.get(label), "auroc_1": a1, "d_prime": math.sqrt(2) * Phi_inv(a1), "rho": r,
             "auroc_by_molecules": {str(m): {"independent": auroc_k(a1, VIEWS_PER_MOLECULE * m),
                                             "equicorrelated": auroc_k(a1, VIEWS_PER_MOLECULE * m, r) if r is not None else None}
                                    for m in MOLECULES},
             "ceiling": ceiling(a1, r) if r is not None else None,
             "molecules_needed": {str(t): {"independent": molecules_needed(a1, t),
                                           "equicorrelated": molecules_needed(a1, t, r) if r is not None else None}
                                  for t in TARGETS}}
    if label in CELLS:
        a = ASSUMPTIONS[label]
        corr = a["two_views"]["logit_correlation_within_pair"]
        r_pair = (corr["pos"] + corr["neg"]) / 2
        a1_rep0 = a["auroc_1_dump_rep0"]
        entry["rho_by_class"] = {"pos": a["context"][CONTEXT]["icc_pos"], "neg": a["context"][CONTEXT]["icc_neg"]}
        entry["two_view_check"] = {
            "auroc_1_rep0": a1_rep0, "pair_correlation": r_pair, "auroc_pair_measured": a["two_views"]["auroc_pair_mean"],
            "predicted_independent": auroc_k(a1_rep0, 2), "predicted_at_pair_correlation": auroc_k(a1_rep0, 2, r_pair),
            "predicted_at_rho": auroc_k(a1_rep0, 2, r)}
    cells[label] = entry

for e in cells.values():
    if e["rho"] is not None:
        d = e["d_prime"]
        e["fraction_estimation"] = {"one_over_dprime_sq": 1 / d ** 2, "coverage_multiplier_vs_perfect_caller_at_f_0.5": 1 + 4 / d ** 2,
                                    "context_floor_sd_of_fraction": math.sqrt(e["rho"]) / d}

stats = {
    "status": "diagnostic; was supplement S7, dropped from the manuscript 2026-09-11 (docs/methodology.md)",
    "model": "binormal, equal variance; every view at a site shares a fraction rho of the per-view variance; one state per site",
    "formulas": {"auroc_1": "Phi(d / sqrt 2)", "auroc_k": "Phi(Phi_inv(auroc_1) / sqrt(rho + (1 - rho) / k))",
                 "ceiling": "Phi(Phi_inv(auroc_1) / sqrt(rho))",
                 "molecules_needed": "(1 - rho) / (2 (v - rho)), v = (Phi_inv(auroc_1) / Phi_inv(target))^2; unreachable when v <= rho",
                 "min_auroc_1_for_ceiling": "Phi(Phi_inv(target) sqrt(rho))"},
    "unit": f"k counts single-strand views; a molecule contributes {VIEWS_PER_MOLECULE} (measured effective 1.8 to 2.0); panel a is in molecules m = k / {VIEWS_PER_MOLECULE}",
    "rho_source": f"within-class ICC(1) of the logit by {CONTEXT} context, mean of the two classes, rep-0 val3 dumps (assumptions stats.json)",
    "sources": [str(METRICS.relative_to(ROOT)), "analysis/5mc_aggregation_assumptions/stats.json", "analysis/5mc_ipd_floor/stats.json"],
    "min_auroc_1_for_ceiling": {r: {str(t): min_auroc_1(t, float(r)) for t in TARGETS} for r in RHO_SWEEP},
    "cells": cells,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/aggregation_theory.svg/.png and stats.json")
