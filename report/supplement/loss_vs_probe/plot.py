"""Supplement Fig S10: would the training loss have selected the pretraining checkpoint the probe selected?

The pretraining checkpoint behind every downstream run was chosen with a linear probe trained on 250k
labelled CpG windows per class and scored at every 10,000-step milestone (the auto_best rule: first argmax
of probe top-1). A label-free rule would read the training loss instead. This figure puts the two side by
side per milestone, for the report's encoders (ssl_58, pretrained on the earlier corpus build) and for the
same recipe pretrained again on the corrected corpus (ssl_64).

(a) ssl_58, one panel per width: the training loss at each milestone (mean of the per-step masked
    reconstruction loss over the 10,000 steps ending there) against the probe top-1 at that milestone,
    milestones joined in step order. Diamond: the probe argmax, the checkpoint every downstream run uses.
    Open circle: the last milestone, what a "train to the end" rule takes.
(b) ssl_58, the same milestones as ranks: rank by loss (1 = lowest) against rank by probe top-1
    (1 = highest). A monotone relation lies on the dashed identity line; milestones the loss ranks early
    but the probe does not sit off it. The panel title gives the correlation of the two ranks as drawn
    (+1 = every milestone on the line); it is the negative of the printed Spearman r of loss against probe.
(c), (d) The same for ssl_64. Its d256 run is drawn as far as it has got (the panel title says to which
    step of its budget) and is rendered again as it continues.

The probes of the two families are not comparable to each other: ssl_58's ran on the earlier build of
the CpG windows after training (the val1 reprobe), ssl_64's on the corrected windows during training.
Within a family, the loss-against-probe relation is what the figure shows. The training loss is measured
on random crops of the corpus; there is no held-out pretraining split. ssl_64's budget per width is
ssl_58's last milestone (its total_steps), read from the ssl_58 milestones.

Printed per family and width, what the log row quotes: Spearman r of the loss against probe top-1 and
against probe AUROC (negative when lower loss goes with a higher probe), the step and probe at the argmax, at the last milestone and at the lowest-loss
milestone, last minus argmax, and the loss range over all milestones and over the last tenth of them.

Sources: data/02_analysis/ssl_loss_milestones.parquet and ssl64_probe_curves.parquet
(scripts/ssl_curves_collect.py), ssl_probe_curves.parquet and ssl_runs.parquet (scripts/ssl_collect.py;
the ssl_58 argmax is asserted equal to the recorded auto_best_step). Outputs land beside this script.

  python report/supplement/loss_vs_probe/plot.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LOSS = ROOT / "data/02_analysis/ssl_loss_milestones.parquet"
PROBE_58 = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
RUNS_58 = ROOT / "data/02_analysis/ssl_runs.parquet"
PROBE_64 = ROOT / "data/02_analysis/ssl64_probe_curves.parquet"
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}  # d1024 excluded
FAMILIES = {"ssl_58": "ssl_58, the report's encoders (probe on the earlier windows)",
            "ssl_64": "ssl_64, the corrected corpus (probe on the corrected windows)"}
GREY, INK = "#9c9c9c", "#33302e"
W, H = 180, 150

# ---------------------------------------------------------------- data
loss = pl.read_parquet(LOSS).filter(pl.col("arch").is_in(list(ARCHS))).select("family", "arch", "step", "loss_mean")
probe = pl.concat([
    pl.read_parquet(PROBE_58).select("arch", "step", "probe_top1", "probe_auroc").with_columns(pl.lit("ssl_58").alias("family")),
    pl.read_parquet(PROBE_64).select("arch", "step", "probe_top1", "probe_auroc").with_columns(pl.lit("ssl_64").alias("family")),
]).filter(pl.col("arch").is_in(list(ARCHS)))
runs = pl.read_parquet(RUNS_58).filter(pl.col("selected") & pl.col("arch").is_in(list(ARCHS)))
auto_best = dict(zip(runs["arch"].to_list(), runs["auto_best_step"].to_list()))
budget = {a: int(loss.filter((pl.col("family") == "ssl_58") & (pl.col("arch") == a))["step"].max()) for a in ARCHS}
joined = loss.join(probe, on=["family", "arch", "step"], how="inner").sort("family", "arch", "step")  # step 0 has no loss
assert joined.height == loss.height == probe.filter(pl.col("step") > 0).height, "a milestone without its probe row, or the reverse"


def rank(x):
    """Average ranks, 1 = smallest; tied values share their mean rank."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    uniq, inv, count = np.unique(x, return_inverse=True, return_counts=True)
    if (count > 1).any():
        r = np.bincount(inv, weights=r)[inv] / count[inv]
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


frames, stats = {}, {}
for family in FAMILIES:
    for arch in ARCHS:
        g = joined.filter((pl.col("family") == family) & (pl.col("arch") == arch))
        lo, t1, au, steps = (g[c].to_numpy() for c in ("loss_mean", "probe_top1", "probe_auroc", "step"))
        i_best, i_low, i_last = int(np.argmax(t1)), int(np.argmin(lo)), len(g) - 1  # first argmax = the auto_best rule
        if family == "ssl_58":
            assert steps[i_best] == auto_best[arch], f"{arch}: argmax {steps[i_best]} is not the recorded auto_best_step {auto_best[arch]}"
        idx = np.arange(len(g))
        frames[family, arch] = g.with_columns(pl.Series("loss_rank", rank(lo)), pl.Series("probe_rank", rank(-t1)),
                                              pl.Series("is_argmax", idx == i_best), pl.Series("is_last", idx == i_last))
        late = lo[-max(1, len(lo) // 10):]
        stats[family, arch] = {
            "n": len(g), "r_top1": spearman(lo, t1), "r_auroc": spearman(lo, au),
            "argmax_step": int(steps[i_best]), "argmax_top1": float(t1[i_best]), "argmax_auroc": float(au[i_best]),
            "last_step": int(steps[i_last]), "last_top1": float(t1[i_last]), "last_auroc": float(au[i_last]),
            "low_step": int(steps[i_low]), "low_top1": float(t1[i_low]), "low_auroc": float(au[i_low]),
            "loss_range": float(lo.max() - lo.min()), "late_loss_range": float(late.max() - late.min()), "budget": budget[arch]}

for (family, arch), s in stats.items():
    print(f"{family} {arch}: {s['n']} milestones; Spearman loss vs top-1 {s['r_top1']:+.3f}, vs AUROC {s['r_auroc']:+.3f}; "
          f"argmax step {s['argmax_step']:,} top-1 {s['argmax_top1']:.4f} AUROC {s['argmax_auroc']:.4f}; "
          f"last step {s['last_step']:,} top-1 {s['last_top1']:.4f} AUROC {s['last_auroc']:.4f}; "
          f"last minus argmax top-1 {s['last_top1'] - s['argmax_top1']:+.4f} AUROC {s['last_auroc'] - s['argmax_auroc']:+.4f}; "
          f"lowest loss at step {s['low_step']:,} top-1 {s['low_top1']:.4f} AUROC {s['low_auroc']:.4f}; "
          f"loss range {s['loss_range']:.4f}, over the last tenth of the milestones {s['late_loss_range']:.4f}; budget {s['budget']:,}")

# ---------------------------------------------------------------- panels
letter = lambda s, sub: alt.TitleParams(s, subtitle=sub, anchor="start", fontWeight="bold", fontSize=13,
                                        subtitleFontSize=10, subtitleColor=INK)
title = lambda text, sub: alt.TitleParams(text, subtitle=sub, fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
million = lambda step: f"{step / 1e6:.2f}M"


def panel(g, color, x, y, x_title, y_title, y_scale, identity):
    """Milestones as small points, the probe argmax as a filled diamond, the last milestone as an open
    circle; the loss panels join the milestones in step order, the rank panels draw the identity line."""
    base = alt.Chart(g)
    x_enc, y_enc = alt.X(x).scale(zero=False).title(x_title), alt.Y(y).scale(**y_scale).title(y_title)
    layers = [base.mark_point(filled=True, size=14, opacity=0.7, color=color).encode(x_enc, y_enc),
              base.transform_filter(alt.datum.is_argmax == True).mark_point(shape="diamond", filled=True, size=130, color=color, stroke=INK, strokeWidth=1).encode(x_enc, y_enc),  # noqa: E712
              base.transform_filter(alt.datum.is_last == True).mark_point(filled=False, size=130, color=INK, strokeWidth=1.5).encode(x_enc, y_enc)]  # noqa: E712
    if identity:  # rank panel: the identity line, no path (500 milestones in step order is a hairball)
        layers.insert(0, alt.Chart(pl.DataFrame({"r": [1, g.height]})).mark_line(strokeDash=[4, 4], color=GREY).encode(alt.X("r:Q"), alt.Y("r:Q")))
    else:  # loss panel: the milestones joined in step order
        layers.insert(0, base.mark_line(strokeWidth=0.6, opacity=0.5, color=color).encode(x_enc, y_enc, alt.Order("step:Q")))
    return alt.layer(*layers).properties(width=W, height=H)


rows, letters = [], iter("abcd")
for family, label in FAMILIES.items():
    top1 = joined.filter(pl.col("family") == family)["probe_top1"]
    y_dom = [float(top1.min()) - 0.005, float(top1.max()) + 0.005]
    probe_title = "probe top-1 (earlier windows)" if family == "ssl_58" else "probe top-1 (corrected windows)"
    values, ranks = [], []
    for i, (arch, color) in enumerate(ARCHS.items()):
        g, s = frames[family, arch], stats[family, arch]
        progress = f" (to {million(s['last_step'])} of {million(s['budget'])} steps)" if s["last_step"] < s["budget"] else ""
        p = panel(g, color, "loss_mean:Q", "probe_top1:Q", "training loss at the milestone", probe_title if i == 0 else None, {"domain": y_dom}, False)
        values.append(p.properties(title=title(arch + progress, f"argmax {million(s['argmax_step'])}, last {million(s['last_step'])}")))
        p = panel(g, color, "loss_rank:Q", "probe_rank:Q", "rank by loss (1 = lowest)", "rank by probe top-1 (1 = highest)" if i == 0 else None, {"zero": False}, True)
        ranks.append(p.properties(title=title(arch, f"rank correlation {-s['r_top1']:+.2f}")))
    rows.append(alt.hconcat(*values, spacing=18).properties(title=letter(
        next(letters), f"{label}: loss against probe per milestone; diamond = probe argmax (the selected checkpoint), open circle = last milestone")))
    rows.append(alt.hconcat(*ranks, spacing=18).properties(title=letter(next(letters), f"{label}: the same milestones as ranks")))

chart = (
    alt.vconcat(*rows, spacing=26)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s10_loss_vs_probe.svg"))
chart.save(str(OUT / "s10_loss_vs_probe.png"), ppi=300)
print(f"wrote {OUT}/s10_loss_vs_probe.svg/.png")
