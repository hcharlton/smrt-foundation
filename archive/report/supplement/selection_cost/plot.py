"""Supplement Fig S9: what selecting the checkpoint inside a fine-tune run is worth, 5mC.

(a) The label ladder scored twice on val2, one panel per width: at the selected
    step (the checkpoint with the highest val2 accuracy, the one every reported
    number comes from; solid) and at the last step of the run's budget, where no
    validation label chooses the checkpoint (dashed). val2 AUROC on 1,000,000
    class-balanced rows, mean over replicates. The distance between the solid
    and the dashed line of one colour is what the selection is worth for that
    series; the distance between two dashed lines is the lift without it.
(b) Where the selected step lies in the budget: selected step over the number
    of steps in the budget, median over replicates, whiskers min to max.
    1 = the last step was selected.

Both scorings are on val2, so no split changes between them. The val3 score of
the selected checkpoint, the paired lifts and the m6A runs (whose val2 metric
carries the sigmoid ties and is not drawn) are in the csv files that
make_table.py writes beside this script. The frozen arm and the end-to-end arm
have their own budgets (100 and 120 steps at 1k).

Sources: data/02_analysis/ft_metrics.parquet for the selected step and the two
curves parquets for every val2 evaluation of every run. Everything is computed
here; the script writes the figure and nothing else.

  python report/supplement/selection_cost/plot.py
"""

import math
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "data/02_analysis/ft_metrics.parquet"
CURVES = {"finetune_frozen_full_cpgv3": ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet",
          "finetune_stable_joint_cpgv3": ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet"}
SERIES = {  # (experiment, init_name) -> series label
    ("finetune_frozen_full_cpgv3", "ssl_58_best"): "frozen SSL",
    ("finetune_stable_joint_cpgv3", "ssl_58_best"): "SSL fine-tuned",
    ("finetune_stable_joint_cpgv3", "random"): "from scratch",
}
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
DASH = {"selected step": [1, 0], "last step of the budget": [4, 3]}
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
LADDER = [1000, 5000, 10000, 100000, 8000000]
RUN = ["series", "arch", "size", "rep"]
PANEL_W, PANEL_H = 210, 190

# ---------------------------------------------------------------- data: one row per run
series = pl.DataFrame([{"experiment": e, "init_name": i, "series": s} for (e, i), s in SERIES.items()])
selected = (pl.read_parquet(METRICS).join(series, on=["experiment", "init_name"])
            .select(*RUN, pl.col("step").alias("selected_step")))
curves = pl.concat([pl.read_parquet(path)
                    .select(pl.lit(experiment).alias("experiment"), "init_name", "arch",
                            pl.col("size").cast(pl.Int64), pl.col("rep").cast(pl.Int64), "step", "val_auroc")
                    for experiment, path in CURVES.items()])
curves = curves.join(series, on=["experiment", "init_name"]).select(*RUN, "step", "val_auroc")

at_selected = curves.rename({"step": "selected_step", "val_auroc": "selected step"})
at_last = curves.group_by(RUN).agg(pl.col("step").max().alias("last_step"),
                                   pl.col("val_auroc").sort_by("step").last().alias("last step of the budget"))
runs = (selected.join(at_selected, on=RUN + ["selected_step"]).join(at_last, on=RUN)
        .with_columns((pl.col("selected_step") / pl.col("last_step")).alias("share")))
assert runs.height == selected.height == 180, "a selected step is missing from a trajectory, or a run is missing"

levels = (runs.unpivot(on=list(DASH), index=RUN, variable_name="scoring", value_name="auroc")
          .group_by("series", "arch", "size", "scoring").agg(pl.col("auroc").mean())
          .sort("series", "arch", "scoring", "size"))
share = (runs.group_by("series", "arch", "size")
         .agg(pl.col("share").median().alias("median"), pl.col("share").min().alias("lo"), pl.col("share").max().alias("hi"))
         .sort("series", "arch", "size"))
print(levels.filter(pl.col("size") == 1000).pivot(on="scoring", index=["arch", "series"], values="auroc").sort("arch", "series"))
print(share.filter(pl.col("size") == 1000))

# ---------------------------------------------------------------- panels
series_color = alt.Color("series:N").scale(domain=list(COLORS), range=list(COLORS.values())).title(None)
scoring_dash = alt.StrokeDash("scoring:N").scale(domain=list(DASH), range=list(DASH.values())).title(None)
x = alt.X("size:Q").scale(type="log").axis(values=LADDER, format="~s", labelAngle=-35, labelOverlap=False).title("labelled windows")
auroc_dom = [math.floor(levels["auroc"].min() * 20) / 20, math.ceil(levels["auroc"].max() * 20) / 20]


def title(arch):
    return alt.TitleParams(ARCH_LABEL[arch], fontWeight="normal")


def y_axis(y, first):
    """Every panel of a row shares the y range; only the first one shows it."""
    return y if first else y.axis(labels=False, ticks=False).title(None)


def ladder_panel(arch, first):
    d = levels.filter(pl.col("arch") == arch)
    y = y_axis(alt.Y("auroc:Q").scale(domain=auroc_dom).title("val2 AUROC"), first)
    lines = alt.Chart(d).mark_line(strokeWidth=1.8).encode(x, y, series_color, scoring_dash)  # points apart, so the legend draws the dash
    points = alt.Chart(d).mark_point(filled=True, size=28, opacity=1).encode(x, y, series_color)
    return alt.layer(lines, points).properties(width=PANEL_W, height=PANEL_H, title=title(arch))


def share_panel(arch, first):
    d = share.filter(pl.col("arch") == arch)
    y = alt.Y("median:Q").scale(domain=[0, 1]).title("selected step / steps in the budget")
    whiskers = alt.Chart(d).mark_rule(strokeWidth=1.2).encode(x, alt.Y("lo:Q").scale(domain=[0, 1]), alt.Y2("hi:Q"), series_color)
    lines = alt.Chart(d).mark_line(strokeWidth=1.8, point=alt.OverlayMarkDef(filled=True, size=28)).encode(x, y_axis(y, first), series_color)
    return alt.layer(whiskers, lines).properties(width=PANEL_W, height=PANEL_H, title=title(arch))


letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)
row_a = alt.hconcat(*[ladder_panel(a, i == 0) for i, a in enumerate(ARCH_LABEL)], spacing=8).properties(title=letter("a"))
row_b = alt.hconcat(*[share_panel(a, i == 0) for i, a in enumerate(ARCH_LABEL)], spacing=8).properties(title=letter("b"))
chart = (
    alt.vconcat(row_a, row_b, spacing=24)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s9_selection_cost.svg"))
chart.save(str(OUT / "s9_selection_cost.png"), ppi=300)
print(f"wrote {OUT}/s9_selection_cost.svg/.png")
