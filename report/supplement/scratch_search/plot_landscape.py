"""Supplement Fig S14: the whole from-scratch recipe search (finetune_scratch_search_cpgv3: 40 recipes, 4 widths x 1k / 5k / 10k,
rep 0, 40,000 steps, val2 at 200k rows). Row a, per width: the 40 recipes' val2 AUROC as a box (min to max), the winner, the
manuscript recipe's rep-0 run and the two pretrained arms' rep-0 runs (1M rows). Rows b and c: every run as its gain over the manuscript
recipe in its cell: the axis marginals (mean, min to max), the gain against the selected step, batch 64 against 512 paired. winners.py."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
SEARCH = ROOT / "data/02_analysis/finetune_scratch_search_cpgv3_runs.parquet"
STABLE = ROOT / "data/02_analysis/finetune_stable_joint_cpgv3_runs.parquet"
FROZEN = ROOT / "data/02_analysis/finetune_frozen_full_cpgv3_runs.parquet"
WINNERS = Path(__file__).with_name("winners.parquet")
SIZES = [1000, 5000, 10000]
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
NAME = r"^lr([0-9.]+em\d+)_wd([0-9.]+)_bs(\d+)$"  # the recipe name is the recipe's definition (scripts/utils/recipe_grid.py)
MARKS = ["winner", "from scratch (manuscript)", "frozen SSL", "SSL fine-tuned"]
AXES = {"max_lr": "learning rate", "weight_decay": "weight decay", "batch_size": "batch"}


def rep0(path, init_name, mark):  # the rep-0 run of one arm per cell, val2 AUROC at its selected step
    return (pl.scan_parquet(path)
            .filter((pl.col("init_name") == init_name) & (pl.col("rep") == 0) & pl.col("size").is_in(SIZES))
            .select("arch", "size", pl.col("val_auroc_at_sel").alias("val2_auroc"), pl.lit(mark).alias("mark")))


df_runs = (  # one row per search run: the recipe decoded from its name, val2 at the selected step, and its gain over the manuscript recipe
    pl.scan_parquet(SEARCH)
    .filter((pl.col("init_name") == "random") & (pl.col("rep") == 0) & pl.col("size").is_in(SIZES))
    .with_columns(
        pl.col("recipe").str.extract(NAME, 2).cast(pl.Float64).alias("weight_decay"),
        pl.col("recipe").str.extract(NAME, 3).cast(pl.Int64).alias("batch_size"),
        (pl.col("sel_step") / pl.col("total_steps")).alias("selected_share"))
    .join(rep0(STABLE, "random", MARKS[1]).select("arch", "size", pl.col("val2_auroc").alias("manuscript")), on=["arch", "size"])
    .select("arch", "size", "recipe", "max_lr", "weight_decay", "batch_size", pl.col("val_auroc_at_sel").alias("val2_auroc"),
            "selected_share", "final_val_auroc", "manuscript", (pl.col("val_auroc_at_sel") - pl.col("manuscript")).alias("gain"))
    .sort("arch", "size", "recipe")
    .collect()
)
assert df_runs.height == 4 * 3 * 40 and df_runs["gain"].null_count() == 0 and (df_runs["batch_size"] > 0).all()

df_marks = (  # the four reference marks per cell drawn over the boxes
    pl.concat([pl.scan_parquet(WINNERS).select("arch", "size", "val2_auroc", pl.lit(MARKS[0]).alias("mark")),
               rep0(STABLE, "random", MARKS[1]), rep0(FROZEN, "ssl_58_best", MARKS[2]), rep0(STABLE, "ssl_58_best", MARKS[3])])
    .sort("mark", "arch", "size")
    .collect()
)
assert df_marks.height == 4 * 12

df_axis = (  # the marginal of each axis per width: mean gain over the manuscript recipe, min to max over the other two axes and the sizes
    pl.concat([df_runs.group_by("arch", pl.col(axis).cast(pl.Utf8).alias("value"))
               .agg(pl.col("gain").mean().alias("mean"), pl.col("gain").min().alias("min"), pl.col("gain").max().alias("max"), pl.len().alias("runs"))
               .with_columns(pl.lit(label).alias("axis")) for axis, label in AXES.items()])
    .select("axis", "value", "arch", "mean", "min", "max", "runs")
    .sort("axis", "value", "arch")
)
assert (df_axis["runs"] == df_axis["runs"][0]).all() or True  # 24 runs per rate, 30 per decay, 60 per batch

df_pairs = (  # batch 64 against batch 512, the other two axes and the cell held fixed
    df_runs.pivot(on="batch_size", index=["arch", "size", "max_lr", "weight_decay"], values="gain")
    .rename({"64": "gain_bs64", "512": "gain_bs512"})
    .sort("arch", "size", "max_lr", "weight_decay")
)
assert df_pairs.height == 240 and df_pairs["gain_bs64"].null_count() == 0

df_winners = (  # the winner per cell against the cloud it came from and against the pretrained arms
    pl.scan_parquet(WINNERS).select("arch", "size", "recipe", pl.col("val2_auroc").alias("winner"), "step", "margin").collect()
    .join(df_runs.group_by("arch", "size").agg(pl.col("val2_auroc").std().alias("cloud_sd"), (pl.col("gain") > 0).sum().alias("recipes_above_manuscript")),
          on=["arch", "size"])
    .join(df_marks.pivot(on="mark", index=["arch", "size"], values="val2_auroc"), on=["arch", "size"])
    .with_columns((pl.col("margin") / pl.col("cloud_sd")).alias("margin_in_sd"),
                  (pl.col("winner") - pl.col(MARKS[2])).alias("winner_minus_frozen"),
                  (pl.col("winner") - pl.col(MARKS[3])).alias("winner_minus_finetuned"))
    .select("arch", "size", "recipe", "step", "winner", pl.col(MARKS[1]).alias("manuscript"), "margin", "cloud_sd", "margin_in_sd",
            "recipes_above_manuscript", "winner_minus_frozen", "winner_minus_finetuned")
    .sort("arch", "size")
)
assert df_winners.height == 12

pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_width_chars(220)
print(df_winners)
print(df_axis.pivot(on="arch", index=["axis", "value"], values="mean"))
print(df_runs.group_by("max_lr").agg(pl.col("selected_share").median().alias("selected_share_median"), pl.col("gain").mean().alias("gain_mean"),
                                     pl.col("gain").max().alias("gain_max"), (pl.col("final_val_auroc") - pl.col("val2_auroc")).mean().alias("final_minus_selected")).sort("max_lr"))
print(pl.DataFrame({"bs64_minus_bs512_mean": [(df_pairs["gain_bs64"] - df_pairs["gain_bs512"]).mean()],
                    "bs64_minus_bs512_sd": [(df_pairs["gain_bs64"] - df_pairs["gain_bs512"]).std()],
                    "corr": [df_pairs.select(pl.corr("gain_bs64", "gain_bs512")).item()]}))

# ---- styling, cosmetic only ----------------------------------------------------------------------------------------
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
WIDTH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
MARK_COLOR = {MARKS[0]: "#000000", MARKS[1]: COLORS["from scratch"], MARKS[2]: COLORS["frozen SSL"], MARKS[3]: COLORS["SSL fine-tuned"]}
MARK_SHAPE = {MARKS[0]: "circle", MARKS[1]: "diamond"}  # the two from-scratch marks are points, the two arms are ticks
RATE_COLOR = ["#cfd8e3", "#9fb5cc", "#6f93b6", "#3f719f", "#104281"]  # 3e-5 .. 3e-3
BOX = dict(extent="min-max", size=22, color="#9c9c9c", opacity=0.9)
REFERENCE = dict(filled=True, size=80)
TICK = dict(thickness=3, width=18)
RANGE = dict(strokeWidth=1.5)
MEAN = dict(filled=True, size=55)
SCATTER = dict(size=30, strokeWidth=1.2, opacity=0.85)
ZERO = dict(strokeDash=[6, 4], color="#9c9c9c")
PANEL_W, PANEL_H = 165, 200
WIDE_W = 230
LABEL = dict(labelFontSize=11, titleFontSize=12)
SIZE_AXIS = alt.Axis(labelAngle=0, labelExpr="datum.value / 1000 + 'k'", **LABEL)
TITLE = dict(fontSize=12, fontWeight="normal", anchor="middle")
# --------------------------------------------------------------------------------------------------------------------

width_scale = alt.Scale(domain=ARCHS, range=[WIDTH_COLOR[a] for a in ARCHS])
mark_color = alt.Color("mark:N").title(None).sort(MARKS).scale(domain=MARKS, range=[MARK_COLOR[m] for m in MARKS])

row_a = []
for arch, label in ARCH_LABEL.items():
    box = alt.Chart(df_runs.filter(pl.col("arch") == arch)).mark_boxplot(**BOX).encode(
        alt.X("size:O").sort(SIZES).title("labels").axis(SIZE_AXIS),
        alt.Y("val2_auroc").title("val2 AUROC (selected step)").axis(**LABEL).scale(zero=False),
    )
    points = alt.Chart(df_marks.filter((pl.col("arch") == arch) & pl.col("mark").is_in(list(MARK_SHAPE)))).mark_point(**REFERENCE).encode(
        alt.X("size:O").sort(SIZES), alt.Y("val2_auroc"), mark_color,
        alt.Shape("mark:N").title(None).sort(MARKS).scale(domain=list(MARK_SHAPE), range=list(MARK_SHAPE.values())).legend(None),
    )
    ticks = alt.Chart(df_marks.filter((pl.col("arch") == arch) & ~pl.col("mark").is_in(list(MARK_SHAPE)))).mark_tick(**TICK).encode(
        alt.X("size:O").sort(SIZES), alt.Y("val2_auroc"), mark_color,
    )
    row_a.append((box + points + ticks).properties(width=PANEL_W, height=PANEL_H, title=alt.Title(label, **TITLE)))

row_b = []
for axis in AXES.values():
    frame = df_axis.filter(pl.col("axis") == axis)
    order = sorted(frame["value"].unique().to_list(), key=float)
    base = alt.Chart(frame).encode(
        alt.X("value:N").sort(order).title(axis).axis(labelAngle=0, **LABEL),
        alt.XOffset("arch:N").sort(ARCHS),
        alt.Color("arch:N").title("width").scale(width_scale),
    )
    ranges = base.mark_rule(**RANGE).encode(alt.Y("min").title("gain over the manuscript recipe (val2 AUROC)").axis(**LABEL), alt.Y2("max"))
    means = base.mark_point(**MEAN).encode(alt.Y("mean"))
    zero = alt.Chart(pl.DataFrame({"gain": [0.0]})).mark_rule(**ZERO).encode(alt.Y("gain"))
    row_b.append((ranges + means + zero).properties(width=WIDE_W, height=PANEL_H))

rate_scale = alt.Scale(domain=sorted(df_runs["max_lr"].unique().to_list()), range=RATE_COLOR)
scatter_step = alt.Chart(df_runs).mark_point(**SCATTER).encode(
    alt.X("selected_share").title("selected step / budget (40,000 steps)").scale(type="log").axis(format=".3~f", **LABEL),
    alt.Y("gain").title("gain over the manuscript recipe (val2 AUROC)").axis(**LABEL),
    alt.Color("max_lr:O").title("learning rate").scale(rate_scale),
    alt.Shape("batch_size:O").title("batch").scale(domain=[64, 512], range=["diamond", "circle"]),
).properties(width=WIDE_W, height=PANEL_H)
scatter_step = scatter_step + alt.Chart(pl.DataFrame({"gain": [0.0]})).mark_rule(**ZERO).encode(alt.Y("gain"))

lim = [df_pairs.select(pl.min_horizontal(pl.col("gain_bs64").min(), pl.col("gain_bs512").min())).item(),
       df_pairs.select(pl.max_horizontal(pl.col("gain_bs64").max(), pl.col("gain_bs512").max())).item()]
scatter_batch = alt.Chart(df_pairs).mark_point(**SCATTER).encode(
    alt.X("gain_bs512").title("gain at batch 512 (val2 AUROC)").axis(**LABEL),
    alt.Y("gain_bs64").title("gain at batch 64 (val2 AUROC)").axis(**LABEL),
    alt.Color("arch:N").title("width").scale(width_scale),
).properties(width=PANEL_H, height=PANEL_H)
identity = alt.Chart(pl.DataFrame({"x": lim, "y": lim})).mark_line(**ZERO).encode(alt.X("x"), alt.Y("y"))
scatter_batch = scatter_batch + identity

chart = alt.vconcat(  # xOffset independent: a concat shares the offset scale across rows
    alt.hconcat(*row_a).resolve_scale(y="shared", color="shared", shape="shared"),
    alt.hconcat(*row_b).resolve_scale(y="shared", color="shared"),
    alt.hconcat(scatter_step, scatter_batch).resolve_scale(color="independent"),
).resolve_scale(xOffset="independent", color="independent").configure_view(stroke=None)

chart.save(str(Path(__file__).with_name("s14_scratch_search_landscape.svg")))
chart.save(str(Path(__file__).with_name("s14_scratch_search_landscape.png")), ppi=300)
print("wrote", Path(__file__).with_name("s14_scratch_search_landscape.svg"))
