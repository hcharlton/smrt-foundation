"""Supplement Fig S14: the whole from-scratch recipe search (40 recipes, 4 widths x 1k / 2k / 5k / 10k, three label partitions no
arm uses, 10,000 steps), scored by selection-half AUROC at the selected step, mean over the three partitions. Row a, per width:
the 40 recipes as a box (min to max), the winner, and the three series of the main figures on their own 25 partitions. Rows b
and c: every recipe as its gain over the median recipe of its cell: the axis marginals, the gain against the selected step, batch 64 against 512."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
WINNERS = ROOT / "data/02_analysis/scratch_winners.parquet"
RUNS = ROOT / "data/02_analysis/ft_runs.parquet"
RUNGS = ["1k", "2k", "5k", "10k"]
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
ARCH_LABEL = {"d128_L4": "d128 (1.2M)", "d256_L8": "d256 (8.0M)", "d512_L8": "d512 (32M)", "d768_L8": "d768 (72M)"}
NAME = r"^lr([0-9.]+em\d+)_wd([0-9.]+)_bs(\d+)$"  # the recipe name is the recipe's definition (smrt_foundation/config.py, recipe_of)
MARKS = ["winner", "from scratch (stable recipe)", "frozen SSL", "SSL fine-tuned"]
ARMS = {("cpg_finetune", "random"): MARKS[1], ("cpg_frozen", "ssl"): MARKS[2], ("cpg_finetune", "ssl"): MARKS[3]}  # (experiment, init) -> mark
AXES = {"rate": "learning rate", "weight_decay": "weight decay", "batch": "batch"}

df_recipes = (  # one row per (width, rung, recipe): its mean over the three search partitions, and its gain over the median recipe of the cell
    pl.scan_parquet(WINNERS).select("arch", "rung", "recipe", pl.col("mean").alias("sel_auroc"), "winner")
    .join(pl.scan_parquet(RUNS).filter(pl.col("experiment") == "cpg_scratch_search")
          .group_by("arch", "rung", "recipe")
          .agg(pl.col("rung_labels").first(), pl.col("head_lr").first().alias("rate"), pl.col("weight_decay").first(),
               (pl.col("selected_step") / pl.col("total_steps")).median().alias("selected_share"),
               (pl.col("sel_auroc_last") - pl.col("sel_auroc_selected")).mean().alias("last_minus_selected"), pl.len().alias("partitions")),
          on=["arch", "rung", "recipe"])
    .with_columns(pl.col("recipe").str.extract(NAME, 3).cast(pl.Int64).alias("batch"),  # the nominal batch; a run caps it at its training half
                  (pl.col("sel_auroc") - pl.col("sel_auroc").median().over("arch", "rung")).alias("gain"))
    .sort("arch", "rung_labels", "recipe")
    .collect()
)
assert df_recipes.height == 4 * 4 * 40 and (df_recipes["partitions"] == 3).all() and df_recipes["winner"].sum() == 16
assert df_recipes["sel_auroc"].is_finite().all(), "a recipe diverged on a partition: its mean is not a number"

df_marks = (  # the four reference marks per cell drawn over the boxes: the winner, and the arms' means over their own 25 partitions
    pl.concat([
        df_recipes.filter(pl.col("winner")).select("arch", "rung", "rung_labels", "sel_auroc", pl.lit(MARKS[0]).alias("mark")),
        pl.scan_parquet(RUNS).filter(pl.col("rung").is_in(RUNGS))
        .join(pl.LazyFrame([{"experiment": e, "init": i, "mark": m} for (e, i), m in ARMS.items()]), on=["experiment", "init"])
        .group_by("arch", "rung", "rung_labels", "mark").agg(pl.col("sel_auroc_selected").mean().alias("sel_auroc"))
        .select("arch", "rung", "rung_labels", "sel_auroc", "mark").collect(),
    ])
    .sort("mark", "arch", "rung_labels")
)
assert df_marks.height == 4 * 16

df_axis = (  # the marginal of each axis per width: mean gain, min to max over the other two axes and the rungs
    pl.concat([df_recipes.group_by("arch", pl.col(axis).cast(pl.Utf8).alias("value"))
               .agg(pl.col("gain").mean().alias("mean"), pl.col("gain").min().alias("min"), pl.col("gain").max().alias("max"), pl.len().alias("recipes"))
               .with_columns(pl.lit(label).alias("axis")) for axis, label in AXES.items()])
    .select("axis", "value", "arch", "mean", "min", "max", "recipes")
    .sort("axis", "value", "arch")
)

df_pairs = (  # batch 64 against batch 512, the other two axes and the cell held fixed
    df_recipes.pivot(on="batch", index=["arch", "rung", "rate", "weight_decay"], values="gain")
    .rename({"64": "gain_bs64", "512": "gain_bs512"})
    .sort("arch", "rung", "rate", "weight_decay")
)
assert df_pairs.height == 320 and df_pairs["gain_bs64"].null_count() == 0

df_winners = (  # the winner per cell against the cloud it came from and against the arms
    df_recipes.filter(pl.col("winner")).select("arch", "rung", "rung_labels", "recipe", pl.col("sel_auroc").alias("winner"), "selected_share")
    .join(df_recipes.group_by("arch", "rung").agg(pl.col("sel_auroc").std().alias("cloud_sd"), pl.col("sel_auroc").min().alias("worst"),
                                                  pl.col("sel_auroc").median().alias("median"),
                                                  pl.col("sel_auroc").sort(descending=True).slice(1, 1).first().alias("runner_up")), on=["arch", "rung"])
    .join(df_marks.pivot(on="mark", index=["arch", "rung"], values="sel_auroc").drop(MARKS[0]), on=["arch", "rung"])
    .with_columns((pl.col("winner") - pl.col("runner_up")).alias("margin"), (pl.col("winner") - pl.col(MARKS[1])).alias("winner_minus_stable"),
                  (pl.col("winner") - pl.col(MARKS[2])).alias("winner_minus_frozen"), (pl.col("winner") - pl.col(MARKS[3])).alias("winner_minus_finetuned"))
    .sort("arch", "rung_labels")
)
assert df_winners.height == 16

pl.Config.set_tbl_rows(80)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(260)
print(df_winners)
print(df_axis.pivot(on="arch", index=["axis", "value"], values="mean"))
print(df_recipes.group_by("rate").agg(pl.col("selected_share").median().alias("selected_share_median"), pl.col("gain").mean().alias("gain_mean"),
                                      pl.col("gain").max().alias("gain_max"), pl.col("last_minus_selected").mean()).sort("rate"))
print(pl.DataFrame({"bs64_minus_bs512_mean": [(df_pairs["gain_bs64"] - df_pairs["gain_bs512"]).mean()],
                    "bs64_minus_bs512_sd": [(df_pairs["gain_bs64"] - df_pairs["gain_bs512"]).std()],
                    "corr": [df_pairs.select(pl.corr("gain_bs64", "gain_bs512")).item()]}))

# ---- styling, cosmetic only
COLORS = {"frozen SSL": "#eb6834", "SSL fine-tuned": "#2a78d6", "from scratch": "#4a3aa7"}
WIDTH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
MARK_COLOR = {MARKS[0]: "#000000", MARKS[1]: COLORS["from scratch"], MARKS[2]: COLORS["frozen SSL"], MARKS[3]: COLORS["SSL fine-tuned"]}
MARK_SHAPE = {MARKS[0]: "circle", MARKS[1]: "diamond"}  # the two from-scratch marks are points, the two pretrained arms are ticks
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
TITLE = dict(fontSize=12, fontWeight="normal", anchor="middle")

width_scale = alt.Scale(domain=ARCHS, range=[WIDTH_COLOR[a] for a in ARCHS])
mark_color = alt.Color("mark:N").title(None).sort(MARKS).scale(domain=MARKS, range=[MARK_COLOR[m] for m in MARKS])

# (a) per width: the 40 recipes of a rung as a box, the winner and the three arms over it
row_a = []
for arch, label in ARCH_LABEL.items():
    box = alt.Chart(df_recipes.filter(pl.col("arch") == arch)).mark_boxplot(**BOX).encode(
        alt.X("rung:O").sort(RUNGS).title("labels").axis(labelAngle=0, **LABEL),
        alt.Y("sel_auroc").title("selection-half AUROC").axis(**LABEL).scale(zero=False),
    )
    points = alt.Chart(df_marks.filter((pl.col("arch") == arch) & pl.col("mark").is_in(list(MARK_SHAPE)))).mark_point(**REFERENCE).encode(
        alt.X("rung:O").sort(RUNGS), alt.Y("sel_auroc"), mark_color,
        alt.Shape("mark:N").title(None).sort(MARKS).scale(domain=list(MARK_SHAPE), range=list(MARK_SHAPE.values())).legend(None),
    )
    ticks = alt.Chart(df_marks.filter((pl.col("arch") == arch) & ~pl.col("mark").is_in(list(MARK_SHAPE)))).mark_tick(**TICK).encode(
        alt.X("rung:O").sort(RUNGS), alt.Y("sel_auroc"), mark_color,
    )
    row_a.append((box + points + ticks).properties(width=PANEL_W, height=PANEL_H, title=alt.Title(label, **TITLE)))

# (b) the marginal of each axis of the grid, per width
row_b = []
for axis in AXES.values():
    frame = df_axis.filter(pl.col("axis") == axis)
    order = sorted(frame["value"].unique().to_list(), key=float)
    base = alt.Chart(frame).encode(
        alt.X("value:N").sort(order).title(axis).axis(labelAngle=0, **LABEL),
        alt.XOffset("arch:N").sort(ARCHS),
        alt.Color("arch:N").title("width").scale(width_scale),
    )
    ranges = base.mark_rule(**RANGE).encode(alt.Y("min").title("gain over the median recipe").axis(**LABEL), alt.Y2("max"))
    means = base.mark_point(**MEAN).encode(alt.Y("mean"))
    zero = alt.Chart(pl.DataFrame({"gain": [0.0]})).mark_rule(**ZERO).encode(alt.Y("gain"))
    row_b.append((ranges + means + zero).properties(width=WIDE_W, height=PANEL_H))

# (c) the gain against where the selected step lies, and batch 64 against batch 512 with the rest of the recipe fixed
rate_scale = alt.Scale(domain=sorted(df_recipes["rate"].unique().to_list()), range=RATE_COLOR)
scatter_step = alt.Chart(df_recipes).mark_point(**SCATTER).encode(
    alt.X("selected_share").title("selected step / budget (10,000 steps)").scale(type="log").axis(format=".3~f", **LABEL),
    alt.Y("gain").title("gain over the median recipe").axis(**LABEL),
    alt.Color("rate:O").title("learning rate").scale(rate_scale),
    alt.Shape("batch:O").title("batch").scale(domain=[64, 512], range=["diamond", "circle"]),
).properties(width=WIDE_W, height=PANEL_H)
scatter_step = scatter_step + alt.Chart(pl.DataFrame({"gain": [0.0]})).mark_rule(**ZERO).encode(alt.Y("gain"))

lim = [df_pairs.select(pl.min_horizontal(pl.col("gain_bs64").min(), pl.col("gain_bs512").min())).item(),
       df_pairs.select(pl.max_horizontal(pl.col("gain_bs64").max(), pl.col("gain_bs512").max())).item()]
scatter_batch = alt.Chart(df_pairs).mark_point(**SCATTER).encode(
    alt.X("gain_bs512").title("gain at batch 512").axis(**LABEL),
    alt.Y("gain_bs64").title("gain at batch 64").axis(**LABEL),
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
