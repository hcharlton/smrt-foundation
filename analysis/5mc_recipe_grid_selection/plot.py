"""Recipe-grid selection: is there an end-to-end recipe at n = 5k that is as
stable as the frozen readout and beats it on val2?

Pre-registered rule (methodology 2026-09-04): select on val2 only. A recipe
passes the stability gate when its SSL-init run's flip fraction and worst
single-interval drop are at or below the frozen-full 5k cells of the same
architecture; among recipes passing in all four architectures, rank by the
mean paired val2 lift (SSL minus random, same chunk and seed). val3 is never
read here.

Two things the rule did not anticipate, reported alongside it: (1) a curve
that has converged flips sign about half the time by construction, so the
flip gate penalises plateaus; amplitude (mean |dAUROC| per eval interval)
and the worst drop are the informative stability measures and are reported
for every recipe. (2) the grid ran 600 steps with a 200k-row val2, the
frozen arm 200 steps with 1M rows, so grid amplitudes carry more eval noise
(about 0.002 vs 0.001 AUROC); the gate is therefore conservative.

Inputs (fixed paths): data/02_analysis/finetune_recipe_grid_runs.parquet
(1600 runs), data/02_analysis/finetune_frozen_full_runs.parquet (the frozen
reference, collected with the same scripts/grid_collect.py). Outputs beside
this script: selection.csv (every recipe x arch), ranking.md, stats.json,
recipe_grid_5k.{png,svg}.

  python analysis/5mc_recipe_grid_selection/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GRID = ROOT / "data/02_analysis/finetune_recipe_grid_runs.parquet"
FROZEN = ROOT / "data/02_analysis/finetune_frozen_full_runs.parquet"
LANDED = "h3em3_e3em4_w0.1_topall"  # the ladder's end-to-end recipe, run inside the grid
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
TOP_N = 12

# ---------------------------------------------------------------- frozen reference at 5k (mean over the 5 reps)
ref = (
    pl.read_parquet(FROZEN).filter(pl.col("size") == 5000)
    .group_by("init_name", "arch")
    .agg(pl.col("amp").mean(), pl.col("flips").mean(), pl.col("max_drop").mean(),
         pl.col("val_auroc_at_sel").mean().alias("level"), pl.col("best_val_auroc").mean().alias("best"))
)
ref_ssl = ref.filter(pl.col("init_name") == "ssl_58_best").drop("init_name").rename(
    {"amp": "ref_amp", "flips": "ref_flips", "max_drop": "ref_max_drop", "level": "ref_level", "best": "ref_best"})

# ---------------------------------------------------------------- pair the two inits per recipe x arch
runs = pl.read_parquet(GRID).with_columns(pl.col("train_top_blocks").fill_null(99).alias("top_blocks"))  # 99 = all
keep = ["recipe", "arch", "head_lr", "encoder_lr", "pct_start", "top_blocks"]
ssl = runs.filter(pl.col("init_name") == "ssl_58_best").select(
    keep + ["amp", "flips", "max_drop", "drawdown", "val_auroc_at_sel", "best_val_auroc", "still_rising", "vloss_final_over_min"])
rnd = runs.filter(pl.col("init_name") == "random").select(
    ["recipe", "arch", pl.col("amp").alias("rnd_amp"), pl.col("max_drop").alias("rnd_max_drop"),
     pl.col("val_auroc_at_sel").alias("rnd_level"), pl.col("best_val_auroc").alias("rnd_best")])
cells = (
    ssl.join(rnd, on=["recipe", "arch"]).join(ref_ssl, on="arch")
    .with_columns(
        (pl.col("val_auroc_at_sel") - pl.col("rnd_level")).alias("lift_sel"),
        (pl.col("best_val_auroc") - pl.col("rnd_best")).alias("lift_best"),
        (pl.col("val_auroc_at_sel") - pl.col("ref_level")).alias("vs_frozen"),
        ((pl.col("flips") <= pl.col("ref_flips")) & (pl.col("max_drop") <= pl.col("ref_max_drop"))).alias("gate_preregistered"),
        ((pl.col("amp") <= pl.col("ref_amp")) & (pl.col("max_drop") <= pl.col("ref_max_drop"))).alias("gate_amplitude"),
    )
)
cells.sort("recipe", "arch").write_csv(OUT / "selection.csv")

# ---------------------------------------------------------------- per-recipe summary over the four archs
per_recipe = (
    cells.group_by("recipe", "head_lr", "encoder_lr", "pct_start", "top_blocks")
    .agg(pl.col("gate_preregistered").sum().alias("archs_pass_prereg"),
         pl.col("gate_amplitude").sum().alias("archs_pass_amp"),
         pl.col("lift_sel").mean().alias("mean_lift_sel"), pl.col("lift_best").mean().alias("mean_lift_best"),
         pl.col("vs_frozen").mean().alias("mean_vs_frozen"), (pl.col("vs_frozen") > 0).sum().alias("archs_above_frozen"),
         pl.col("val_auroc_at_sel").mean().alias("mean_level"), pl.col("amp").mean().alias("mean_amp"),
         pl.col("max_drop").max().alias("worst_drop"), pl.col("flips").mean().alias("mean_flips"),
         pl.col("rnd_level").mean().alias("mean_rnd_level"))
    .sort("mean_lift_sel", descending=True)
)
prereg = per_recipe.filter(pl.col("archs_pass_prereg") == 4)
amp_pass = per_recipe.filter(pl.col("archs_pass_amp") == 4)
competitive = per_recipe.filter((pl.col("archs_pass_amp") == 4) & (pl.col("archs_above_frozen") == 4))
by_level = per_recipe.sort("mean_level", descending=True)
landed = per_recipe.filter(pl.col("recipe") == LANDED)

# marginal effect of each axis on the SSL-init runs (means over everything else)
marginals = {}
for axis in ["head_lr", "encoder_lr", "pct_start", "top_blocks"]:
    marginals[axis] = (cells.group_by(axis).agg(pl.col("val_auroc_at_sel").mean().round(4).alias("level"),
                                                pl.col("lift_sel").mean().round(4).alias("lift"),
                                                pl.col("amp").mean().round(4), pl.col("max_drop").mean().round(4),
                                                pl.col("gate_amplitude").mean().round(2).alias("pass_amp_frac"))
                       .sort(axis).to_dicts())

# ---------------------------------------------------------------- report
def fmt(df, n=TOP_N):
    cols = ["recipe", "archs_pass_prereg", "archs_pass_amp", "archs_above_frozen", "mean_level", "mean_rnd_level",
            "mean_lift_sel", "mean_vs_frozen", "mean_amp", "worst_drop", "mean_flips"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.head(n).iter_rows(named=True):
        lines.append("| " + " | ".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)

ref_lines = ["| arch | frozen SSL level (val2, acc-selected) | amp | flips | max_drop |", "|---|---|---|---|---|"] + [
    f"| {r['arch']} | {r['ref_level']:.4f} | {r['ref_amp']:.4f} | {r['ref_flips']:.3f} | {r['ref_max_drop']:.4f} |"
    for r in ref_ssl.sort("arch").iter_rows(named=True)]
md = [
    "# Recipe grid at n = 5k: selection on val2",
    "", f"{per_recipe.height} recipes x 4 archs, SSL and random init each (rep 0 chunk, seed 42, 600 steps, val2 200k rows).",
    "", "## Frozen-full 5k reference (mean over 5 reps, SSL init, 200 steps, val2 1M rows)", "", *ref_lines,
    "", f"## Pre-registered gate (flips and max_drop <= frozen, all 4 archs): {prereg.height} recipes pass; ranked by mean paired val2 lift",
    "", fmt(prereg) if prereg.height else "(none)",
    "", f"## Amplitude gate (amp and max_drop <= frozen, all 4 archs): {amp_pass.height} recipes pass; ranked by mean paired val2 lift",
    "", fmt(amp_pass) if amp_pass.height else "(none)",
    "", f"## Stable AND above the frozen SSL level in all 4 archs: {competitive.height} recipes", "", fmt(competitive) if competitive.height else "(none)",
    "", "## Highest SSL-init level regardless of stability", "", fmt(by_level),
    "", "## The early-stopped ladder recipe inside the grid", "", fmt(landed, 1),
    "", "## Axis marginals (SSL-init runs, means over the other axes; top_blocks 99 = all)", "",
]
for axis, rows in marginals.items():
    md += [f"### {axis}", "", "| value | level | lift | amp | max_drop | pass_amp_frac |", "|---|---|---|---|---|---|"]
    md += [f"| {r[axis]} | {r['level']} | {r['lift']} | {r['amp']} | {r['max_drop']} | {r['pass_amp_frac']} |" for r in rows]
    md.append("")
(OUT / "ranking.md").write_text("\n".join(md))
(OUT / "stats.json").write_text(json.dumps({
    "sources": {"grid": str(GRID.relative_to(ROOT)), "frozen_reference": str(FROZEN.relative_to(ROOT))},
    "reference": ref_ssl.sort("arch").to_dicts(), "early_stopped_recipe": landed.to_dicts(),
    "n_pass_preregistered": prereg.height, "n_pass_amplitude": amp_pass.height, "n_competitive": competitive.height,
    "top_preregistered": prereg.head(TOP_N).to_dicts(), "top_amplitude": amp_pass.head(TOP_N).to_dicts(),
    "competitive": competitive.to_dicts(), "top_by_level": by_level.head(TOP_N).to_dicts(), "marginals": marginals}, indent=2))

# ---------------------------------------------------------------- figure: stability vs level, per arch
plot = cells.with_columns(pl.col("top_blocks").cast(pl.Utf8).str.replace("99", "all").alias("top"),
                          (pl.col("recipe") == LANDED).alias("landed"))
top_color = alt.Color("top:N").scale(domain=["1", "2", "3", "all"], range=["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]).title("blocks trained")


def panel(arch, first):
    d = plot.filter(pl.col("arch") == arch)
    r = ref_ssl.filter(pl.col("arch") == arch)
    x = alt.X("amp:Q").scale(type="log").title("mean |dAUROC| per eval interval (SSL init)")
    y = alt.Y("val_auroc_at_sel:Q").scale(zero=False).title("val2 AUROC at the selected checkpoint" if first else None)
    pts = alt.Chart(d).mark_point(filled=True, size=26, opacity=0.75).encode(x, y, top_color)
    landed_pt = alt.Chart(d.filter(pl.col("landed"))).mark_point(shape="diamond", size=140, filled=True, color="#eb6834").encode(x, y)
    ref_y = alt.Chart(r).mark_rule(strokeDash=[4, 4], color="#eb6834").encode(alt.Y("ref_level:Q"))
    ref_x = alt.Chart(r).mark_rule(strokeDash=[4, 4], color="#8a8984").encode(alt.X("ref_amp:Q"))
    return alt.layer(ref_y, ref_x, pts, landed_pt).properties(width=220, height=200, title=alt.TitleParams(arch, fontWeight="normal"))


chart = (alt.hconcat(*[panel(a, i == 0) for i, a in enumerate(ARCHS)], spacing=8)
         .properties(title=alt.TitleParams("End-to-end recipes at n = 5k: stability vs level. Dashed orange = frozen SSL level, "
                                           "dashed grey = frozen SSL amplitude, diamond = the early-stopped ladder recipe", fontSize=11, fontWeight="normal"))
         .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec").configure_view(strokeWidth=0))
chart.save(str(OUT / "recipe_grid_5k.svg")); chart.save(str(OUT / "recipe_grid_5k.png"), ppi=200)
print("\n".join(md[:40]))
