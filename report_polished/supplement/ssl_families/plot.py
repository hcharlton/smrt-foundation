"""Supplement Fig S12: the pretext objective against the transfer probe, invariant to the training budget. Reads probe.parquet
(every in-training probe evaluation of the five SSL objective families, written by collect.py in this folder) and draws, per
width, the best probe top-1 reached within a step budget (one step line per run, the prefix every run completed shaded, the
untrained encoder dashed), the same against input positions processed, and the Spearman r of the probe with the step per run."""

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / "report/supplement/ssl_families/probe.parquet"
KEPT = "autoencoder"
FAMILY_LABEL = {  # legend label, in legend order, the kept family first
    "autoencoder": "masked autoencoder, in-place masking (ssl_58, kept)",
    "mae": "masked autoencoder, sparse encoder (ssl_59)",
    "inputmask": "contrastive masked prediction (ssl_57)",
    "simclr_augment": "SimCLR, augmentation invariance (ssl_54, ssl_55)",
    "simclr_neighbour": "SimCLR, neighbour invariance (ssl_56)",
}
FAMILY_SHORT = {  # the x axis of panel c
    "autoencoder": "in-place AE (kept)",
    "mae": "sparse-encoder MAE",
    "inputmask": "contrastive masked pred.",
    "simclr_augment": "SimCLR, augmentation",
    "simclr_neighbour": "SimCLR, neighbour",
}
ARCHS = ["d128_L4", "d256_L8", "d512_L8", "d768_L8"]
CADENCE = 10_000  # probe evaluations every 10,000 steps

df_evals = (  # every probe evaluation after step 0, with the running maximum: the checkpoint the selection rule picks with that budget
    pl.scan_parquet(PROBE)
    .filter(pl.col("step") > 0)
    .sort("family", "run", "step")
    .with_columns((pl.col("step") * pl.col("positions_per_step")).alias("positions"),
                  pl.col("family").replace_strict(FAMILY_LABEL).alias("objective"))
    .with_columns(pl.col("probe_top1").cum_max().over("run").alias("best_top1"))
    .collect()
)
assert set(df_evals["family"].unique()) <= set(FAMILY_LABEL) and set(df_evals["arch"].unique()) <= set(ARCHS), "unknown family or width"
assert (df_evals["step"] % CADENCE == 0).all(), "a probe step off the cadence"
df_untrained = pl.scan_parquet(PROBE).filter(pl.col("step") == 0).select("family", "arch", "run", "probe_top1", "probe_auroc").sort("arch", "run").collect()  # logged by ssl_58 and ssl_59 only
df_runs = (  # one row per run: first, best and last probe, and the Spearman r of the probe with the step (panel c)
    df_evals.group_by("family", "arch", "run", "objective", maintain_order=True)
    .agg(
        pl.len().alias("n"),
        pl.col("step").first().alias("first_step"),
        pl.col("step").last().alias("last_step"),
        pl.col("probe_top1").first().alias("first_top1"),
        pl.col("probe_top1").max().alias("best_top1"),
        pl.col("step").filter(pl.col("probe_top1") == pl.col("probe_top1").max()).first().alias("best_step"),  # first argmax, the selection rule
        pl.col("probe_top1").last().alias("last_top1"),
        pl.corr(pl.col("step").rank("average"), pl.col("probe_top1").rank("average")).alias("rho"),  # positive when training on the objective improved the probe
        pl.col("positions_per_step").first(),
    )
    .with_columns(pl.col("family").replace_strict(FAMILY_SHORT).alias("short"))
    .sort("family", "arch", "run")
)
df_prefix = (  # per width: the budget every run of the panel completed, in steps and in positions, and the untrained kept encoder's probe
    df_runs.group_by("arch", maintain_order=True)
    .agg(pl.len().alias("n_runs"), pl.col("first_step").max().alias("step_lo"), pl.col("last_step").min().alias("step_hi"))
    .join(df_evals.group_by("arch", "run").agg(pl.col("positions").min().alias("lo"), pl.col("positions").max().alias("hi"))
          .group_by("arch").agg(pl.col("lo").max().cast(pl.Float64).alias("pos_lo"), pl.col("hi").min().cast(pl.Float64).alias("pos_hi")), on="arch")
    .join(df_untrained.filter(pl.col("family") == KEPT).group_by("arch")
          .agg(pl.col("probe_top1").mean().alias("random_init"), pl.len().alias("random_init_runs")), on="arch")
    .sort("arch")
)
df_ladder = (  # at every grid step of a width's shared prefix: the lowest kept ladder and the highest ladder of each other family
    df_prefix.select("arch", pl.int_ranges("step_lo", pl.col("step_hi") + 1, CADENCE).alias("step")).explode("step")
    .join(df_runs.select("arch", "run", "family"), on="arch")
    .sort("step")
    .join_asof(df_evals.select("run", "step", "best_top1").sort("step"), on="step", by="run", strategy="backward")  # the running maximum does not move between evaluations
    .with_columns(pl.col("best_top1").filter(pl.col("family") == KEPT).min().over("arch", "step").alias("kept_min"))
    .filter(pl.col("family") != KEPT)
    .group_by("arch", "family", "step")
    .agg(pl.col("kept_min").first(), pl.col("best_top1").max().alias("other_max"), pl.col("run").n_unique().alias("n_other"))
    .sort("arch", "family", "step")
)
assert df_ladder.null_count().sum_horizontal().item() == 0, "a grid step before a run's first evaluation"
ahead = pl.col("kept_min") >= pl.col("other_max")
verdict = [  # from which grid step the lowest kept ladder stays above the highest other ladder (null: not ahead at the end of the prefix)
    pl.col("n_other").first(),
    pl.when(ahead.all()).then(pl.col("step").first()).when(ahead.last()).then(pl.col("step").filter(~ahead).last() + CADENCE).otherwise(None).alias("ahead_from"),
    (pl.col("kept_min") - pl.col("other_max")).first().alias("gap_start"),
    (pl.col("kept_min") - pl.col("other_max")).last().alias("gap_end"),
]
df_verdicts = pl.concat([
    df_ladder.group_by("arch", "family", maintain_order=True).agg(*verdict),
    df_ladder.group_by("arch", "step").agg(pl.col("kept_min").first(), pl.col("other_max").max(), pl.col("n_other").sum())  # every other run together
    .sort("arch", "step").group_by("arch", maintain_order=True).agg(*verdict)
    .select("arch", pl.lit("all").alias("family"), "n_other", "ahead_from", "gap_start", "gap_end"),
]).sort("arch", "family")
df_families = df_runs.group_by("family", maintain_order=True).agg(
    pl.len().alias("runs"),
    (pl.col("rho") > 0).sum().alias("rho_positive"),
    (pl.col("rho") < 0).sum().alias("rho_negative"),
    (pl.col("best_step") == pl.col("first_step")).sum().alias("best_was_first"),
    pl.col("best_top1").mean().alias("mean_best_top1"))
y_dom = [float(min(df_evals["best_top1"].min(), df_untrained["probe_top1"].min())) - 0.01, float(df_evals["best_top1"].max()) + 0.01]

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(300)
pl.Config.set_fmt_str_lengths(60)
print(df_prefix)
print(df_ladder.pivot(on="family", index=["arch", "step", "kept_min"], values="other_max"))
print(df_verdicts)
print(df_runs)
print(df_families)
print(df_untrained)

# ---- styling, cosmetic only
FAMILY_COLOR = {"autoencoder": "#104281", "mae": "#8c6bb1", "inputmask": "#e08214", "simclr_augment": "#c0392b", "simclr_neighbour": "#7f8c1e"}
ARCH_COLOR = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}
GREY, INK = "#9c9c9c", "#33302e"
W, H = 190, 160
LETTER_SUB = dict(anchor="start", fontWeight="bold", fontSize=13, subtitleFontSize=10, subtitleColor=INK)
PANEL_SUB = dict(fontWeight="normal", fontSize=11, subtitleFontSize=10, subtitleColor="#52514e")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelLimit=420, labelFontSize=10, titleFontSize=10)
family_scale = alt.Scale(domain=list(FAMILY_LABEL.values()), range=list(FAMILY_COLOR.values()))

# (a) best probe within a step budget, one line per run, one panel per width; (b) the same against input positions processed
color = alt.Color("objective:N").scale(family_scale).title(None).legend(orient="bottom", columns=3)
panels_a, panels_b = [], []
for i, p in enumerate(df_prefix.iter_rows(named=True)):
    lines = alt.Chart(df_evals.filter(pl.col("arch") == p["arch"])).mark_line(strokeWidth=1.3, opacity=0.85, interpolate="step-after")
    untrained = alt.Chart(pl.DataFrame({"y": [p["random_init"]]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(alt.Y("y:Q").scale(domain=y_dom))
    prefix_steps = f"{p['step_hi'] / 1e6:.2f}M" if p["step_hi"] >= 1e6 else f"{p['step_hi'] / 1e3:.0f}k"
    sub = f"{p['n_runs']} runs; shared prefix to {prefix_steps} steps"
    y = alt.Y("best_top1:Q").scale(domain=y_dom).title("best probe top-1 within the budget" if i == 0 else None)
    panels_a.append(alt.layer(
        alt.Chart(pl.DataFrame({"lo": [p["step_lo"]], "hi": [p["step_hi"]]})).mark_rect(opacity=0.09, color=INK).encode(alt.X("lo:Q"), alt.X2("hi:Q")),
        untrained,
        lines.encode(alt.X("step:Q").scale(type="log").title("step budget"), y, color, alt.Detail("run:N")),
    ).properties(width=W, height=H, title=alt.TitleParams(p["arch"], subtitle=sub, **PANEL_SUB)))
    panels_b.append(alt.layer(
        alt.Chart(pl.DataFrame({"lo": [p["pos_lo"]], "hi": [p["pos_hi"]]})).mark_rect(opacity=0.09, color=INK).encode(alt.X("lo:Q"), alt.X2("hi:Q")),
        untrained,
        lines.encode(alt.X("positions:Q").scale(type="log").title("input positions processed").axis(format="~s"), y, color.legend(None), alt.Detail("run:N")),
    ).properties(width=W, height=H, title=alt.TitleParams(p["arch"], subtitle=sub, **PANEL_SUB)))

# (c) Spearman r of the probe with the step, one point per run
panel_c = alt.layer(
    alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color=GREY).encode(alt.Y("y:Q").scale(domain=[-1, 1])),
    alt.Chart(df_runs).mark_point(filled=True, size=80, opacity=0.9, stroke=INK, strokeWidth=0.4).encode(
        alt.X("short:N").sort(list(FAMILY_SHORT.values())).title(None).axis(labelAngle=0),
        alt.Y("rho:Q").scale(domain=[-1, 1]).title("Spearman r, probe top-1 against step"),
        alt.Color("arch:N").scale(domain=ARCHS, range=list(ARCH_COLOR.values())).title("width").legend(orient="right"),
        alt.XOffset("arch:N").sort(ARCHS)),
).properties(width=4 * W + 3 * 18, height=H)  # the width of a four-panel row

chart = (
    alt.vconcat(
        alt.hconcat(*panels_a, spacing=18).resolve_scale(color="shared").properties(title=alt.TitleParams(
            "a", subtitle="best probe within a step budget, one line per run; band = the prefix every run of the panel completed; dashed = untrained encoder", **LETTER_SUB)),
        alt.hconcat(*panels_b, spacing=18).resolve_scale(color="shared").properties(title=alt.TitleParams(
            "b", subtitle="the same against input positions processed (steps x batch x ranks x crop x views); band = the range every run covers", **LETTER_SUB)),
        panel_c.properties(title=alt.TitleParams(
            "c", subtitle="Spearman correlation of the probe with the step, one point per run: does training on the objective help the transfer probe?", **LETTER_SUB)),
        spacing=26)
    .resolve_scale(color="independent")  # a vconcat shares colour scales by default, which would merge the family and width palettes and drop the legends
    .configure_axis(**AXIS)
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s12_ssl_families.svg")))
chart.save(str(Path(__file__).with_name("s12_ssl_families.png")), ppi=300)
