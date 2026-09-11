"""Supplement Fig S4: the pretrained representation vs pretraining step and vs width.

(a) val1 AUROC of a linear probe (Linear(d, 1) on the centre latent, trained on
    500k balanced CpG training windows for 3 epochs) at every pretraining
    milestone, one line per encoder; the diamond marks the checkpoint every
    downstream run uses (argmax of probe top-1 over the trajectory, the
    auto_best rule).
(b) The same probe at the selected checkpoint vs width, against the same probe
    on the randomly initialised encoder (step 0 of the same run). The random
    encoder is a random-features map under a label-rich linear readout, not
    a no-model baseline; the IPD floor is drawn for scale.

The four encoders are the fine-tuned models of Figs 2-4. A d1024_L8 run was
pretrained but is not an analysis point: a 1M-step cosine base run plus a
min-LR continuation whose first two attempts ran the scheduler-reset bug
(negative_results 2026-05-11), so its schedule is not comparable to the
single-cosine runs of the other sizes (methodology 2026-09-11); no claim
about a capacity plateau is made. The probe fit is unseeded (about 0.01 AUROC
run to run) and the probe histories predate the partition rebuild (one
milestone rechecked afterwards matched).

Sources: data/02_analysis/ssl_runs.parquet (selected checkpoint per arch),
ssl_probe_curves.parquet (every milestone), both from scripts/ssl_collect.py;
analysis/5mc_ipd_floor/stats.json. Outputs land beside this script.

  python report/supplement/pretraining_probe/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SSL_RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
SSL_CURVES = ROOT / "data/02_analysis/ssl_probe_curves.parquet"
FLOOR = json.loads((ROOT / "analysis/5mc_ipd_floor/stats.json").read_text())["floor"]["auroc"]
ARCHS = {"d128_L4": "#b7d3f6", "d256_L8": "#6da7ec", "d512_L8": "#2a78d6", "d768_L8": "#104281"}  # d1024 excluded
PROBE_COLORS = {"pretrained": "#eb6834", "random init": "#8a8984"}

# ---------------------------------------------------------------- data
ssl_runs = pl.read_parquet(SSL_RUNS).filter(pl.col("arch").is_in(list(ARCHS)))
curves = (pl.read_parquet(SSL_CURVES).filter(pl.col("arch").is_in(list(ARCHS)))
          .select("arch", "step", "probe_top1", "probe_auroc").sort("arch", "step"))
rows = []
for arch in ARCHS:
    sel = ssl_runs.filter((pl.col("arch") == arch) & pl.col("selected")).row(0, named=True)
    hist = curves.filter(pl.col("arch") == arch)
    step0 = hist.filter(pl.col("step") == 0).row(0, named=True)
    d_model = int(arch[1:].split("_")[0])
    rows += [{"arch": arch, "d_model": d_model, "series": "pretrained", "step": sel["auto_best_step"],
              "top1": sel["auto_best_top1"], "auroc": sel["auto_best_auroc"],
              "max_step": int(hist["step"].max()), "best_auroc_any_step": float(hist["probe_auroc"].max())},
             {"arch": arch, "d_model": d_model, "series": "random init", "step": 0,
              "top1": step0["probe_top1"], "auroc": step0["probe_auroc"], "max_step": int(hist["step"].max()),
              "best_auroc_any_step": None}]
probe = pl.DataFrame(rows).sort("series", "d_model")
print(probe.select("arch", "series", "step", pl.col("top1").round(4), pl.col("auroc").round(4)))

# ---------------------------------------------------------------- panels
arch_color = alt.Color("arch:N").scale(domain=list(ARCHS), range=list(ARCHS.values())).title("encoder")
traj = alt.Chart(curves).mark_line(strokeWidth=1.4).encode(
    alt.X("step:Q").axis(format="~s").title("pretraining step"),
    alt.Y("probe_auroc:Q").scale(zero=False).title("val1 linear-probe AUROC"), arch_color)
marks = alt.Chart(probe.filter(pl.col("series") == "pretrained")).mark_point(shape="diamond", size=110, filled=True).encode(
    alt.X("step:Q"), alt.Y("auroc:Q"), arch_color)
panel_a = alt.layer(traj, marks).properties(width=420, height=230, title=alt.TitleParams("probe along pretraining; diamond = selected checkpoint", fontWeight="normal"))

x_width = alt.X("d_model:Q").scale(type="log").axis(values=sorted(ARCHS_D := [int(a[1:].split("_")[0]) for a in ARCHS]), format="d", labelAngle=0, labelOverlap=False).title("model width (d_model)")
y_dom = [round(FLOOR - 0.02, 2), 0.82]
floor = alt.Chart(pl.DataFrame({"y": [FLOOR]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(alt.Y("y:Q").scale(domain=y_dom))
lines = alt.Chart(probe).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=32)).encode(
    x_width, alt.Y("auroc:Q").scale(domain=y_dom).title("val1 linear-probe AUROC"),
    alt.Color("series:N").scale(domain=list(PROBE_COLORS), range=list(PROBE_COLORS.values())).title(None))
panel_b = alt.layer(floor, lines).properties(width=230, height=230, title=alt.TitleParams("selected checkpoint vs random init", fontWeight="normal"))

letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)
chart = (
    alt.hconcat(panel_a.properties(title=letter("a")), panel_b.properties(title=letter("b")), spacing=40)
    .resolve_scale(color="independent")
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_legend(labelFontSize=10, titleFontSize=11)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s4_pretraining_probe.svg"))
chart.save(str(OUT / "s4_pretraining_probe.png"), ppi=300)

stats = {
    "metric": "val1 linear-probe AUROC / top-1 (500k training windows, 3 epochs, unseeded fit) per milestone and at the auto_best checkpoint",
    "sources": {"runs": str(SSL_RUNS.relative_to(ROOT)), "curves": str(SSL_CURVES.relative_to(ROOT))},
    "ipd_floor_auroc": FLOOR,
    "excluded": {"d1024_L8": "base run + min-LR continuation, schedule not comparable (methodology 2026-09-11)"},
    "selected": probe.to_dicts(),
    "milestones_per_arch": curves.group_by("arch").agg(pl.len().alias("n"), pl.col("step").max().alias("max_step")).sort("arch").to_dicts(),
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/s4_pretraining_probe.svg/.png and stats.json")
