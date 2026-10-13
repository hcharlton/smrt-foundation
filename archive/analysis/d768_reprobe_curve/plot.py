"""d768 val1 probe curve, complete after the reprobe tail.

The ssl_58 d768_L8_long encoder's post-hoc val1 probe history
(probe_history_val1.csv, written by the reprobe sweeps + the
scratch/reprobe_d768_tail.sh patch runs). 571/571 milestones at cadence
10000, steps 0 -> 5.7M; the shaded band is the tail range the patch runs
filled last (~177 milestones, 3.94M-5.7M). auto_best (finetune.py ->
select_best_ssl_checkpoint, defaults: argmax probe_top1, no smoothing)
resolves to the marked step; the ssl_58_best d768 fine-tune targets load
that checkpoint at run time.

Self-contained: plain python + polars + altair (vegafusion transformer).
Outputs (d768_reprobe_curve.svg / .png, stats.json) land beside this script.

  python analysis/d768_reprobe_curve/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
CSV = ROOT / ("scripts/experiments/ssl_58_autoencoder_grid/"
              "size_d768_L8_long/probe_history_val1.csv")
TAIL_START, TAIL_END = 3_940_000, 5_700_000


def main():
    df = pl.read_csv(CSV).with_columns((pl.col("step") / 1e6).alias("step_m"))
    n = df.height
    best = {c: df.sort(c, descending=True).head(1) for c in ("probe_top1", "probe_auroc")}
    pick_step = best["probe_top1"]["step"][0]

    stats_text = (
        f"{n}/571 milestones, steps 0 -> {df['step'].max()/1e6:.2f}M (cadence 10k)\n"
        f"best probe_top1  {best['probe_top1']['probe_top1'][0]:.4f} at step "
        f"{best['probe_top1']['step'][0]/1e6:.2f}M \n"
        f"best probe_auroc {best['probe_auroc']['probe_auroc'][0]:.4f} at step "
        f"{best['probe_auroc']['step'][0]/1e6:.2f}M\n"
        f"tail {TAIL_START/1e6:.2f}M-{TAIL_END/1e6:.1f}")

    long = df.unpivot(index=["step", "step_m"],
                      variable_name="metric", value_name="value")

    band = alt.Chart(pl.DataFrame({"x0": [TAIL_START / 1e6], "x1": [TAIL_END / 1e6]})
                     ).mark_rect(opacity=0.08, color="black").encode(
        x="x0:Q", x2="x1:Q")

    lines = alt.Chart(long).mark_line(strokeWidth=1.5).encode(
        x=alt.X("step_m:Q", title="pretraining step (millions)"),
        y=alt.Y("value:Q", title="val1 probe metric",
                scale=alt.Scale(domain=[0.6, 0.82])),
        color=alt.Color("metric:N", title=None),
    )

    pick_rule = alt.Chart(pl.DataFrame({"x": [pick_step / 1e6]})).mark_rule(
        strokeDash=[5, 3], color="gray").encode(x="x:Q")
    marks = pl.concat([
        best["probe_top1"].select("step_m", value=pl.col("probe_top1"),
                                  label=pl.lit("auto_best: argmax probe_top1")),
        best["probe_auroc"].select("step_m", value=pl.col("probe_auroc"),
                                   label=pl.lit("best probe_auroc")),
    ])
    pts = alt.Chart(marks).mark_point(size=70, filled=True, color="black").encode(
        x="step_m:Q", y="value:Q")
    pt_labels = alt.Chart(marks).mark_text(align="left", dx=7, dy=-7, fontSize=11).encode(
        x="step_m:Q", y="value:Q", text="label:N")

    txt = alt.Chart(pl.DataFrame({"z": [0]})).mark_text(
        align="left", baseline="top", lineBreak="\n", fontSize=11, font="monospace",
    ).encode(x=alt.value(8), y=alt.value(8), text=alt.value(stats_text))

    chart = (band + lines + pick_rule + pts + pt_labels + txt).properties(
        width=760, height=320,
        title=alt.TitleParams(
            "ssl_58 d768_L8_long: val1 probe history with reprobe",
            subtitle=["shaded band: reprobed section "]),
    )

    chart.save(str(OUT_DIR / "d768_reprobe_curve.svg"))
    chart.save(str(OUT_DIR / "d768_reprobe_curve.png"), ppi=150)
    with open(OUT_DIR / "stats.json", "w") as f:
        json.dump({"milestones": n,
                   "best_probe_top1": float(best["probe_top1"]["probe_top1"][0]),
                   "best_probe_top1_step": int(best["probe_top1"]["step"][0]),
                   "best_probe_auroc": float(best["probe_auroc"]["probe_auroc"][0]),
                   "best_probe_auroc_step": int(best["probe_auroc"]["step"][0]),
                   "auto_best_step": int(pick_step)}, f, indent=4)
    print(stats_text)
    print(f"wrote {OUT_DIR}/d768_reprobe_curve.svg/.png and stats.json")


if __name__ == "__main__":
    main()
