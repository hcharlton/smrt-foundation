"""Label-noise robustness bracket for the m6A pilot: SSL-random AUPR gap per
train size on (a) all val3 rows - the primary, provenance-matched scoreboard,
slanted toward models trained on the raw GMM labels - and (b) the confirmed
subset (suspect positives with reference score < t95 dropped), which is
circularly slanted toward the fibertools CNN. Decision rule
(docs/fiberseq_m6a_dataset.md): conclusions stand if orderings and gap signs
hold on (b). Reference-CNN AUPR on both brackets lands in stats.json.

  python analysis/m6a_confirmed_bracket/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXP = ROOT / "scripts/experiments/m6a_grid_2_2"  # renamed from m6a_pilot_2_2
SIDECAR = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap/reference_scores.parquet"

t95 = float(pl.read_parquet_metadata(SIDECAR)["t95"])
side = (pl.scan_parquet(SIDECAR).filter(pl.col("split") == "val3")
        .select("label", "shard", "shard_row", "score").collect()
        .rename({"score": "ref_score"}))

def brackets(df, col):
    conf = df.filter((pl.col("label") == 0) | (pl.col("ref_score") >= t95))
    return {"all": average_precision_score(df["label"], df[col]),
            "confirmed": average_precision_score(conf["label"], conf[col])}

stats = {"t95": t95, "reference_cnn": brackets(side, "ref_score"), "combos": {}}
for p in sorted(EXP.glob("*/d768_L8/n*/preds_val3.parquet")):
    init, n = p.parts[-4], int(p.parts[-2][1:])
    j = (pl.scan_parquet(p).select("label", "shard", "row", "prob").collect()
         .join(side, left_on=("label", "shard", "row"),
               right_on=("label", "shard", "shard_row"), how="inner"))
    stats["combos"][f"{init}/n{n}"] = b = brackets(j, "prob")
    print(f"{init:12s} n{n:<8}: all {b['all']:.4f} | confirmed {b['confirmed']:.4f}")
print(f"reference CNN: all {stats['reference_cnn']['all']:.4f} | "
      f"confirmed {stats['reference_cnn']['confirmed']:.4f}")

ns = sorted({int(k.split("/n")[1]) for k in stats["combos"]
             if f"random/n{k.split('/n')[1]}" in stats["combos"]
             and f"ssl_58_best/n{k.split('/n')[1]}" in stats["combos"]})
gaps = pl.DataFrame([
    {"n": n, "rows": rows,
     "gap": stats["combos"][f"ssl_58_best/n{n}"][key]
            - stats["combos"][f"random/n{n}"][key]}
    for n in ns for key, rows in (("all", "all rows"), ("confirmed", "confirmed subset"))])

base = alt.Chart(gaps).encode(
    alt.X("n:Q", title="train size", scale=alt.Scale(type="log", padding=24),
          axis=alt.Axis(values=ns, format="~s")),
    alt.Y("gap:Q", title="AUPR gap: ssl_58_best - random"),
    alt.Color("rows:N", title=None,
              scale=alt.Scale(domain=["all rows", "confirmed subset"],
                              range=["#1f77b4", "#ff7f0e"]),
              legend=alt.Legend(orient="bottom")),
)
zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(
    strokeDash=[4, 4], color="gray").encode(y="y:Q")
labels = [alt.Chart(gaps.filter(pl.col("rows") == rows))
          .mark_text(dy=dy, fontSize=9).encode(
              alt.X("n:Q", scale=alt.Scale(type="log", padding=24)),
              alt.Y("gap:Q"), text=alt.Text("gap:Q", format="+.4f"))
          for rows, dy in (("all rows", -11), ("confirmed subset", 15))]
chart = alt.layer(zero, base.mark_line(point=True), *labels).properties(
    title=alt.TitleParams("m6A SSL gap is robust to label cleaning",
                          subtitle="full val3; confirmed = suspect positives "
                                   "(reference score < t95) dropped"),
    width=440, height=280,
).configure_axis(grid=True)

chart.save(str(OUT / "m6a_confirmed_bracket.svg"))
chart.save(str(OUT / "m6a_confirmed_bracket.png"), ppi=150)
with open(OUT / "stats.json", "w") as f:
    json.dump(stats, f, indent=4)
print(f"wrote {OUT}/m6a_confirmed_bracket.svg/.png and stats.json")
