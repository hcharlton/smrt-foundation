"""Reference-CNN performance on each pilot TRAIN subset (copy-derived from
analysis/m6a_confirmed_bracket). The fibertools CNN is fixed, so on val3 it is
one number by construction; what varies with train size is the subset itself
(deterministic first-N per class, fiber-clustered at small n). Scoring each
subset with the sidecar's reference scores shows pure subset-sampling noise
for a constant model - context for how (un)usual each n's training draw was.
Subsets are BALANCED (~50% positives): AUPR here is not comparable to the
natural-prevalence val3 anchors; AUROC is prevalence-invariant. The n=8M
dump is the 200k training prefix. Both inits share identical subsets
(verified), so the random dumps define them.

  python analysis/m6a_reference_trainsets/plot.py
"""

import json
from pathlib import Path

import altair as alt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

alt.data_transformers.enable("vegafusion")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXP = ROOT / "scripts/experiments/m6a_grid_2_2"  # renamed from m6a_pilot_2_2
SIDECAR = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap/reference_scores.parquet"

t95 = float(pl.read_parquet_metadata(SIDECAR)["t95"])

def brackets(df, col):
    conf = df.filter((pl.col("label") == 0) | (pl.col("ref_score") >= t95))
    return {"all": {"auroc": roc_auc_score(df["label"], df[col]),
                    "aupr": average_precision_score(df["label"], df[col])},
            "confirmed": {"auroc": roc_auc_score(conf["label"], conf[col]),
                          "aupr": average_precision_score(conf["label"], conf[col])}}

side_val3 = (pl.scan_parquet(SIDECAR).filter(pl.col("split") == "val3")
             .select("label", "score").collect()
             .rename({"score": "ref_score"}))
val3 = brackets(side_val3.with_columns(pl.col("ref_score").alias("s")), "s")

side_train = (pl.scan_parquet(SIDECAR).filter(pl.col("split") == "train")
              .select("label", "shard", "shard_row", "score").collect()
              .rename({"score": "ref_score"}))

stats = {"t95": t95, "reference_on_full_val3": val3, "train_subsets": {}}
rows = []
for p in sorted(EXP.glob("random/d768_L8/n*/preds_train.parquet")):
    n = int(p.parts[-2][1:])
    j = (pl.scan_parquet(p).select("label", "shard", "row").collect()
         .join(side_train, left_on=("label", "shard", "row"),
               right_on=("label", "shard", "shard_row"), how="inner"))
    b = brackets(j, "ref_score")
    stats["train_subsets"][f"n{n}"] = {**b, "n_rows": j.height,
                                       "pos_rate": float(j["label"].mean())}
    print(f"n{n:<8} ({j.height:,} rows): all AUROC {b['all']['auroc']:.4f} "
          f"AUPR {b['all']['aupr']:.4f} | confirmed AUROC "
          f"{b['confirmed']['auroc']:.4f} AUPR {b['confirmed']['aupr']:.4f}")
    for key, name in (("all", "all rows"), ("confirmed", "confirmed subset")):
        for metric in ("auroc", "aupr"):
            rows.append({"n": n, "rows": name, "metric": metric,
                         "value": b[key][metric]})
print(f"reference on full val3 (natural prevalence): "
      f"AUROC {val3['all']['auroc']:.4f} AUPR {val3['all']['aupr']:.4f}")

frame = pl.DataFrame(rows)
ns = sorted(frame["n"].unique())

def panel(metric, title, rule_val, show_legend):
    df = frame.filter(pl.col("metric") == metric)
    legend = alt.Legend(orient="bottom") if show_legend else None
    lo = 0.01 * (min(df["value"].min(), rule_val or 1.0) // 0.01)
    x = alt.X("n:Q", title="train size", scale=alt.Scale(type="log", padding=24),
              axis=alt.Axis(values=ns, format="~s"))
    y = alt.Y("value:Q", title=title, scale=alt.Scale(domain=[lo, 1.0]))
    color = alt.Color("rows:N", title=None,
                      scale=alt.Scale(domain=["all rows", "confirmed subset"],
                                      range=["#1f77b4", "#ff7f0e"]),
                      legend=legend)
    layers = [alt.Chart(df).mark_line(point=True).encode(x=x, y=y, color=color)]
    for name, dy in (("all rows", -11), ("confirmed subset", 15)):
        layers.append(alt.Chart(df.filter(pl.col("rows") == name))
                      .mark_text(dy=dy, fontSize=9)
                      .encode(x=x, y=y, text=alt.Text("value:Q", format=".4f")))
    if rule_val is not None:
        rdf = pl.DataFrame({"value": [rule_val], "label": ["full val3"]})
        layers.append(alt.Chart(rdf).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y=alt.Y("value:Q")))
        layers.append(alt.Chart(rdf).mark_text(
            align="left", baseline="bottom", dy=-3, fontSize=9, color="gray",
        ).encode(x=alt.value(6), y=alt.Y("value:Q"), text="label:N"))
    return alt.layer(*layers).properties(width=340, height=260, title=title)

chart = alt.hconcat(
    panel("auroc", "AUROC", val3["all"]["auroc"], show_legend=True),
    panel("aupr", "AUPR (balanced subsets)", None, show_legend=False),
).properties(
    title=alt.TitleParams(
        "reference CNN on the pilot train subsets",
        subtitle=["one fixed model; variation across n is subset-sampling "
                  "noise (fiber-clustered draws, balanced ~50% positives; "
                  "n=8M point = its 200k training prefix)"],
    )
).configure_axis(grid=True)

chart.save(str(OUT / "m6a_reference_trainsets.svg"))
chart.save(str(OUT / "m6a_reference_trainsets.png"), ppi=150)
with open(OUT / "stats.json", "w") as f:
    json.dump(stats, f, indent=4)
print(f"wrote {OUT}/m6a_reference_trainsets.svg/.png and stats.json")
