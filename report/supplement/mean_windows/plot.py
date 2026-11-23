"""Supplement Fig S8: the mean methylated and the mean unmethylated window of both benchmarks. Reads full val3 of both stores
(the rows of Fig S1), normalises log1p IPD and PW with one mean and SD per channel from an equal-weight mix of the two classes
(what a fine-tune run fits on its balanced training windows) and draws the class mean per position, IPD above PW, the site
shaded, zero dashed; m6A positions outside the source window are padding and not drawn. The best IPD position is Fig S1's floor."""

import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
VAL = ROOT / "data/01_processed/val_sets"
SHARDS = {  # benchmark -> class -> every val3 shard; the counts are pinned, a store of another shape fails below
    "5mC windows": {"methylated": [VAL / f"cpg_pos_v3.memmap/val3/shard_{i:05d}.npy" for i in range(3)],
                    "unmethylated": [VAL / f"cpg_neg_v3.memmap/val3/shard_{i:05d}.npy" for i in range(8)]},
    "m6A windows": {"methylated": [VAL / f"m6a_2_2.memmap/pos/val3/shard_{i:05d}.npy" for i in range(72)],
                    "unmethylated": [VAL / f"m6a_2_2.memmap/neg/val3/shard_{i:05d}.npy" for i in range(485)]},
}
CENTER_M6A = json.loads((ROOT / "data/01_processed/val_sets/m6a_2_2.memmap/pos/val3/schema.json").read_text())["center_index"]
SITES = {"5mC windows": ((15, 16), "CpG"), "m6A windows": ((CENTER_M6A, CENTER_M6A), "m6A site")}  # the shaded positions and their label
CHANNELS = ["IPD", "PW"]  # columns 1 and 2 of a row: [token, IPD, PW, padding flag]
N_POSITIONS = 32
X_DOMAIN = [-0.5, N_POSITIONS - 0.5]

sums = {}  # (benchmark, class) -> over the unpadded positions: n per position, the sum of log1p per (channel, position), the sum of squares per channel, rows
for benchmark, by_class in SHARDS.items():
    for cls, paths in by_class.items():
        assert not paths[-1].with_name(f"shard_{len(paths):05d}.npy").exists(), f"{paths[-1].parent}: more shards than listed"
        n, total, squares, n_rows = np.zeros(N_POSITIONS), np.zeros((2, N_POSITIONS)), np.zeros(2), 0
        for path in paths:
            shard = np.load(path)  # whole shard, sequential read: [rows, 32, 4] float16
            real = shard[:, :, 3] == 0
            log = np.log1p(shard[:, :, 1:3].astype(np.float32)) * real[:, :, None]  # padded positions add 0
            n += real.sum(0)
            total += log.sum(0, dtype=np.float64).T
            squares += np.square(log).sum((0, 1), dtype=np.float64)
            n_rows += len(shard)
        sums[benchmark, cls] = (n, total, squares, n_rows)

df_norm = (  # per benchmark and channel: the normaliser of an equal-weight mix of the two classes, each class by its own mean and second moment
    pl.DataFrame([{"benchmark": b, "class": c, "channel": ch, "rows": n_rows, "mean": total[k].sum() / n.sum(), "second_moment": squares[k] / n.sum()}
                  for (b, c), (n, total, squares, n_rows) in sums.items() for k, ch in enumerate(CHANNELS)])
    .group_by("benchmark", "channel", maintain_order=True)
    .agg(pl.col("rows").filter(pl.col("class") == "methylated").first().alias("rows_methylated"),
         pl.col("rows").filter(pl.col("class") == "unmethylated").first().alias("rows_unmethylated"),
         pl.col("mean").mean(),
         (pl.col("second_moment").mean() - pl.col("mean").mean().pow(2)).sqrt().alias("sd"))
)
df_means = (  # per benchmark, class, channel and position: the class mean of the normalised value, unpadded positions only
    pl.DataFrame([{"benchmark": b, "class": c, "channel": ch, "position": p, "n": n[p], "total": total[k, p]}
                  for (b, c), (n, total, _, _) in sums.items() for k, ch in enumerate(CHANNELS) for p in range(N_POSITIONS)])
    .filter(pl.col("n") > 0)
    .join(df_norm.select("benchmark", "channel", "mean", "sd"), on=["benchmark", "channel"])
    .with_columns(((pl.col("total") / pl.col("n") - pl.col("mean")) / pl.col("sd")).alias("z"))
    .select("benchmark", "class", "channel", "position", "z")
)
df_gap = (  # per benchmark and channel: the position where the class means differ most
    df_means.pivot(on="class", index=["benchmark", "channel", "position"], values="z")
    .with_columns((pl.col("methylated") - pl.col("unmethylated")).alias("difference"))
    .sort(pl.col("difference").abs(), descending=True)
    .group_by("benchmark", "channel", maintain_order=True).first()
    .sort("benchmark", "channel")
)

pl.Config.set_tbl_rows(130)
pl.Config.set_tbl_width_chars(200)
print(df_norm)
print(df_gap)
print(df_means)

# ---- styling, cosmetic only
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # class colours, as in the PCA figure
MUTED, SITE, RULE = "#52514e", "#dcdcdc", "#9c9c9c"  # labels, the modification site, the dashed rule: as Fig S1
WIDTH, HEIGHT = 330, 130
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, symbolSize=60, symbolStrokeWidth=2)

# one panel per benchmark: the IPD strip above the PW strip; each strip = site band, dashed zero, the two class means
panels = []
for letter, (benchmark, ((first, last), label)) in zip("ab", SITES.items()):
    strips = []
    for channel in CHANNELS:
        top = channel == "IPD"  # the upper strip carries the labels and no x labels
        in_strip = (pl.col("benchmark") == benchmark) & (pl.col("channel") == channel)
        lo, hi = min(0.0, float(df_means.filter(in_strip)["z"].min())), max(0.0, float(df_means.filter(in_strip)["z"].max()))
        domain = [lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo)]
        y_title = f"mean {channel} (z-score)"
        x = alt.X("position:Q").scale(domain=X_DOMAIN, nice=False).title(None if top else "window position")
        x = x.axis(values=list(range(0, N_POSITIONS, 5)), grid=False, labels=False) if top else x.axis(values=list(range(0, N_POSITIONS, 5)), grid=False)
        band = alt.Chart(pl.DataFrame({"x0": [first - 0.5], "x1": [last + 0.5], "top": [domain[1]], "label": [label]}))
        layers = [
            band.mark_rect(color=SITE).encode(alt.X("x0:Q").scale(domain=X_DOMAIN, nice=False), alt.X2("x1:Q")),
            alt.Chart(pl.DataFrame({"zero": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(alt.Y("zero:Q").scale(domain=domain, nice=False).title(y_title)),
            alt.Chart(df_means.filter(in_strip)).mark_line(strokeWidth=2, strokeJoin="round", point=alt.OverlayMarkDef(filled=True, size=22)).encode(
                x, alt.Y("z:Q").scale(domain=domain, nice=False).title(y_title),
                alt.Color("class:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None)),
        ]
        if top:
            layers.append(band.mark_text(align="right", baseline="top", dx=-4, dy=2, fontSize=9, color=MUTED).encode(
                alt.X("x0:Q"), alt.Y("top:Q").scale(domain=domain, nice=False).title(y_title), alt.Text("label:N")))
            drawn = df_means.filter(in_strip).select(pl.col("position").min().alias("lo"), pl.col("position").max().alias("hi"), pl.col("position").n_unique().alias("n")).row(0)
            if drawn[2] < N_POSITIONS:  # the padding on both sides of the source window, labelled once
                layers.append(alt.Chart(pl.DataFrame({"position": [(drawn[0] - 1) / 2, (drawn[1] + N_POSITIONS) / 2],
                                                      "y": [(domain[0] + domain[1]) / 2] * 2, "label": ["padding"] * 2}))
                              .mark_text(fontSize=9, color=RULE).encode(alt.X("position:Q"), alt.Y("y:Q").scale(domain=domain, nice=False).title(y_title), alt.Text("label:N")))
        strips.append(alt.layer(*layers).properties(width=WIDTH, height=HEIGHT))
    panels.append(alt.hconcat(alt.vconcat(*strips, spacing=8).properties(title=alt.TitleParams(benchmark, fontWeight="normal", anchor="middle")))
                  .properties(title=alt.TitleParams(letter, **LETTER)))

chart = (
    alt.hconcat(*panels, spacing=28)
    .configure_axis(**AXIS)
    .configure_axisY(labelBound=True)  # a label that would stick out above a strip is dropped: it would shift that panel's title
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s8_mean_windows.svg")))
chart.save(str(Path(__file__).with_name("s8_mean_windows.png")), ppi=300)
