"""Supplement Fig S8: the mean methylated and the mean unmethylated window of both benchmarks.

For every window position the mean of the normalised inter-pulse duration (upper strip) and pulse width (lower
strip) over the rows of each class, in the units the model receives: log1p, then a z-score with one mean and one
SD per channel. A mean window shows only the difference of the classes in their first moment, one position at a
time; the best single position of the upper strips is the no-model floor of Fig S1.

(a) 5mC windows. Grey band: the CpG (positions 15 and 16). Both strand views are pooled, as in the rows the
    classifier is given.
(b) m6A windows. Grey band: the modified site (position 15). Only positions 8 .. 22 hold the source window; the
    rest of the row is padding and is not drawn.
Dashed: 0, the mean of the channel.

Rows: full val3 of both stores, the rows of Fig S1, unpadded positions only. Normaliser per benchmark and
channel: the mean and SD of log1p over all positions of an equal-weight mix of the two classes, which is what a
fine-tune run fits on its class-balanced training windows. Everything is computed here; the script writes the
figure and nothing else. CPU, a few minutes, about 4 GB.

  python report/supplement/mean_windows/plot.py
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
VAL = ROOT / "data/01_processed/val_sets"
SHARDS = {  # benchmark -> class -> every val3 shard; the counts are pinned, a store of another shape fails below
    "5mC windows": {"methylated": [VAL / f"cpg_pos_v3.memmap/val3/shard_{i:05d}.npy" for i in range(3)],
                    "unmethylated": [VAL / f"cpg_neg_v3.memmap/val3/shard_{i:05d}.npy" for i in range(8)]},
    "m6A windows": {"methylated": [VAL / f"m6a_2_2.memmap/pos/val3/shard_{i:05d}.npy" for i in range(72)],
                    "unmethylated": [VAL / f"m6a_2_2.memmap/neg/val3/shard_{i:05d}.npy" for i in range(485)]},
}
M6A = json.loads((ROOT / "data/01_processed/val_sets/m6a_2_2.memmap/pos/val3/schema.json").read_text())
SITES = {"5mC windows": ((15, 16), "CpG"), "m6A windows": ((M6A["center_index"], M6A["center_index"]), "m6A site")}
CHANNELS = ["IPD", "PW"]  # columns 1 and 2 of a row: [token, IPD, PW, padding flag]
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # class colours, as in the PCA figure
MUTED, SITE, RULE = "#52514e", "#dcdcdc", "#9c9c9c"  # labels, the modification site, the dashed rule: as Fig S1
N_POSITIONS = 32
WIDTH, HEIGHT = 330, 130

# ---------------------------------------------------------------- data
def class_sums(paths):
    """Over the unpadded positions of one class: n per position, the sum of log1p per (channel, position), the sum of squares per channel."""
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
    return n, total, squares, n_rows


records = []
for benchmark, by_class in SHARDS.items():
    sums = {cls: class_sums(paths) for cls, paths in by_class.items()}
    # the normaliser of an equal-weight mix of the two classes: each class enters by its own mean and second moment
    mean = np.mean([total.sum(1) / n.sum() for n, total, _, _ in sums.values()], axis=0)
    sd = np.sqrt(np.mean([squares / n.sum() for n, _, squares, _ in sums.values()], axis=0) - mean ** 2)
    print(f"{benchmark}: rows {', '.join(f'{cls} {s[3]:,}' for cls, s in sums.items())}; "
          f"log1p mean IPD {mean[0]:.4f} PW {mean[1]:.4f}, SD IPD {sd[0]:.4f} PW {sd[1]:.4f}")
    for cls, (n, total, _, _) in sums.items():
        for c, channel in enumerate(CHANNELS):
            records += [{"benchmark": benchmark, "class": cls, "channel": channel, "position": p, "z": (total[c, p] / n[p] - mean[c]) / sd[c]}
                        for p in range(N_POSITIONS) if n[p] > 0]
means = pl.DataFrame(records)
gap = (means.pivot(on="class", index=["benchmark", "channel", "position"], values="z")
       .with_columns((pl.col("methylated") - pl.col("unmethylated")).alias("difference")))
for (benchmark, channel), d in gap.group_by("benchmark", "channel", maintain_order=True):
    top = d.sort(pl.col("difference").abs(), descending=True).row(0, named=True)
    print(f"{benchmark}, {channel}: largest difference of the class means {top['difference']:+.3f} SD at position {top['position']}")

# ---------------------------------------------------------------- panels
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)
X_DOMAIN = [-0.5, N_POSITIONS - 0.5]


def strip(benchmark, channel, top):
    """One channel of one benchmark: the site band, the dashed zero, the two class means."""
    d = means.filter((pl.col("benchmark") == benchmark) & (pl.col("channel") == channel))
    lo, hi = min(0.0, float(d["z"].min())), max(0.0, float(d["z"].max()))
    domain = [lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo)]
    axis = alt.Axis(values=list(range(0, N_POSITIONS, 5)), grid=False) if not top else alt.Axis(values=list(range(0, N_POSITIONS, 5)), grid=False, labels=False)
    x = alt.X("position:Q").scale(domain=X_DOMAIN, nice=False).axis(axis).title(None if top else "window position")
    y = lambda field: alt.Y(f"{field}:Q").scale(domain=domain, nice=False).title(f"mean {channel} (z-score)")
    (first, last), label = SITES[benchmark]
    band = alt.Chart(pl.DataFrame({"x0": [first - 0.5], "x1": [last + 0.5], "top": [domain[1]], "label": [label]}))
    layers = [band.mark_rect(color=SITE).encode(alt.X("x0:Q").scale(domain=X_DOMAIN, nice=False), alt.X2("x1:Q")),
              alt.Chart(pl.DataFrame({"zero": [0.0]})).mark_rule(strokeDash=[4, 4], color=RULE).encode(y("zero")),
              alt.Chart(d).mark_line(strokeWidth=2, strokeJoin="round", point=alt.OverlayMarkDef(filled=True, size=22)).encode(
                  x, y("z"), alt.Color("class:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None))]
    if top:  # the labels sit in the upper strip only
        layers.append(band.mark_text(align="right", baseline="top", dx=-4, dy=2, fontSize=9, color=MUTED).encode(alt.X("x0:Q"), y("top"), alt.Text("label:N")))
        drawn = d["position"].unique().sort()
        if len(drawn) < N_POSITIONS:
            padding = pl.DataFrame({"position": [(drawn[0] - 1) / 2, (drawn[-1] + N_POSITIONS) / 2], "y": [(domain[0] + domain[1]) / 2] * 2, "label": ["padding"] * 2})
            layers.append(alt.Chart(padding).mark_text(fontSize=9, color=RULE).encode(alt.X("position:Q"), y("y"), alt.Text("label:N")))
    return alt.layer(*layers).properties(width=WIDTH, height=HEIGHT)


def panel(benchmark):
    return alt.vconcat(strip(benchmark, "IPD", True), strip(benchmark, "PW", False), spacing=8).properties(
        title=alt.TitleParams(benchmark, fontWeight="normal", anchor="middle"))


chart = (
    alt.hconcat(*[alt.hconcat(panel(b)).properties(title=letter(l)) for l, b in zip("ab", SHARDS)], spacing=28)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_axisY(labelBound=True)  # a label that would stick out above a strip is dropped: it would shift that panel's title
    .configure_legend(labelFontSize=10, symbolSize=60, symbolStrokeWidth=2)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s8_mean_windows.svg"))
chart.save(str(OUT / "s8_mean_windows.png"), ppi=300)
print(f"wrote {OUT}/s8_mean_windows.svg/.png")
