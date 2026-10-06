"""Supplement Fig S6: the two kinetics channels as stored and as the encoder receives them.

The pretraining store holds the inter-pulse duration (IPD) and the pulse width (PW) of every base as the 0 to 255
PacBio codec value. The loader applies log1p and a per-channel z-score with one mean and one SD per run, so the
encoder's input takes 256 values per channel. Both rows are histograms with one bar per codec value: nothing is
smoothed and no bin width is chosen.

(a) As stored: the share of positions at each codec value.
(b) As the encoder receives them: the same bars with their edges carried through z = (log1p(v) - mean) / SD and
    height = share / width, so the area of a bar is still its share of positions.

Two features of the stored values are visible in both rows. The mass per code doubles at 64 and again at 128:
there the codec's step goes from 1 to 2 to 4 frames, and log1p acts on the code, so the encoder's input carries
the same steps. Below 64 the codes alternate, even values holding more positions than their odd neighbours; the
shares on even and on odd codes are printed. The cause of the alternation is not established here.

Rows: 8 shards at a fixed stride over the part of the store that existed when the encoders were trained, unpadded
positions only. Normaliser: the mean and SD saved in the selected d768 checkpoint (every ssl_58 checkpoint carries
the same values). Everything is computed here; the script writes the figure and nothing else.

  python report/supplement/kinetics_distributions/plot.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
STORE = ROOT / "data/01_processed/ssl_sets/yoran_raw.memmap"
SHARDS = [STORE / f"shard_{i:05d}.npy" for i in range(0, 6400, 800)]  # 8 of the 6,605 shards the store held at pretraining time
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt"
CHANNELS = {"inter-pulse duration": 1, "pulse width": 2}  # column of the store: [token, IPD, PW, padding flag]
INK = "#33302e"  # one distribution per plot, no series: the neutral ink
WIDTH, HEIGHT = 330, 200
CODE_DOMAIN, CODE_TICKS = [-0.5, 255.5], [0, 64, 128, 192, 255]  # ticks where the codec changes its step
Z_DOMAIN, Z_TICKS = [-5, 5], list(range(-4, 5, 2))  # every bar with a visible share lies inside

# ---------------------------------------------------------------- data
codes = np.arange(256)
counts = {name: np.zeros(256, dtype=np.int64) for name in CHANNELS}
for path in SHARDS:
    shard = np.load(path)  # whole shard, sequential read: [16384, 4096, 4] float16
    real = shard[:, :, 3] == 0
    for name, column in CHANNELS.items():
        values = shard[:, :, column][real]
        assert (values == np.round(values)).all() and values.min() >= 0 and values.max() <= 255, f"{path.name}: not codec values"
        counts[name] += np.bincount(values.astype(np.int64), minlength=256)
    print(f"{path.name}: {int(real.sum()):,} unpadded positions")

checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
mean, sd = checkpoint["norm_means"].tolist(), checkpoint["norm_stds"].tolist()  # indexed by store column


def histogram(name):
    """One bar per codec value: its share of positions, and the same bar carried through the normaliser."""
    column, share = CHANNELS[name], counts[name] / counts[name].sum()
    z = lambda v: (np.log1p(v) - mean[column]) / sd[column]
    log = np.log1p(codes)
    here = (share * log).sum()
    print(f"{name}: checkpoint mean {mean[column]:.4f} SD {sd[column]:.4f}; these rows mean {here:.4f} SD {np.sqrt((share * (log - here) ** 2).sum()):.4f}; "
          f"share at codes 64 and above {share[64:].sum():.4f}; below 64 on even codes {share[0:64:2].sum():.4f}, on odd codes {share[1:64:2].sum():.4f}")
    bars = pl.DataFrame({"x0": codes - 0.5, "x1": codes + 0.5, "share": share, "z0": z(codes - 0.5), "z1": z(codes + 0.5), "zero": 0.0})
    return bars.with_columns((pl.col("share") / (pl.col("z1") - pl.col("z0"))).alias("density")).filter(pl.col("share") > 0)


bars = {name: histogram(name) for name in CHANNELS}

# ---------------------------------------------------------------- panels
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)


def panel(name, left, right, height, x_domain, ticks, x_title, y_title, y_max):
    x = alt.X(f"{left}:Q").scale(domain=x_domain, nice=False).axis(values=ticks, grid=False).title(x_title)
    y = alt.Y(f"{height}:Q").scale(domain=[0, y_max], nice=False).title(y_title)
    y = y if y_title else y.axis(labels=False, ticks=False)
    # the thin stroke closes the seams between neighbouring bars
    return alt.Chart(bars[name]).mark_rect(color=INK, stroke=INK, strokeWidth=0.3, clip=True).encode(x, alt.X2(f"{right}:Q"), y, alt.Y2("zero:Q")).properties(
        width=WIDTH, height=HEIGHT, title=alt.TitleParams(name, fontWeight="normal"))


def row(left, right, height, x_domain, ticks, x_title, y_title):
    """The two channels on one y scale; the axis title sits on the left plot."""
    y_max = 1.05 * max(float(d[height].max()) for d in bars.values())
    return alt.hconcat(*[panel(name, left, right, height, x_domain, ticks, x_title, y_title if i == 0 else None, y_max)
                         for i, name in enumerate(CHANNELS)], spacing=24)


row_a = row("x0", "x1", "share", CODE_DOMAIN, CODE_TICKS, "stored value (codec)", "share of positions").properties(title=letter("a"))
row_b = row("z0", "z1", "density", Z_DOMAIN, Z_TICKS, "model input (log1p, z-score)", "density").properties(title=letter("b"))
chart = (
    alt.vconcat(row_a, row_b, spacing=28)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s6_kinetics_distributions.svg"))
chart.save(str(OUT / "s6_kinetics_distributions.png"), ppi=300)
print(f"wrote {OUT}/s6_kinetics_distributions.svg/.png")
