"""Supplement Fig S6: the two kinetics channels as stored and after the loader's normalisation. Reads 8 shards of the
pretraining store (IPD and PW as the 0 to 255 PacBio codec value, unpadded positions) and the normaliser saved in the d768
oracle milestone, and draws per channel the share of positions per pair of codec values (a) and the same bars carried through
log1p and the z-score with height = share / width (b). The mass per code doubles at 64 and 128, where the codec's step changes."""

import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "data/01_processed/ssl_sets/yoran_raw_v3.memmap"
SHARDS = [STORE / f"shard_{i:05d}.npy" for i in range(0, 11768, 1471)]  # 8 of the 11,768 shards of the store, evenly spaced
CKPT = ROOT / "scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3850000.pt"  # the d768 oracle milestone
assert json.loads((ROOT / "data/02_analysis/encoder_oracle.json").read_text())["d768_L8"]["step"] == 3_850_000
CHANNELS = {"inter-pulse duration": 1, "pulse width": 2}  # column of the store: [token, IPD, PW, padding flag]
CODES_PER_BAR = 2  # an even codec value and the odd one after it share a bar, so the even-odd comb below 64 cancels
CODE_DOMAIN, CODE_TICKS = [-0.5, 255.5], [0, 64, 128, 192, 255]  # ticks where the codec changes its step
Z_DOMAIN, Z_TICKS = [-5, 5], list(range(-4, 5, 2))  # every bar with a visible share lies inside

counts = {name: np.zeros(256, dtype=np.int64) for name in CHANNELS}  # positions per codec value, unpadded only
for path in SHARDS:
    shard = np.load(path)  # whole shard, sequential read: [16384, 4096, 4] float16
    real = shard[:, :, 3] == 0
    for name, column in CHANNELS.items():
        values = shard[:, :, column][real]
        assert (values == np.round(values)).all() and values.min() >= 0 and values.max() <= 255, f"{path.name}: not codec values"
        counts[name] += np.bincount(values.astype(np.int64), minlength=256)
    print(path.name, int(real.sum()), "unpadded positions")
checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
mean, sd = checkpoint["norm_means"].tolist(), checkpoint["norm_stds"].tolist()  # the run's normaliser, indexed by store column

df_codes = (  # per channel and codec value: the share of positions, with the checkpoint's normaliser for the channel
    pl.DataFrame({"channel": np.repeat(list(CHANNELS), 256), "code": np.tile(np.arange(256), len(CHANNELS)),
                  "count": np.concatenate([counts[name] for name in CHANNELS])})
    .with_columns((pl.col("count") / pl.col("count").sum().over("channel")).alias("share"))
    .join(pl.DataFrame({"channel": list(CHANNELS), "mean": [mean[c] for c in CHANNELS.values()], "sd": [sd[c] for c in CHANNELS.values()]}), on="channel")
)
df_bars = (  # one bar per CODES_PER_BAR codec values, carried through the normaliser: height = share / width keeps the area a share
    df_codes.with_columns((pl.col("code") // CODES_PER_BAR).alias("bar"))
    .group_by("channel", "bar", "mean", "sd", maintain_order=True).agg(pl.col("share").sum(), pl.col("code").min().alias("first_code"))
    .with_columns((pl.col("first_code") - 0.5).alias("x0"))
    .with_columns((pl.col("x0") + CODES_PER_BAR).alias("x1"))
    .with_columns(((pl.col("x0").log1p() - pl.col("mean")) / pl.col("sd")).alias("z0"),
                  ((pl.col("x1").log1p() - pl.col("mean")) / pl.col("sd")).alias("z1"),
                  pl.lit(0.0).alias("zero"))
    .with_columns((pl.col("share") / CODES_PER_BAR).alias("per_code"), (pl.col("share") / (pl.col("z1") - pl.col("z0"))).alias("density"))
    .filter(pl.col("share") > 0)
    .select("channel", "x0", "x1", "share", "z0", "z1", "zero", "per_code", "density")
)
y_max_a = 1.05 * float(df_bars["per_code"].max())  # the two channels of a row share one y scale
y_max_b = 1.05 * float(df_bars["density"].max())

pl.Config.set_tbl_width_chars(250)
print(df_codes.group_by("channel", maintain_order=True).agg(
    pl.col("mean").first().alias("checkpoint_mean"),
    pl.col("sd").first().alias("checkpoint_sd"),
    (pl.col("share") * pl.col("code").log1p()).sum().alias("rows_mean"),
    (pl.col("share") * (pl.col("code").log1p() - (pl.col("share") * pl.col("code").log1p()).sum()).pow(2)).sum().sqrt().alias("rows_sd"),
    pl.col("share").filter(pl.col("code") >= 64).sum().alias("share_64_and_above"),
    pl.col("share").filter((pl.col("code") < 64) & (pl.col("code") % 2 == 0)).sum().alias("share_below_64_even"),
    pl.col("share").filter((pl.col("code") < 64) & (pl.col("code") % 2 == 1)).sum().alias("share_below_64_odd")))
print(df_bars.group_by("channel", maintain_order=True).agg(pl.len().alias("bars"), pl.col("share").max().alias("max_share"), pl.col("density").max().alias("max_density")))

# ---- styling, cosmetic only
INK = "#33302e"  # one distribution per plot, no series: the neutral ink
WIDTH, HEIGHT = 330, 200
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL = dict(fontWeight="normal")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")

# (a) as stored: the share of positions per codec value; (b) the same bars after log1p and the z-score
panels_a, panels_b = [], []
for i, name in enumerate(CHANNELS):
    bars = alt.Chart(df_bars.filter(pl.col("channel") == name)).mark_rect(color=INK, stroke=INK, strokeWidth=0.3, clip=True)  # the thin stroke closes the seams
    x = alt.X("x0:Q").scale(domain=CODE_DOMAIN, nice=False).axis(values=CODE_TICKS, grid=False).title("stored value (codec)")
    y = alt.Y("per_code:Q").scale(domain=[0, y_max_a], nice=False).title("share of positions per codec value" if i == 0 else None)
    if i > 0:
        y = y.axis(labels=False, ticks=False)
    panels_a.append(bars.encode(x, alt.X2("x1:Q"), y, alt.Y2("zero:Q")).properties(width=WIDTH, height=HEIGHT, title=alt.TitleParams(name, **PANEL)))
    x = alt.X("z0:Q").scale(domain=Z_DOMAIN, nice=False).axis(values=Z_TICKS, grid=False).title("normalised value (log1p, z-score)")
    y = alt.Y("density:Q").scale(domain=[0, y_max_b], nice=False).title("density" if i == 0 else None)
    if i > 0:
        y = y.axis(labels=False, ticks=False)
    panels_b.append(bars.encode(x, alt.X2("z1:Q"), y, alt.Y2("zero:Q")).properties(width=WIDTH, height=HEIGHT, title=alt.TitleParams(name, **PANEL)))

chart = (
    alt.vconcat(alt.hconcat(*panels_a, spacing=24).properties(title=alt.TitleParams("a", **LETTER)),
                alt.hconcat(*panels_b, spacing=24).properties(title=alt.TitleParams("b", **LETTER)), spacing=28)
    .configure_axis(**AXIS)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s6_kinetics_distributions.svg")))
chart.save(str(Path(__file__).with_name("s6_kinetics_distributions.png")), ppi=300)
