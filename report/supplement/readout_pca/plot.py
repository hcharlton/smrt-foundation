"""Supplement Fig S7: principal components of the kinetics window and of the encoder's readout, 5mC windows. Reads 200,000
seeded rows per class of the first train shard of each CpG store and the d768 oracle milestone, embeds 10,000 per class with
the pretrained and with an untrained encoder (seed 0), and draws 1,500 per class on PC1 and PC2 of (a) the normalised 64-d
kinetics window, (b) the untrained readout, (c) the pretrained readout; no label enters a PCA, labels colour and score afterwards."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # the encoder class comes from the package

import altair as alt
import numpy as np
import polars as pl
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from smrt_foundation.model import SmrtEncoderSmallRF

POS = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap/train/shard_00000.npy"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"
CKPT = ROOT / "scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3850000.pt"  # the d768 oracle milestone
assert json.loads((ROOT / "data/02_analysis/encoder_oracle.json").read_text())["d768_L8"]["step"] == 3_850_000
N_FIT, N_POINTS, N_PC, SEED = 200_000, 1_500, 10, 0
N_EMBED, BATCH = 10_000, 2048
ORDER = ["normalised kinetics window (64-d)", "untrained encoder (768-d)", "pretrained encoder (768-d)"]  # panels a, b, c

# the rows: N_FIT seeded random rows per class, log1p + z-scored on that sample, as a fine-tune run fits its normaliser on the labelled windows at hand
rng = np.random.default_rng(SEED)
pos = np.load(POS)  # whole shard, sequential read
pos = pos[np.sort(rng.choice(len(pos), N_FIT, replace=False))].astype(np.float32)
neg = np.load(NEG)
neg = neg[np.sort(rng.choice(len(neg), N_FIT, replace=False))].astype(np.float32)
x = np.concatenate([pos, neg])  # [2 * N_FIT, 32, 4]: token, IPD, PW, padding flag
y = np.r_[np.ones(N_FIT), np.zeros(N_FIT)]
log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
x[:, :, 1:3] = (log - log[active].mean(0)) / log[active].std(0, ddof=1)
keep = rng.permutation(np.r_[rng.choice(N_FIT, N_POINTS, replace=False), N_FIT + rng.choice(N_FIT, N_POINTS, replace=False)])
extra = [offset + rng.choice(np.setdiff1d(np.arange(N_FIT), keep[(keep >= offset) & (keep < offset + N_FIT)] - offset), N_EMBED - N_POINTS, replace=False)
         for offset in (0, N_FIT)]
rows = np.r_[keep, extra[0], extra[1]]  # the drawn points first (shuffled over the classes), then the extra rows
x, y = x[rows], y[rows]
del pos, neg, log, active

# the encoders: the oracle milestone, and the same architecture untrained at seed 0
checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
config = checkpoint["config"]["smrt2vec"]
assert checkpoint["config"].get("cnn_variant", config.get("cnn_variant", "small_rf")) == "small_rf"
pretrained = SmrtEncoderSmallRF(d_model=config["d_model"], n_layers=config["n_layers"], n_head=config["n_head"], max_len=config["context"])
pretrained.load_state_dict({k: v for k, v in checkpoint["encoder_state_dict"].items() if not (k == "pe.pe" and v.shape != pretrained.pe.pe.shape)},
                           strict=False)  # the positional table is rebuilt for the context, as the fine-tune loader does
torch.manual_seed(SEED)
untrained = SmrtEncoderSmallRF(d_model=config["d_model"], n_layers=config["n_layers"], n_head=config["n_head"], max_len=config["context"])

# the three representations: the centre latent of the top layer in eval mode (what every downstream head reads), and the kinetics input
representations = {"normalised kinetics window (64-d)": x[:, :, 1:3].reshape(len(x), -1)}
for name, encoder in (("untrained encoder (768-d)", untrained), ("pretrained encoder (768-d)", pretrained)):
    encoder.eval()
    with torch.no_grad():
        latents = torch.cat([encoder(torch.from_numpy(x[i:i + BATCH])) for i in range(0, len(x), BATCH)])  # [N, 8, d]
    representations[name] = latents[:, latents.shape[1] // 2, :].numpy()

# one PCA per representation; each component scored alone by its AUROC, max(a, 1 - a) because the sign of a component is arbitrary
points, components = [], []
for name in ORDER:
    pca = PCA(N_PC, random_state=SEED).fit(representations[name])
    p = pca.transform(representations[name])
    points.append(pl.DataFrame({"panel": name, "pc1": p[:len(keep), 0], "pc2": p[:len(keep), 1],
                                "class": np.where(y[:len(keep)] == 1, "methylated", "unmethylated")}))
    components.append(pl.DataFrame({"panel": name, "pc": np.arange(1, N_PC + 1), "variance": pca.explained_variance_ratio_,
                                    "auroc": [max(a, 1 - a) for a in (roc_auc_score(y, p[:, k]) for k in range(N_PC))]}))
df_points = pl.concat(points)  # the drawn rows on PC1 and PC2, per panel
df_pca = pl.concat(components).with_columns((pl.col("auroc") == pl.col("auroc").max().over("panel")).alias("best"))

pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)
print(df_pca)
print(df_points.group_by("panel", "class", maintain_order=True).agg(pl.len().alias("points"), pl.col("pc1").mean(), pl.col("pc2").mean()))

# ---- styling, cosmetic only
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # class colours, not series colours
SIDE = 230
LETTER = dict(anchor="start", fontWeight="bold", fontSize=13)
PANEL_SUB = dict(fontWeight="normal", subtitleFontSize=10, subtitleColor="#52514e")
AXIS = dict(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
LEGEND = dict(labelFontSize=10, symbolSize=60, symbolOpacity=1)

panels = []
for letter, name in zip("abc", ORDER):
    best = df_pca.filter((pl.col("panel") == name) & pl.col("best")).row(0, named=True)
    variance = df_pca.filter(pl.col("panel") == name).sort("pc")["variance"].to_list()
    pc1, pc2 = df_points.filter(pl.col("panel") == name)["pc1"], df_points.filter(pl.col("panel") == name)["pc2"]
    lo, hi = float(pc1.min()), float(pc1.max())
    x_dom = [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)]  # a margin, so a tick rarely falls on the edge of a panel
    lo, hi = float(pc2.min()), float(pc2.max())
    y_dom = [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)]
    panel = alt.Chart(df_points.filter(pl.col("panel") == name)).mark_circle(size=9, opacity=0.45).encode(
        alt.X("pc1:Q").scale(domain=x_dom, nice=False).title(f"PC1 ({variance[0]:.1%} of variance)"),
        alt.Y("pc2:Q").scale(domain=y_dom, nice=False).title(f"PC2 ({variance[1]:.1%} of variance)"),
        alt.Color("class:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None),
    ).properties(width=SIDE, height=SIDE, title=alt.TitleParams(name, subtitle=f"best of {N_PC} components: PC{best['pc']}, AUROC {best['auroc']:.3f}", **PANEL_SUB))
    panels.append(alt.hconcat(panel).properties(title=alt.TitleParams(letter, **LETTER)))  # a one-panel row carries the panel letter

chart = (
    alt.hconcat(*panels, spacing=24)
    .configure_axis(**AXIS)
    .configure_axisY(labelBound=True)  # a label that would stick out above a panel is dropped: it would shift that panel's title
    .configure_legend(**LEGEND)
    .configure_view(strokeWidth=0)
)
chart.save(str(Path(__file__).with_name("s7_readout_pca.svg")))
chart.save(str(Path(__file__).with_name("s7_readout_pca.png")), ppi=300)
