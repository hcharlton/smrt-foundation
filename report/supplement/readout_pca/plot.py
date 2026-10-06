"""Supplement Fig S7: principal components of the kinetics window and of the encoder's readout, 5mC windows.

The same 1,500 windows per class in every panel, drawn on the first two principal components of
(a) the normalised kinetics window: 32 IPD and 32 PW values, log1p + z-score, the encoder's kinetics input,
(b) the readout of the d768 encoder untrained (seed 0): the control for any 768-d embedding of the window,
(c) the readout of the pretrained d768 encoder: the centre latent of the top layer in eval mode, what every
    downstream head reads.

No label enters a PCA; the labels only colour the points and score the components afterwards. Axis titles carry
the variance a component explains. The second title line carries the best of the first 10 components used alone
as a score: its AUROC, taken as max(a, 1 - a) because the sign of a component is arbitrary.

Rows: 200,000 seeded random rows per class of the first train shard of the CpG store; the kinetics are log1p +
z-scored on that sample, as a fine-tune run fits its normaliser on the labelled windows at hand. 10,000 windows
per class go through the encoder and into each PCA; 1,500 per class are drawn. The seed and the order of the
random draws are those of analysis/5mc_pca_raw_vs_readout, so the rows and the untrained weights are the same.
Everything is computed here; the script writes the figure and nothing else. CPU, about 2 min, about 4 GB.

  python report/supplement/readout_pca/plot.py
"""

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

OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap/train/shard_00000.npy"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt"  # the selected d768 checkpoint
N_FIT, N_POINTS, N_PC, SEED = 200_000, 1_500, 10, 0
N_EMBED, BATCH = 10_000, 2048
CLASSES = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # class colours, not series colours
SIDE = 230

# ---------------------------------------------------------------- data
rng = np.random.default_rng(SEED)


def sample(path):
    shard = np.load(path)  # whole shard, sequential read
    return shard[np.sort(rng.choice(len(shard), N_FIT, replace=False))].astype(np.float32)


x = np.concatenate([sample(POS), sample(NEG)])  # [2 * N_FIT, 32, 4]: token, IPD, PW, padding flag
y = np.r_[np.ones(N_FIT), np.zeros(N_FIT)]
log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
x[:, :, 1:3] = (log - log[active].mean(0)) / log[active].std(0, ddof=1)
keep = rng.permutation(np.r_[rng.choice(N_FIT, N_POINTS, replace=False), N_FIT + rng.choice(N_FIT, N_POINTS, replace=False)])
extra = [offset + rng.choice(np.setdiff1d(np.arange(N_FIT), keep[(keep >= offset) & (keep < offset + N_FIT)] - offset), N_EMBED - N_POINTS, replace=False)
         for offset in (0, N_FIT)]
rows = np.r_[keep, extra[0], extra[1]]  # the drawn points first (shuffled over the classes), then the extra rows
x, y = x[rows], y[rows]
del log, active

checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
config = checkpoint["config"]["smrt2vec"]
assert checkpoint["config"].get("cnn_variant", config.get("cnn_variant", "small_rf")) == "small_rf"


def build_encoder():
    return SmrtEncoderSmallRF(d_model=config["d_model"], n_layers=config["n_layers"], n_head=config["n_head"], max_len=config["context"])


pretrained = build_encoder()
pretrained.load_state_dict({k: v for k, v in checkpoint["encoder_state_dict"].items() if not (k == "pe.pe" and v.shape != pretrained.pe.pe.shape)},
                           strict=False)  # the positional table is rebuilt for the context, as the fine-tune loader does
torch.manual_seed(SEED)
untrained = build_encoder()


def readout(encoder):
    encoder.eval()
    with torch.no_grad():
        c = torch.cat([encoder(torch.from_numpy(x[i:i + BATCH])) for i in range(0, len(x), BATCH)])  # [N, 8, d]
    return c[:, c.shape[1] // 2, :].numpy()  # the centre latent


def pca_summary(name, z):
    """PCA(N_PC) of z: variance shares, the AUROC of each component as a score, the drawn points on PC1 and PC2."""
    pca = PCA(N_PC, random_state=SEED).fit(z)
    p = pca.transform(z)
    auroc = [max(a, 1 - a) for a in (roc_auc_score(y, p[:, k]) for k in range(N_PC))]
    print(f"{name}: variance {[round(float(v), 3) for v in pca.explained_variance_ratio_]}; AUROC {[round(a, 4) for a in auroc]}")
    points = pl.DataFrame({"pc1": p[:len(keep), 0], "pc2": p[:len(keep), 1], "class": np.where(y[:len(keep)] == 1, "methylated", "unmethylated")})
    return {"variance": pca.explained_variance_ratio_, "auroc": auroc, "points": points}


summaries = {"pretrained encoder (768-d)": pca_summary("pretrained", readout(pretrained)),
             "untrained encoder (768-d)": pca_summary("untrained", readout(untrained)),
             "normalised kinetics window (64-d)": pca_summary("kinetics", x[:, :, 1:3].reshape(len(x), -1))}

# ---------------------------------------------------------------- panels
letter = lambda s: alt.TitleParams(s, anchor="start", fontWeight="bold", fontSize=13)


def padded(values):
    """The range of the drawn points with a margin, so a tick rarely falls on the edge of a panel."""
    lo, hi = float(values.min()), float(values.max())
    return [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)]


def panel(name):
    s = summaries[name]
    best = int(np.argmax(s["auroc"]))
    title = alt.TitleParams(name, subtitle=f"best of {N_PC} components: PC{best + 1}, AUROC {s['auroc'][best]:.3f}",
                            fontWeight="normal", subtitleFontSize=10, subtitleColor="#52514e")
    return alt.Chart(s["points"]).mark_circle(size=9, opacity=0.45).encode(
        alt.X("pc1:Q").scale(domain=padded(s["points"]["pc1"]), nice=False).title(f"PC1 ({s['variance'][0]:.1%} of variance)"),
        alt.Y("pc2:Q").scale(domain=padded(s["points"]["pc2"]), nice=False).title(f"PC2 ({s['variance'][1]:.1%} of variance)"),
        alt.Color("class:N").scale(domain=list(CLASSES), range=list(CLASSES.values())).title(None)).properties(width=SIDE, height=SIDE, title=title)


# a one-panel row carries the panel letter, as in the other figures
order = ["normalised kinetics window (64-d)", "untrained encoder (768-d)", "pretrained encoder (768-d)"]
chart = (
    alt.hconcat(*[alt.hconcat(panel(name)).properties(title=letter(l)) for l, name in zip("abc", order)], spacing=24)
    .configure_axis(labelFontSize=10, titleFontSize=11, gridColor="#ececec", domainColor="#52514e")
    .configure_axisY(labelBound=True)  # a label that would stick out above a panel is dropped: it would shift that panel's title
    .configure_legend(labelFontSize=10, symbolSize=60, symbolOpacity=1)
    .configure_view(strokeWidth=0)
)
chart.save(str(OUT / "s7_readout_pca.svg"))
chart.save(str(OUT / "s7_readout_pca.png"), ppi=300)
print(f"wrote {OUT}/s7_readout_pca.svg/.png")
