"""Principal components of the raw kinetics window against the pretrained readout, on the fixed CpG store, with the
AUROC of each component as an unsupervised 5mC score. One figure, three panels on the same windows: the raw window,
the encoder's readout, and the same architecture untrained (the control for "any 768-d embedding"). No label enters
a PCA; the labels only score the components afterwards.

Reading it. Each panel is PC1 against PC2 of 1,500 windows per class. The axis titles carry the variance a component
explains and its AUROC when used alone as a score (max of a and 1 - a, since a PC's sign is arbitrary); the panel
title carries the best of the first N_PC components and that component's AUROC on the forward-view rows and on the
reverse-view rows separately (the writer emits each site as an even forward-view row and an odd reverse-view row, so
equal values mean the class axis is the same on both views). What "pretraining learned something" looks like: the
readout's best component well above the raw window's and the untrained encoder's. On the v2 store the readout's PC1
was the strand view (analysis/5mc_latent_pca); on the v3 store it is the class axis.

Same rows as analysis/5mc_window_pca and analysis/5mc_latent_pca_v3 by construction: the seeded rng calls in the same
order give the same 200,000 sampled rows per class from shard_00000 and the same 1,500 drawn points; 10,000 rows per
class go through the encoder (the drawn points plus seeded extra rows). Kinetics log1p + z-scored on the sample, as
the fine-tune arms fit KineticsNorm on the labelled data at hand; the raw window is the 64 kinetics values (32 IPD,
32 PW), the readout the 768-d centre latent of the top layer in eval mode, what every downstream head reads.

A copy of analysis/5mc_pca_raw_vs_readout/plot.py (2026-09-28) with CKPT and TAG changed, so the ssl_64 figure sits
beside the ssl_58 one on the same seeded rows and drawn points. The checkpoint is interim: the in-training val1 probe
best of the still-running d768 job (step 3,900,000; the probe has been on a plateau since 2.5M); point CKPT at the
auto_best milestone once the reprobe exists and rerun. CPU, about 2 min, about 4 GB.

  OMP_NUM_THREADS=8 python analysis/5mc_pca_raw_vs_readout_ssl64/plot.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from scripts.ft_eval import _build_encoder, _load_encoder_from_ckpt, _resolve_cnn_variant

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap/train/shard_00000.npy"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"
CKPT = ROOT / "scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3900000.pt"  # interim: in-training val1 probe best; replace with auto_best once the reprobe exists
TAG, ENCODER_NAME = "ssl64_d768", "ssl_64 d768 (pretrained on the corrected corpus)"
N_FIT, N_POINTS, N_PC, SEED = 200_000, 1_500, 10, 0  # as analysis/5mc_window_pca and 5mc_latent_pca
N_EMBED, BATCH = 10_000, 2048
CLASS_COLOUR = {"methylated": "#e34948", "unmethylated": "#8a8984"}  # as report/slides/5_3_pca and 5_4_pca_readout

rng = np.random.default_rng(SEED)


def sample(path):
    shard = np.load(path)  # whole shard, sequential read
    idx = np.sort(rng.choice(len(shard), N_FIT, replace=False))
    return shard[idx].astype(np.float32), idx % 2  # rows alternate per site: even = forward view, odd = reverse view


(x_pos, view_pos), (x_neg, view_neg) = sample(POS), sample(NEG)
x, view = np.concatenate([x_pos, x_neg]), np.r_[view_pos, view_neg]  # [2 * N_FIT, 32, 4]: token, ipd, pw, pad
del x_pos, x_neg
y = np.r_[np.ones(N_FIT), np.zeros(N_FIT)]
log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
x[:, :, 1:3] = (log - log[active].mean(0)) / log[active].std(0, ddof=1)
keep = rng.permutation(np.r_[rng.choice(N_FIT, N_POINTS, replace=False), N_FIT + rng.choice(N_FIT, N_POINTS, replace=False)])
extra = [offset + rng.choice(np.setdiff1d(np.arange(N_FIT), keep[(keep >= offset) & (keep < offset + N_FIT)] - offset), N_EMBED - N_POINTS, replace=False)
         for offset in (0, N_FIT)]
rows = np.r_[keep, extra[0], extra[1]]  # the drawn points first, then the extra rows
x, y, view = x[rows], y[rows], view[rows]
del log, active


def pca_summary(z):
    """PCA(N_PC) of z; per-PC AUROC as a score (sign-free), overall and by view; the drawn points' PC1 and PC2."""
    pcs = PCA(N_PC, random_state=SEED).fit(z)
    p = pcs.transform(z)
    auroc = [max(a, 1 - a) for a in (roc_auc_score(y, p[:, k]) for k in range(N_PC))]
    by_view = {name: [max(a, 1 - a) for a in (roc_auc_score(y[view == v], p[view == v, k]) for k in range(N_PC))] for name, v in (("forward", 0), ("reverse", 1))}
    return {"n_features": int(z.shape[1]), "explained_variance_ratio": [float(v) for v in pcs.explained_variance_ratio_], "pc_auroc": auroc,
            "pc_auroc_by_view": by_view, "pc_view_corr": [float(np.corrcoef(p[:, k], view)[0, 1]) for k in range(N_PC)],
            "points": {"pc1": p[:len(keep), 0].round(3).tolist(), "pc2": p[:len(keep), 1].round(3).tolist()}}


def readout(encoder):
    encoder.eval()
    with torch.no_grad():
        c = torch.cat([encoder(torch.from_numpy(x[i:i + BATCH])) for i in range(0, len(x), BATCH)])  # [N, 8, d]
    return c[:, c.shape[1] // 2, :].numpy()  # the centre latent, what every downstream head reads


pretrained, _ = _load_encoder_from_ckpt(CKPT)
config = torch.load(CKPT, map_location="cpu", weights_only=False)["config"]
torch.manual_seed(SEED)
untrained = _build_encoder(config["smrt2vec"], _resolve_cnn_variant(config))
panels = {"raw kinetics window (64-d)": pca_summary(x[:, :, 1:3].reshape(len(x), -1)),
          f"readout of {ENCODER_NAME} (768-d)": pca_summary(readout(pretrained)),
          "same architecture untrained, seed 0 (768-d)": pca_summary(readout(untrained))}
labels = np.where(y[:len(keep)] == 1, "methylated", "unmethylated")

fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
for ax, (name, s) in zip(axes, panels.items()):
    best = int(np.argmax(s["pc_auroc"]))
    for cls, colour in CLASS_COLOUR.items():
        m = labels == cls
        ax.scatter(np.array(s["points"]["pc1"])[m], np.array(s["points"]["pc2"])[m], s=7, alpha=0.45, color=colour, linewidths=0, label=cls)
    ax.set_xlabel(f"PC1 ({s['explained_variance_ratio'][0]:.1%} of variance, AUROC {s['pc_auroc'][0]:.3f})")
    ax.set_ylabel(f"PC2 ({s['explained_variance_ratio'][1]:.1%}, AUROC {s['pc_auroc'][1]:.3f})")
    ax.set_title(f"{name}\nbest of {N_PC} components: PC{best + 1}, AUROC {s['pc_auroc'][best]:.3f}\n"
                 f"that component by view: forward {s['pc_auroc_by_view']['forward'][best]:.3f}, reverse {s['pc_auroc_by_view']['reverse'][best]:.3f}", fontsize=9.5, loc="left")
    ax.grid(color="#ececec"); ax.spines[["top", "right"]].set_visible(False); ax.set_facecolor("white")
    print(f"{name}: best PC{best + 1} AUROC {s['pc_auroc'][best]:.4f} (forward {s['pc_auroc_by_view']['forward'][best]:.4f}, reverse {s['pc_auroc_by_view']['reverse'][best]:.4f}); "
          f"PC1 corr with view {s['pc_view_corr'][0]:+.2f}")
axes[0].legend(frameon=False, fontsize=9, markerscale=3)
fig.suptitle(f"Unsupervised class structure on the fixed CpG store (cpg_v3): {N_POINTS} windows per class, no label in any PCA", fontsize=11, x=0.01, ha="left")
fig.savefig(OUT / f"pca_raw_vs_readout_{TAG}.png", dpi=200); fig.savefig(OUT / f"pca_raw_vs_readout_{TAG}.svg")
(OUT / f"stats_{TAG}.json").write_text(json.dumps({"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT)), "ckpt": str(CKPT.relative_to(ROOT))},
                                                   "encoder": ENCODER_NAME, "seed": SEED, "n_embed_per_class": N_EMBED, "points_label": labels.tolist(),
                                                   "points_view": ["forward" if v == 0 else "reverse" for v in view[:len(keep)]], "panels": panels}))
print(f"wrote {OUT}/pca_raw_vs_readout_{TAG}.png/.svg and stats_{TAG}.json")
