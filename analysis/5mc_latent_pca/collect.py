"""PCA of the pretrained d768 readout on the windows of analysis/5mc_window_pca: class structure without labels?

One question: the raw kinetics window has no class structure along its main axes (best of 10 PCs 0.575).
Does the pretrained encoder's readout, which has never seen a 5mC label, have it? Source for the talk figure
report/slides/5_4_pca_readout, shown right after 5_3_pca.

Same data by construction: the same seeded rng calls in the same order as analysis/5mc_window_pca/collect.py
give the same 200,000 sampled rows per class and the same 1,500 drawn points per class (asserted against that
folder's stats.json). 10,000 rows per class are embedded: the drawn points plus 8,500 more seeded rows of the
same sample (about 45 s per encoder on 8 cores; 400k is not needed for a PCA). The encoder receives the same
normalised kinetics as the raw PCA (log1p + z-score fit on the 400k sample, as the fine-tune arms fit
KineticsNorm on the labelled data at hand) plus the sequence tokens, which the raw PCA did not use. The
raw-window PCA is refit on the same 20,000 rows so the comparison is like for like.

Readout = the centre latent of the top layer, c[:, T // 2, :] (index 4 of 8), encoder in eval mode: the
768-d vector every downstream head reads, and what the slide draws. Two robustness axes are recorded, not drawn:
pooling (centre latent / mean of the 8 latents / all 8 concatenated) and encoder (ssl_58 d768 at the auto_best
checkpoint the fine-tune arms start from / the same architecture at random init, seed 0). PCA(10), AUROC of
each PC used alone as max(a, 1 - a).

stats.json: raw_window_same_rows, and per encoder and pooling the explained variance ratios and per-PC AUROC,
overall and by strand view (shard rows alternate per site: even = forward view, odd = reverse view), and each
PC's correlation with the view; scatter points (with their view) for the centre latent only. The by-view numbers
exist because PC1 of the pretrained readout turned out to BE the view (analysis/strand_view_alignment). CPU, about 2 min, about 4 GB.

  OMP_NUM_THREADS=8 python analysis/5mc_latent_pca/collect.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from scripts.ft_eval import _build_encoder, _load_encoder_from_ckpt, _resolve_cnn_variant

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v2.memmap/train/shard_00000.npy"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap/train/shard_00000.npy"
RAW = json.loads((ROOT / "analysis/5mc_window_pca/stats.json").read_text())
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt"  # auto_best, as the fine-tune arms
N_FIT, N_POINTS, N_PC, SEED = 200_000, 1_500, 10, 0  # as analysis/5mc_window_pca
N_EMBED, BATCH = 10_000, 2048                        # rows per class through the encoder

rng = np.random.default_rng(SEED)


def sample(path):
    shard = np.load(path)  # whole shard, sequential read
    idx = np.sort(rng.choice(len(shard), N_FIT, replace=False))
    return shard[idx].astype(np.float32), idx % 2  # shard rows alternate per site: even = forward view, odd = reverse view


(x_pos, view_pos), (x_neg, view_neg) = sample(POS), sample(NEG)
x, view = np.concatenate([x_pos, x_neg]), np.r_[view_pos, view_neg]  # x [2 * N_FIT, 32, 4]: token, ipd, pw, pad
del x_pos, x_neg
y = np.r_[np.ones(N_FIT), np.zeros(N_FIT)]
log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
x[:, :, 1:3] = (log - log[active].mean(0)) / log[active].std(0, ddof=1)  # the raw PCA's features, now the encoder's kinetics channels
keep = rng.permutation(np.r_[rng.choice(N_FIT, N_POINTS, replace=False), N_FIT + rng.choice(N_FIT, N_POINTS, replace=False)])
labels = ["methylated" if v else "unmethylated" for v in y[keep]]
assert labels == RAW["points"]["label"] and float(1 - active.mean()) == RAW["padded_share"], "not the rows / points of analysis/5mc_window_pca"

# rows to embed: the drawn points first (in drawn order), then seeded extra rows of the same sample, per class
extra = [offset + rng.choice(np.setdiff1d(np.arange(N_FIT), keep[(keep >= offset) & (keep < offset + N_FIT)] - offset), N_EMBED - N_POINTS, replace=False)
         for offset in (0, N_FIT)]
rows = np.r_[keep, extra[0], extra[1]]
x, y, view = x[rows], y[rows], view[rows]
VIEWS = {"forward": 0, "reverse": 1}
del log, active


def pca_summary(z, points=False):
    pca = PCA(N_PC, random_state=SEED).fit(z)
    pcs = pca.transform(z)
    auroc = [roc_auc_score(y, pcs[:, k]) for k in range(N_PC)]
    by_view = {name: [roc_auc_score(y[view == v], pcs[view == v, k]) for k in range(N_PC)] for name, v in VIEWS.items()}
    out = {"n_features": int(z.shape[1]), "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
           "pc_auroc": [max(a, 1 - a) for a in auroc],
           "pc_auroc_by_view": {name: [max(a, 1 - a) for a in vals] for name, vals in by_view.items()},
           "pc_view_corr": [float(np.corrcoef(pcs[:, k], view)[0, 1]) for k in range(N_PC)]}
    if points:  # the first len(keep) rows are the drawn points
        out["points"] = {"pc1": [round(float(v), 3) for v in pcs[:len(keep), 0]], "pc2": [round(float(v), 3) for v in pcs[:len(keep), 1]], "label": labels,
                         "view": ["forward" if v == 0 else "reverse" for v in view[:len(keep)]]}
    return out


def latents(encoder):
    encoder.eval()
    with torch.no_grad():
        return torch.cat([encoder(torch.from_numpy(x[i:i + BATCH])) for i in range(0, len(x), BATCH)]).numpy()  # [N, 8, 768]


pretrained, _ = _load_encoder_from_ckpt(CKPT)
config = torch.load(CKPT, map_location="cpu", weights_only=False)["config"]
torch.manual_seed(SEED)
encoders = {"ssl_58_best": pretrained, "random": _build_encoder(config["smrt2vec"], _resolve_cnn_variant(config))}

stats = {"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT)), "ckpt": str(CKPT.relative_to(ROOT))},
         "same_sample_and_points_as": "analysis/5mc_window_pca/stats.json (asserted)", "seed": SEED, "n_embed_per_class": N_EMBED,
         "readout": "centre latent of the top layer, c[:, T // 2, :] (index 4 of 8), encoder.eval()",
         "raw_window_same_rows": pca_summary(x[:, :, 1:3].reshape(len(x), -1)), "encoders": {}}
print("raw window, same rows: best PC AUROC", round(max(stats["raw_window_same_rows"]["pc_auroc"]), 4))
for name, encoder in encoders.items():
    c = latents(encoder)
    poolings = {"centre": c[:, c.shape[1] // 2, :], "mean": c.mean(1), "concat": c.reshape(len(c), -1)}
    stats["encoders"][name] = {p: pca_summary(z, points=(p == "centre")) for p, z in poolings.items()}
    for p, s in stats["encoders"][name].items():
        best = int(np.argmax(s["pc_auroc"]))
        print(f"{name:12s} {p:7s} ({s['n_features']:>4d}-d): PC1 {s['explained_variance_ratio'][0]:.3f} var, AUROC {s['pc_auroc'][0]:.4f}, corr with view {s['pc_view_corr'][0]:+.2f}; "
              f"best PC{best + 1} {s['pc_auroc'][best]:.4f} (forward view {s['pc_auroc_by_view']['forward'][best]:.4f}, reverse view {s['pc_auroc_by_view']['reverse'][best]:.4f})", flush=True)
(OUT / "stats.json").write_text(json.dumps(stats))  # compact, as analysis/5mc_window_pca
print(f"wrote {OUT}/stats.json")
