"""Where in the encoder is 5mC most linearly readable: val3 AUROC of a logistic head on every (layer, latent position)
of the d768 encoders, at 10k labelled windows. Every downstream head reads the centre latent (index 4 of 8) of the
top block; the autoencoder objective specialises the top block toward the decoder, and the ssl_64 readout spreads its
class axis (analysis/5mc_pca_raw_vs_readout_ssl64), so the choice of layer and position is measured rather than assumed.

Protocol as analysis/5mc_readout_ladder at one rung: the arms' 10k chunk (rep 0: rows [0, 5000) per class of train
shard_00000, both views), C selected on val2 AUROC (first 10k rows per class), endpoint = AUROC on the first 25k val3
rows per class, features z-scored with the chunk's mean and sd. Layers: the CNN stem with positional encoding (index
0, the transformer's input) and blocks 1 to 8, all eight latent positions each (the CpG sits at bases 15 and 16, in
latents 3 and 4). Encoders: ssl_58 d768 (auto_best 3.52M), ssl_64 d768 (interim 3.9M), untrained (seed 0). The
activations of one pass are kept in float16 (about 9 GB for the 80k windows).

stats.json rows: encoder, layer, position, C, selected, val2_auroc, val3_auroc. CPU, about 1.5 h. Then plot.py.

  OMP_NUM_THREADS=8 python analysis/5mc_readout_layer_sweep/collect.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scripts.ft_eval import _build_encoder, _load_encoder_from_ckpt, _resolve_cnn_variant

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v3.memmap"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap"
CKPTS = {"ssl_58 d768": ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt",
         "ssl_64 d768": ROOT / "scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3900000.pt"}
N_TRAIN, VAL2, VAL3 = 5_000, 10_000, 25_000  # rows per class: the arms' 10k chunk (rep 0), val2 for C, val3 endpoint
C_GRID = (1e-4, 1e-3, 1e-2)  # the values the ladder selected for every representation; 0.1 and 1 were never chosen and are the slow fits
BATCH, SEED = 1024, 0


def rows(split, n):
    pos = np.load(POS / split / "shard_00000.npy", mmap_mode="r")[:n]
    neg = np.load(NEG / split / "shard_00000.npy", mmap_mode="r")[:n]
    return np.concatenate([pos, neg]).astype(np.float32), np.r_[np.ones(n), np.zeros(n)]


(x_tr, y_tr), (x_v2, y_v2), (x_v3, y_v3) = rows("train", N_TRAIN), rows("val2", VAL2), rows("val3", VAL3)
log, active = np.log1p(x_tr[:, :, 1:3]), x_tr[:, :, 3] == 0
mean, sd = log[active].mean(0), log[active].std(0, ddof=1)
del log, active
for x in (x_tr, x_v2, x_v3):
    x[:, :, 1:3] = (np.log1p(x[:, :, 1:3]) - mean) / (sd + 1e-8)


def all_layers(encoder, x):
    """[N, 1 + n_blocks, 8, d] float16: the transformer input (stem + PE) and every block's output, all positions."""
    encoder.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            xb = torch.from_numpy(x[i:i + BATCH])
            z, z_pad, _ = encoder.get_latents(xb)
            c = encoder.add_pe(z)
            layers = [c]
            for block in encoder.blocks:
                c = block(c, z_pad)
                layers.append(c)
            outs.append(torch.stack(layers, 1).half())
    return torch.cat(outs).numpy()


encoders = {name: _load_encoder_from_ckpt(ckpt)[0] for name, ckpt in CKPTS.items()}
config = torch.load(CKPTS["ssl_64 d768"], map_location="cpu", weights_only=False)["config"]
torch.manual_seed(SEED)
encoders["untrained d768"] = _build_encoder(config["smrt2vec"], _resolve_cnn_variant(config))

out_rows = []
for name, encoder in encoders.items():
    t0 = time.time()
    A_tr, A_v2, A_v3 = all_layers(encoder, x_tr), all_layers(encoder, x_v2), all_layers(encoder, x_v3)
    n_layers, n_pos = A_tr.shape[1], A_tr.shape[2]
    print(f"{name}: activations {n_layers} layers x {n_pos} positions x {A_tr.shape[3]} in {time.time() - t0:.0f}s", flush=True)
    for layer in range(n_layers):
        for pos in range(n_pos):
            Z_tr, Z_v2, Z_v3 = (A[:, layer, pos, :].astype(np.float32) for A in (A_tr, A_v2, A_v3))
            mu, sigma = Z_tr.mean(0), Z_tr.std(0) + 1e-8
            Z_tr, Z_v2, Z_v3 = (Z_tr - mu) / sigma, (Z_v2 - mu) / sigma, (Z_v3 - mu) / sigma
            fits = []
            for C in C_GRID:
                clf = LogisticRegression(C=C, max_iter=2000).fit(Z_tr, y_tr)
                fits.append({"encoder": name, "layer": layer, "position": pos, "C": C,
                             "val2_auroc": roc_auc_score(y_v2, clf.decision_function(Z_v2)), "val3_auroc": roc_auc_score(y_v3, clf.decision_function(Z_v3))})
            best = max(fits, key=lambda f: f["val2_auroc"])
            out_rows += [{**f, "selected": f is best} for f in fits]
        line = "  ".join(f"{r['val3_auroc']:.3f}" for r in out_rows if r["encoder"] == name and r["layer"] == layer and r["selected"])
        print(f"  layer {layer}: val3 by position  {line}", flush=True)
    del A_tr, A_v2, A_v3
    stats = {"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT)), "ckpts": {k: str(v.relative_to(ROOT)) for k, v in CKPTS.items()}},
             "rows_used": f"both views; train rows [0, {N_TRAIN:,}) per class (the arms' 10k chunk, rep 0), val2 first {VAL2:,}, val3 first {VAL3:,}",
             "layers": "0 = CNN stem + positional encoding (transformer input), 1..8 = block outputs", "centre_position": n_pos // 2,
             "c_grid": list(C_GRID), "selection": "C with the highest val2 AUROC per (encoder, layer, position)", "rows": out_rows}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
