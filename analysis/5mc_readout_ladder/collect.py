"""Linear readout ladder on the fixed CpG store: val3 AUROC of a logistic head against the number of labelled windows,
for the ssl_58 and ssl_64 d768 encoders, the raw window and an untrained encoder. The question (2026-09-28): the ssl_64
readout spreads its class axis over several principal components (analysis/5mc_pca_raw_vs_readout_ssl64), so does a
linear head with few labels still find it, and how does it compare with the ssl_58 readout on the same rows?

Protocol, as analysis/5mc_forward_view_probe but on both views of cpg_*_v3 (the store is correct on both):
- rows: the fine-tune arms' label chunks (per class, rows [rep * n, rep * n + n // 2) of train shard_00000, so n
  labelled windows per chunk), replicates 5 / 5 / 3 / 1 at 1k / 5k / 10k / 100k;
- classifier: sklearn LogisticRegression, C selected on val2 AUROC (first 10k rows per class), endpoint = AUROC on
  the first 25k val3 rows per class; features z-scored with the training pool's mean and sd;
- representations: raw normalised window (kinetics + one-hot sequence, 192-d), the 768-d centre-latent readout (top
  layer, eval mode) of ssl_58 d768 (auto_best step 3.52M, as the arms), of ssl_64 d768 (interim: in-training val1
  probe best, step 3.9M, the run still going), and of the same architecture untrained (seed 0).
One normaliser (log1p + z-score) fit on the 50k-per-class training pool for every representation.

stats.json rows: representation, n_features, size, rep, n_train, C, selected, val2_auroc, val3_auroc. CPU, about
1 h (three passes of 170k windows through d768, then the fits). Then plot.py.

  OMP_NUM_THREADS=8 python analysis/5mc_readout_ladder/collect.py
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
CKPTS = {"ssl_58 d768 readout": ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt",
         "ssl_64 d768 readout": ROOT / "scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3900000.pt"}
LADDER = {1000: 5, 5000: 5, 10000: 3, 100000: 1}  # labelled windows -> replicates, as the fine-tune arms
POOL, VAL2, VAL3 = 50_000, 10_000, 25_000           # rows per class read from train / val2 / val3
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)               # extended below 1e-3, where the forward-view probe's selection sat
BATCH, SEED = 2048, 0


def rows(split, n):
    pos = np.load(POS / split / "shard_00000.npy", mmap_mode="r")[:n]
    neg = np.load(NEG / split / "shard_00000.npy", mmap_mode="r")[:n]
    return np.concatenate([pos, neg]).astype(np.float32), np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]


(x_tr, y_tr, i_tr), (x_v2, y_v2, _), (x_v3, y_v3, _) = rows("train", POOL), rows("val2", VAL2), rows("val3", VAL3)
log, active = np.log1p(x_tr[:, :, 1:3]), x_tr[:, :, 3] == 0
mean, sd = log[active].mean(0), log[active].std(0, ddof=1)  # the training pool's normaliser, as KineticsNorm on the labelled data
del log, active
for x in (x_tr, x_v2, x_v3):
    x[:, :, 1:3] = (np.log1p(x[:, :, 1:3]) - mean) / (sd + 1e-8)


def raw_window(x):
    return np.hstack([x[:, :, 1:3].reshape(len(x), -1), (x[:, :, 0, None] == np.arange(4)).reshape(len(x), -1)]).astype(np.float32)


def readout(encoder):
    encoder.eval()
    def embed(x):
        with torch.no_grad():
            return torch.cat([(c := encoder(torch.from_numpy(x[i:i + BATCH])))[:, c.shape[1] // 2, :] for i in range(0, len(x), BATCH)]).numpy()
    return embed


REPRESENTATIONS = {"raw window": raw_window}
for name, ckpt in CKPTS.items():
    REPRESENTATIONS[name] = readout(_load_encoder_from_ckpt(ckpt)[0])
config = torch.load(CKPTS["ssl_64 d768 readout"], map_location="cpu", weights_only=False)["config"]
torch.manual_seed(SEED)
REPRESENTATIONS["untrained d768 readout"] = readout(_build_encoder(config["smrt2vec"], _resolve_cnn_variant(config)))

out_rows = []
for name, represent in REPRESENTATIONS.items():
    t0 = time.time()
    Z_tr, Z_v2, Z_v3 = represent(x_tr), represent(x_v2), represent(x_v3)
    mu, sigma = Z_tr.mean(0), Z_tr.std(0) + 1e-8
    Z_tr, Z_v2, Z_v3 = (Z_tr - mu) / sigma, (Z_v2 - mu) / sigma, (Z_v3 - mu) / sigma
    print(f"{name}: {Z_tr.shape[1]} features, represented {len(Z_tr) + len(Z_v2) + len(Z_v3):,} windows in {time.time() - t0:.0f}s", flush=True)
    for n, reps in LADDER.items():
        for rep in range(reps):
            m = (i_tr >= rep * n) & (i_tr < rep * n + n // 2)  # the arms' chunk: n // 2 rows per class
            fits = []
            for C in C_GRID:
                clf = LogisticRegression(C=C, max_iter=2000).fit(Z_tr[m], y_tr[m])
                fits.append({"representation": name, "n_features": int(Z_tr.shape[1]), "size": n, "rep": rep, "n_train": int(m.sum()), "C": C,
                             "val2_auroc": roc_auc_score(y_v2, clf.decision_function(Z_v2)), "val3_auroc": roc_auc_score(y_v3, clf.decision_function(Z_v3))})
            best = max(fits, key=lambda f: f["val2_auroc"])
            out_rows += [{**f, "selected": f is best} for f in fits]
            print(f"  n={n:>7,} rep={rep} C={best['C']:<6} val2 {best['val2_auroc']:.4f} val3 {best['val3_auroc']:.4f}", flush=True)
    stats = {"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT)), "ckpts": {k: str(v.relative_to(ROOT)) for k, v in CKPTS.items()}},
             "rows_used": f"both views; train: first {POOL:,} per class (chunks [rep * n, rep * n + n // 2) per class), val2: first {VAL2:,}, val3: first {VAL3:,}",
             "normaliser": {"fit_on": f"first {POOL:,} train rows per class", "log1p_mean": mean.tolist(), "log1p_sd": sd.tolist()},
             "c_grid": list(C_GRID), "selection": "C with the highest val2 AUROC per (representation, size, rep)", "rows": out_rows}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
