"""On correctly built rows only, does the pretrained readout still beat the raw window under the same linear classifier?

One question, raised by docs/indexing_bug_v3.md: the reverse-view CpG rows have mirrored kinetics (defect A), which
handicaps a pooled linear model and is out of distribution for the pretrained encoder. A logistic model trained on
the forward view alone is far stronger than the pooled one (analysis/5mc_raw_logistic, rows_view_specific), so the
fair test of "is the representation worth anything" is on the forward view, with everything else held equal:

- rows: the forward-view rows (even shard rows) of the fine-tune arms' label chunks (offset rep x n, first n // 2 rows
  per class, so n // 2 forward rows per chunk), replicates 5 / 5 / 3 / 1 at 1k / 5k / 10k / 100k;
- classifier: sklearn LogisticRegression on every representation, C selected on val2 AUROC (forward rows of the
  first 40k val2 rows per class), endpoint = AUROC on the forward rows of the first 50k val3 rows per class (a subset
  of the rows the network dumps cover, so networks can be re-scored on exactly these rows);
- representations: the raw normalised window (kinetics + one-hot sequence, 192-d), the centre-latent readout of
  ssl_58 d768 (auto_best, as the arms; 768-d), and the same encoder at random init (seed 0) as the control.

One deviation from the arms, applied to all three representations alike: a single normaliser (log1p + z-score) fit on
the 100k chunk instead of one per chunk, because every chunk-specific normaliser would need its own pass of all
validation rows through the encoder on CPU.

stats.json rows: representation, n_features, size, rep, n_train, C, selected, val2_auroc, val3_auroc. CPU, about
10 to 20 min (three passes of about 120k windows through d768).

  OMP_NUM_THREADS=8 python analysis/5mc_forward_view_probe/collect.py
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
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v2.memmap"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap"
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt"
LADDER = {1000: 5, 5000: 5, 10000: 3, 100000: 1}  # train size -> replicates, as the fine-tune arms
POOL, VAL2, VAL3 = 50_000, 40_000, 50_000           # rows per class read from train / val2 / val3 (both views)
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
BATCH, SEED = 2048, 0


def forward_rows(split, n):
    """Forward-view (even) rows among the first n rows per class: windows, labels, per-class row index."""
    idx = np.arange(0, n, 2)
    pos = np.load(POS / split / "shard_00000.npy", mmap_mode="r")[:n][idx]
    neg = np.load(NEG / split / "shard_00000.npy", mmap_mode="r")[:n][idx]
    return np.concatenate([pos, neg]).astype(np.float32), np.r_[np.ones(len(idx)), np.zeros(len(idx))], np.r_[idx, idx]


(x_tr, y_tr, i_tr), (x_v2, y_v2, _), (x_v3, y_v3, _) = forward_rows("train", POOL), forward_rows("val2", VAL2), forward_rows("val3", VAL3)
whole = np.concatenate([np.load(POS / "train/shard_00000.npy", mmap_mode="r")[:POOL], np.load(NEG / "train/shard_00000.npy", mmap_mode="r")[:POOL]]).astype(np.float32)
log, active = np.log1p(whole[:, :, 1:3]), whole[:, :, 3] == 0
mean, sd = log[active].mean(0), log[active].std(0, ddof=1)  # the 100k chunk's normaliser (both views, as KineticsNorm)
del whole, log, active
for x in (x_tr, x_v2, x_v3):
    x[:, :, 1:3] = (np.log1p(x[:, :, 1:3]) - mean) / (sd + 1e-8)


def raw_window(x):
    return np.hstack([x[:, :, 1:3].reshape(len(x), -1), (x[:, :, 0, None] == np.arange(4)).reshape(len(x), -1)]).astype(np.float32)


def readout(encoder):
    def embed(x):
        with torch.no_grad():
            return torch.cat([(c := encoder(torch.from_numpy(x[i:i + BATCH])))[:, c.shape[1] // 2, :] for i in range(0, len(x), BATCH)]).numpy()
    encoder.eval()
    return embed


pretrained, _ = _load_encoder_from_ckpt(CKPT)
config = torch.load(CKPT, map_location="cpu", weights_only=False)["config"]
torch.manual_seed(SEED)
REPRESENTATIONS = {"raw window": raw_window, "pretrained readout": readout(pretrained),
                   "random-init readout": readout(_build_encoder(config["smrt2vec"], _resolve_cnn_variant(config)))}

rows = []
for name, represent in REPRESENTATIONS.items():
    t0 = time.time()
    Z_tr, Z_v2, Z_v3 = represent(x_tr), represent(x_v2), represent(x_v3)
    mu, sigma = Z_tr.mean(0), Z_tr.std(0) + 1e-8  # feature scaling for the solver, from the training pool only
    Z_tr, Z_v2, Z_v3 = (Z_tr - mu) / sigma, (Z_v2 - mu) / sigma, (Z_v3 - mu) / sigma
    print(f"{name}: {Z_tr.shape[1]} features, represented {len(Z_tr) + len(Z_v2) + len(Z_v3):,} windows in {time.time() - t0:.0f}s", flush=True)
    for n, reps in LADDER.items():
        for rep in range(reps):
            m = (i_tr >= rep * n) & (i_tr < rep * n + n // 2)  # forward rows of the arms' chunk
            fits = []
            for C in C_GRID:
                clf = LogisticRegression(C=C, max_iter=2000).fit(Z_tr[m], y_tr[m])
                fits.append({"representation": name, "n_features": int(Z_tr.shape[1]), "size": n, "rep": rep, "n_train": int(m.sum()), "C": C,
                             "val2_auroc": roc_auc_score(y_v2, clf.decision_function(Z_v2)), "val3_auroc": roc_auc_score(y_v3, clf.decision_function(Z_v3))})
            best = max(fits, key=lambda f: f["val2_auroc"])
            rows += [{**f, "selected": f is best} for f in fits]
            print(f"  n={n:>7,} rep={rep} ({int(m.sum()):>6,} forward rows) C={best['C']:<6} val3 {best['val3_auroc']:.4f}", flush=True)
    stats = {"sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT)), "ckpt": str(CKPT.relative_to(ROOT))},
             "rows_used": "forward view = even shard rows; train: first 50k per class, val2: first 40k, val3: first 50k (both views counted)",
             "normaliser": {"fit_on": "first 50k train rows per class, both views", "log1p_mean": mean.tolist(), "log1p_sd": sd.tolist()},
             "c_grid": list(C_GRID), "selection": "C with the highest val2 AUROC per (representation, size, rep)", "rows": rows}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
