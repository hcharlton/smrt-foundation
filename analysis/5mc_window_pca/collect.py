"""PCA of the raw 5mC window: is there class structure in the kinetics before any model?

One question: do methylated and unmethylated CpG windows separate along the main axes of variation of the
32-base kinetics window? Source for the talk figure report/slides/5_3_pca. 200,000 seeded random rows per
class from train shard_00000 (about 24k molecules per class; the first rows of a shard come from a handful
of molecules, so rows are drawn at random, not taken from the top). Features = 32 x (IPD, PW) = 64, log1p +
per-channel z-score fit on the sample over non-padded positions. PCA(10). Each shard is read whole and
sampled in memory: sequential reads are fast on faststorage, random reads into a memmap are not.

stats.json: explained variance ratio per PC, AUROC of each PC used alone as a score (max(a, 1 - a), so
0.5 = no separation), and 1,500 shuffled points per class (pc1, pc2, label) for the scatter.

CPU, about 3 GB, a minute or two.   python analysis/5mc_window_pca/collect.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POS = ROOT / "data/01_processed/val_sets/cpg_pos_v2.memmap/train/shard_00000.npy"
NEG = ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap/train/shard_00000.npy"
N_FIT, N_POINTS, N_PC, SEED = 200_000, 1_500, 10, 0

rng = np.random.default_rng(SEED)


def sample(path):
    shard = np.load(path)  # whole shard, sequential read
    return shard[np.sort(rng.choice(len(shard), N_FIT, replace=False))].astype(np.float32)


x = np.concatenate([sample(POS), sample(NEG)])  # [2 * N_FIT, 32, 4]: token, ipd, pw, pad
y = np.r_[np.ones(N_FIT), np.zeros(N_FIT)]
log, active = np.log1p(x[:, :, 1:3]), x[:, :, 3] == 0
z = ((log - log[active].mean(0)) / log[active].std(0, ddof=1)).reshape(len(x), -1)
pca = PCA(N_PC, random_state=SEED).fit(z)
pcs = pca.transform(z)
auroc = [roc_auc_score(y, pcs[:, k]) for k in range(N_PC)]
auroc = [max(a, 1 - a) for a in auroc]
for k in range(N_PC):
    print(f"PC{k + 1}: {pca.explained_variance_ratio_[k]:.3f} of variance, AUROC {auroc[k]:.4f}")

keep = rng.permutation(np.r_[rng.choice(N_FIT, N_POINTS, replace=False), N_FIT + rng.choice(N_FIT, N_POINTS, replace=False)])
stats = {
    "sources": {"pos": str(POS.relative_to(ROOT)), "neg": str(NEG.relative_to(ROOT))},
    "seed": SEED, "n_fit_per_class": N_FIT, "n_features": z.shape[1], "padded_share": float(1 - active.mean()),
    "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
    "pc_auroc": auroc,
    "points": {"pc1": [round(float(v), 3) for v in pcs[keep, 0]], "pc2": [round(float(v), 3) for v in pcs[keep, 1]],
               "label": ["methylated" if v else "unmethylated" for v in y[keep]]},
}
(OUT / "stats.json").write_text(json.dumps(stats))  # compact: 3,000 points, one number per line would be a 9k-line file
print(f"wrote {OUT}/stats.json")
