"""Does a linear probe on few labels select the same pretraining checkpoint as the recorded probe?

The pretraining checkpoint of each width was selected as the argmax of a linear probe's top-1 over
the saved milestones, with 250,000 labelled windows per class to fit the probe and as many to score
it. This script repeats that probe on a grid of milestones of one width under three label budgets,
on the same windows, so the choice of a small probe can be set against the choice of the large one.

Probe: the recorded recipe (`linear_probe_eval` in ssl_58's _shared_train.py; scripts/ft_eval.py
reprobe). Encoder frozen and in eval mode, centre latent of the top layer, nn.Linear(d, 1), Adam
3e-3, batch 512, 3 epochs, BCE with logits; top-1 at logit 0 and AUROC. The kinetics are normalised
with the statistics stored in the checkpoint.

Windows: the corrected CpG store. A budget of n per class fits on the first n rows per class of
train and scores on the first n rows per class of val1: the rows the loader takes at limit 2n
(LabeledMemmapDataset, balance=True), so a budget of n spends 4n labelled windows in all. The
recorded curves were measured on the earlier build of the store (cpg_*_v2) and are not reused: the
250,000 budget is run again here, on the same windows and milestones as the small ones.

Budgets per class: 250,000 (the recorded limit of 500,000), 10,000, and 5,000 (limit 10,000, the
size of the session check of 2026-10-02).
Milestones: every 250,000 steps, the recorded selection and the last milestone.

Where this departs from the recorded probe: the head's initialisation and its batch order are
seeded, with the same seed at every milestone and budget; the AUROC is ranked on the logit with
scikit-learn; the latents are extracted once per milestone and each budget fits on a prefix of them.

Writes probe_<arch>.parquet beside this script: one row per milestone and budget.
One GPU, about a minute per milestone at d768. gwf targets analysis_5mc_probe_label_budget_<arch>.

  python analysis/5mc_probe_label_budget/check.py d768_L8
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the encoder and the normaliser come from the package

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from smrt_foundation.model import SmrtEncoderSmallRF
from smrt_foundation.normalization import KineticsNorm

OUT = Path(__file__).resolve().parent
ARCH = sys.argv[1]
RUNS = {  # arch: (recorded selection, last milestone), the steps of data/02_analysis/ssl_runs.parquet
    "d128_L4": (2_280_000, 2_400_000),
    "d256_L8": (140_000, 4_390_000),
    "d512_L8": (3_360_000, 5_230_000),
    "d768_L8": (3_520_000, 5_700_000),
}
RECORDED, LAST = RUNS[ARCH]
CHECKPOINTS = ROOT / f"scripts/experiments/ssl_58_autoencoder_grid/size_{ARCH}_long/checkpoints"
SHARD = "data/01_processed/val_sets/cpg_{cls}_v3.memmap/{split}/shard_00000.npy"
BUDGETS = (5_000, 10_000, 250_000)  # labelled windows per class, to fit and again to score
N = max(BUDGETS)
EVERY = 250_000                     # the milestone grid
LR, EPOCHS, BATCH = 3e-3, 3, 512    # the recorded probe
SEED = 0
EXTRACT_BATCH = 4096
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

steps = sorted(set(range(EVERY, LAST + 1, EVERY)) | {RECORDED, LAST})
print(f"{ARCH}: {len(steps)} milestones, budgets per class {BUDGETS}, device {device}", flush=True)


def windows(split):
    """The first N rows per class of a split, methylated first: [2N, 32, 4] = token, IPD, PW, padding flag."""
    return torch.from_numpy(np.concatenate(
        [np.load(ROOT / SHARD.format(cls=cls, split=split), mmap_mode="r")[:N].astype(np.float32) for cls in ("pos", "neg")]))


def first(rows, n):
    """The first n rows of each class of a [2N, ...] tensor."""
    return torch.cat([rows[:n], rows[N:N + n]])


def load(step):
    """Encoder and normaliser of one milestone, built as scripts/ft_eval.py builds them."""
    checkpoint = torch.load(CHECKPOINTS / f"step_{step}.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]["smrt2vec"]
    encoder = SmrtEncoderSmallRF(d_model=config["d_model"], n_layers=config["n_layers"], n_head=config["n_head"], max_len=config["context"])
    encoder.load_state_dict({k: v for k, v in checkpoint["encoder_state_dict"].items() if not (k == "pe.pe" and v.shape != encoder.pe.pe.shape)},
                            strict=False)
    return encoder.to(device).eval(), KineticsNorm.load_stats(checkpoint)


@torch.no_grad()
def centre_latents(encoder, norm, x):
    x = norm(x.clone())  # the normaliser works in place
    out = []
    for i in range(0, len(x), EXTRACT_BATCH):
        latents = encoder(x[i:i + EXTRACT_BATCH].to(device))
        out.append(latents[:, latents.shape[1] // 2, :].float())
    return torch.cat(out)


def probe(fit_c, fit_y, score_c, score_y):
    """Fit Linear(d, 1) on the fit latents; top-1 and AUROC on the score latents."""
    torch.manual_seed(SEED)
    head = nn.Linear(fit_c.shape[1], 1).to(device)
    optimiser = torch.optim.Adam(head.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        order = torch.randperm(len(fit_c), device=device)
        for i in range(0, len(fit_c), BATCH):
            rows = order[i:i + BATCH]
            loss = loss_fn(head(fit_c[rows]).squeeze(-1), fit_y[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        logits = head(score_c).squeeze(-1)
    top1 = ((logits > 0) == (score_y > 0.5)).float().mean().item()
    return top1, roc_auc_score(score_y.cpu().numpy(), logits.cpu().numpy())


fit_x, score_x = windows("train"), windows("val1")
labels = torch.cat([torch.ones(N), torch.zeros(N)]).to(device)

rows = []
for step in steps:
    start = time.time()
    encoder, norm = load(step)
    fit_c, score_c = centre_latents(encoder, norm, fit_x), centre_latents(encoder, norm, score_x)
    for n in BUDGETS:
        top1, auroc = probe(first(fit_c, n), first(labels, n), first(score_c, n), first(labels, n))
        rows.append({"arch": ARCH, "step": step, "recorded": step == RECORDED, "n_per_class": n, "top1": top1, "auroc": auroc})
        print(f"step {step:>9,}  n per class {n:>7,}  top1 {top1:.4f}  auroc {auroc:.4f}", flush=True)
    print(f"  {time.time() - start:.0f} s", flush=True)
    del encoder, fit_c, score_c

pl.DataFrame(rows).write_parquet(OUT / f"probe_{ARCH}.parquet")
print(f"wrote {OUT}/probe_{ARCH}.parquet")
