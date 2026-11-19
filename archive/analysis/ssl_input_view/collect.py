"""What the ssl_58 encoder actually sees: one pretraining shard through the training input pipeline.

Takes N_SEGMENTS seeded segments from one shard of the pretraining store, normalises them with the
statistics saved in an ssl_58 checkpoint (log1p + per-channel z-score, as KineticsNorm does online),
random-crops each to the training context and applies the model's own input mask
(SmrtAutoencoderSmallRF.apply_input_mask), the same three steps as NormedDataset + forward in
scripts/experiments/ssl_58_autoencoder_grid/_shared_train.py. Writes empirical distributions, not summaries.

samples.parquet, long format (quantity, value):
  masked_fraction   per crop: fraction of non-padded positions whose kinetics were masked
  pad_fraction      per crop: fraction of padded positions (crops taken from a read's last segment)
  run_masked        length of every contiguous masked run inside the non-padded region (positions)
  run_visible       length of every contiguous visible run inside the non-padded region
  visible_in_rf     per latent whose centre is a real position: visible kinetics positions inside its
                    27-position receptive field (stride 4, field centred on input 4j, so [4j-13, 4j+13])
  ipd_raw, pw_raw   codec values as stored, non-padded positions (subsample)
  ipd_norm, pw_norm the same after log1p + z-score (subsample)
  ipd_seen, pw_seen what the encoder receives after masking: masked positions are 0, the channel mean (subsample)
stats.json: sources, sizes, seed, the normaliser, quantiles per quantity, the analytic masked rate.

CPU only; seconds of compute, but the random reads into the 512 MB shard on faststorage took about 15 minutes
on the first run (I/O bound). The d128 and d768 checkpoints carry identical norm_* values, so the choice of
checkpoint does not matter.   python analysis/ssl_input_view/collect.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from smrt_foundation.model import SmrtAutoencoderSmallRF
from smrt_foundation.normalization import KineticsNorm

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHARD = ROOT / "data/01_processed/ssl_sets/yoran_raw.memmap/shard_00000.npy"
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d128_L4_long/checkpoints/step_2280000.pt"  # norm_* keys; 5 MB
N_SEGMENTS, SEED, VALUE_SUBSAMPLE = 2048, 0, 200_000
CONTEXT, P_MASK, MASK_SIZE = 512, 0.15, 10   # ssl_58 config
RF, STRIDE = 27, 4                            # CNNSmallRF
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
shard = np.load(SHARD, mmap_mode="r")
idx = np.sort(rng.choice(shard.shape[0], N_SEGMENTS, replace=False))
raw = torch.from_numpy(np.array(shard[idx])).float()                       # [N, 4096, 4]: token, ipd, pw, pad
norm = KineticsNorm.load_stats(torch.load(CKPT, map_location="cpu", weights_only=False))
normed = norm(raw.clone())                                                 # log1p + z-score on channels 1, 2; pads too
starts = torch.randint(0, raw.shape[1] - CONTEXT + 1, (N_SEGMENTS,))       # NormedDataset: uniform random crop
ar = torch.arange(CONTEXT)
gather = lambda t: t[torch.arange(N_SEGMENTS)[:, None], starts[:, None] + ar[None, :]]
crop_raw, crop = gather(raw), gather(normed)                              # [N, 512, 4]
model = SmrtAutoencoderSmallRF(d_model=128, n_layers=4, n_head=2, max_len=CONTEXT, p_mask=P_MASK, mask_size=MASK_SIZE)
seen, mask = model.apply_input_mask(crop, P_MASK, MASK_SIZE)               # kinetics zeroed on mask; pads never masked
pad = crop[..., 3] == 1.0
real = ~pad
visible = real & ~mask

rows = {}
n_real = real.sum(1)
rows["masked_fraction"] = (mask.sum(1) / n_real.clamp(min=1))[n_real > 0].numpy()
rows["pad_fraction"] = pad.float().mean(1).numpy()


def runs(b):
    """Lengths of True runs per row of a bool [N, T] tensor, counting only inside the real region."""
    out = []
    for row, ok in zip(b.numpy(), real.numpy()):
        r = row[ok]
        if r.size == 0:
            continue
        edges = np.flatnonzero(np.diff(np.concatenate([[0], r.astype(np.int8), [0]])))
        out.append(edges[1::2] - edges[0::2])
    return np.concatenate(out)


rows["run_masked"] = runs(mask)
rows["run_visible"] = runs(visible)
counts = F.conv1d(visible.float().unsqueeze(1), torch.ones(1, 1, RF), padding=RF // 2, stride=STRIDE).squeeze(1)  # [N, 128]
centre_real = real[:, ::STRIDE][:, : counts.shape[1]]
rows["visible_in_rf"] = counts[centre_real].numpy()
sub = lambda v: v[rng.choice(v.shape[0], min(VALUE_SUBSAMPLE, v.shape[0]), replace=False)]
for ch, name in ((1, "ipd"), (2, "pw")):
    rows[f"{name}_raw"] = sub(crop_raw[..., ch][real].numpy())
    rows[f"{name}_norm"] = sub(crop[..., ch][real].numpy())
    rows[f"{name}_seen"] = sub(seen[..., ch][real].numpy())

samples = pl.concat([pl.DataFrame({"quantity": q, "value": v.astype(np.float64)}) for q, v in rows.items()])
samples.write_parquet(OUT / "samples.parquet")
stats = {
    "sources": {"shard": str(SHARD.relative_to(ROOT)), "norm_stats_from": str(CKPT.relative_to(ROOT))},
    "n_segments": N_SEGMENTS, "seed": SEED, "context": CONTEXT, "p_mask": P_MASK, "mask_size": MASK_SIZE,
    "normaliser": {"means": norm.means.tolist(), "stds": norm.stds.tolist(), "log_transform": norm.log_transform},
    "analytic_masked_rate": 1 - (1 - P_MASK) ** MASK_SIZE,
    "crops": {"with_any_padding": float((pad.any(1)).float().mean()), "fully_padded": float((n_real == 0).float().mean())},
    "latents_with_zero_visible": float((rows["visible_in_rf"] == 0).mean()),
    "seen_exactly_zero": {n: float((rows[f"{n}_seen"] == 0).mean()) for n in ("ipd", "pw")},
    "quantiles": {q: {"n": int(v.shape[0]), "mean": float(v.mean()), **{str(p): float(np.quantile(v, p)) for p in QUANTILES}} for q, v in rows.items()},
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
for q in ("masked_fraction", "run_masked", "run_visible", "visible_in_rf", "pad_fraction"):
    s = stats["quantiles"][q]
    print(f"{q:>16}: n {s['n']:>8}  mean {s['mean']:.3f}  p5 {s['0.05']:.3f}  median {s['0.5']:.3f}  p95 {s['0.95']:.3f}")
print("analytic masked rate", round(stats["analytic_masked_rate"], 4), "| crops with padding", round(stats["crops"]["with_any_padding"], 3),
      "| latents with zero visible", round(stats["latents_with_zero_visible"], 3), "| seen == 0:", stats["seen_exactly_zero"])
print(f"wrote {OUT}/samples.parquet ({samples.height:,} rows) and stats.json")
