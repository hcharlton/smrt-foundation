"""One real 64-base stretch of a pretraining read, as the ssl_58 encoder receives it.

Source for the talk figures report/slides/4_3_model_input and 6_masked_input. The same three steps as
analysis/ssl_input_view/collect.py (checkpoint normaliser, random 512 crop, the model's own input mask at
p 0.15 / span 10), on 16 seeded candidate segments instead of 2,048. The example is the first 64-position
window, in candidate order, with no padding, a masked share between 0.70 and 0.85 (the corpus mean is 0.80)
and at least 3 visible runs: typical by rule, not picked by eye. An unfiltered pick can be an all-padding
crop (10.5 percent of crops are).

stats.json: sources, seed, the rule, where the window sits, and per-position columns
  position, base, ipd_raw, pw_raw (codec values as stored), ipd, pw (log1p + z-score),
  ipd_seen, pw_seen (after masking: masked positions are 0, the channel mean), masked.

CPU, seconds.   python analysis/ssl_input_example/collect.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run by path from anywhere

import numpy as np
import torch

from smrt_foundation.model import SmrtAutoencoderSmallRF
from smrt_foundation.normalization import KineticsNorm

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHARD = ROOT / "data/01_processed/ssl_sets/yoran_raw.memmap/shard_00000.npy"
CKPT = ROOT / "scripts/experiments/ssl_58_autoencoder_grid/size_d128_L4_long/checkpoints/step_2280000.pt"  # norm_* keys; 5 MB
N_CANDIDATES, SEED = 16, 0
CONTEXT, P_MASK, MASK_SIZE = 512, 0.15, 10   # ssl_58 config
WINDOW, SHARE, MIN_VISIBLE_RUNS = 64, (0.70, 0.85), 3

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
shard = np.load(SHARD, mmap_mode="r")
idx = np.sort(rng.choice(shard.shape[0], N_CANDIDATES, replace=False))
raw = torch.from_numpy(np.array(shard[idx])).float()                       # [N, 4096, 4]: token, ipd, pw, pad
norm = KineticsNorm.load_stats(torch.load(CKPT, map_location="cpu", weights_only=False))
normed = norm(raw.clone())                                                 # log1p + z-score on channels 1, 2
starts = torch.randint(0, raw.shape[1] - CONTEXT + 1, (N_CANDIDATES,))     # NormedDataset: uniform random crop
rows, cols = torch.arange(N_CANDIDATES)[:, None], starts[:, None] + torch.arange(CONTEXT)[None, :]
crop_raw, crop = raw[rows, cols], normed[rows, cols]                       # [N, 512, 4]
model = SmrtAutoencoderSmallRF(d_model=128, n_layers=4, n_head=2, max_len=CONTEXT, p_mask=P_MASK, mask_size=MASK_SIZE)
seen, mask = model.apply_input_mask(crop, P_MASK, MASK_SIZE)               # kinetics zeroed on mask; pads never masked
pad = crop[..., 3] == 1.0


def visible_runs(m):
    """Number of contiguous unmasked runs in a bool [T] mask."""
    v = ~m
    return int(v[0]) + int((v[1:] & ~v[:-1]).sum())


c, w = next((c, w) for c in range(N_CANDIDATES) for w in range(CONTEXT - WINDOW + 1)
            if not pad[c, w:w + WINDOW].any()
            and SHARE[0] <= mask[c, w:w + WINDOW].float().mean() <= SHARE[1]
            and visible_runs(mask[c, w:w + WINDOW]) >= MIN_VISIBLE_RUNS)
sl = slice(w, w + WINDOW)
r3 = lambda t: [round(float(v), 3) for v in t]
columns = {
    "position": list(range(WINDOW)),
    "base": ["ACGTN"[int(t)] for t in crop_raw[c, sl, 0]],
    "ipd_raw": [int(v) for v in crop_raw[c, sl, 1]], "pw_raw": [int(v) for v in crop_raw[c, sl, 2]],
    "ipd": r3(crop[c, sl, 1]), "pw": r3(crop[c, sl, 2]),
    "ipd_seen": r3(seen[c, sl, 1]), "pw_seen": r3(seen[c, sl, 2]),
    "masked": [bool(v) for v in mask[c, sl]],
}
stats = {
    "sources": {"shard": str(SHARD.relative_to(ROOT)), "norm_stats_from": str(CKPT.relative_to(ROOT))},
    "seed": SEED, "n_candidates": N_CANDIDATES, "context": CONTEXT, "p_mask": P_MASK, "mask_size": MASK_SIZE,
    "rule": f"first {WINDOW}-position window in candidate order with no padding, masked share in {list(SHARE)} "
            f"and at least {MIN_VISIBLE_RUNS} visible runs",
    "segment_index": int(idx[c]), "crop_start": int(starts[c]), "window_start": int(w),
    "masked_share_window": float(mask[c, sl].float().mean()), "visible_runs_window": visible_runs(mask[c, sl]),
    "masked_share_crop": float(mask[c].float().mean()),
    "columns": columns,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"candidate {c} (segment {int(idx[c])}), crop start {int(starts[c])}, window start {w}: "
      f"masked share {stats['masked_share_window']:.3f}, {stats['visible_runs_window']} visible runs")
print("".join(columns["base"]))
print("".join("#" if m else "." for m in columns["masked"]))
print(f"wrote {OUT}/stats.json")
