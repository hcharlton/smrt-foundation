"""Do the 5mC windows and the pretraining segments pair each base with its own kinetics, in both strand views?

One hypothesis: every row of cpg_neg_v3.memmap and of yoran_raw_v3.memmap is one of the two physical views of
tracking/indexing_bug_v3.md section 2 (even rows = forward view, odd rows = reverse view). The instrument: the
polymerase's dwell time depends on the bases it has just passed and the one it is adding, so in an aligned row the
IPD at t is explained by the bases at t - 4 .. t + 1 and not by those at t + 2 .. t + 4, in both views.
eta2 = one-way ANOVA effect size of log1p IPD by the base (4 groups).

T1 band mass. CpG windows of the unmethylated library (first 400k train rows of shard_00000, no modification
   signal): E[k, k'] = eta2 of IPD[k] by base[k'] per view; mean on the local band k' - k in [-4, 1] at least twice
   the mean on the mirror band k + k' in [27, 32]. Positions 15 and 16 are the CpG: excluded as IPD positions,
   constant as base positions. The statistic of tests/test_strand_views.py.
T2 offset profile. eta2 of IPD[t] by base[t + d], d = -4 .. +4, pooled over positions, per view: over the CpG
   windows (CpG positions excluded) and over the pretraining segments (first 1,024 rows of shard_00000); mean at
   d = -4 .. -2 at least three times the mean at d = +2 .. +4 and at least ten times the sampling floor 3 / n.
T3 per read segment. Pretraining rows 0 .. 1,599, full segments only: R2 of IPD on the one-hot bases at the upstream
   offsets -4 .. -2 against the downstream offsets +2 .. +4; upstream above downstream in at least 90 percent of
   segments per view. A view in which half the reads are decoupled gives about 0.75.

Outputs stats.json and per_segment.parquet beside this script. CPU, about 2 min.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CPG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"
SSL = ROOT / "data/01_processed/ssl_sets/yoran_raw_v3.memmap/shard_00000.npy"
VIEWS = {"forward view": slice(0, None, 2), "reverse view": slice(1, None, 2)}
N_CPG_ROWS, N_PROFILE_ROWS, N_SEGMENT_ROWS = 400_000, 1024, 1600
W, CG, CONTEXT = 32, (15, 16), 4096
UPSTREAM, DOWNSTREAM = (-4, -3, -2), (2, 3, 4)
MIN_LOCAL_OVER_MIRROR, MIN_UP_OVER_DOWN, MIN_SHARE_UP_ABOVE_DOWN = 2.0, 3.0, 0.90


def eta2(v, g):
    """Share of the variance of v explained by the 4-level grouping g (between-group over total sum of squares).
    Positions with an N token (4) are left out."""
    v, g = v[g < 4], g[g < 4]
    n, s, m = np.bincount(g, minlength=4), np.bincount(g, weights=v, minlength=4), v.mean()
    has = n > 0
    return float((n[has] * (s[has] / n[has] - m) ** 2).sum() / ((v - m) ** 2).sum())


def eta2_matrix(tok, ipd):
    """E[k, k'] = eta2 of IPD at window position k by the base at k'. Rows 15 and 16 (the CpG) are left nan."""
    E = np.full((W, W), np.nan)
    for k in [k for k in range(W) if k not in CG]:
        for kp in range(W):
            E[k, kp] = eta2(ipd[:, k], tok[:, kp])
    return E


def band_mass(E):
    """Mean of E on the local band and on the mirror band, cells in both bands and the CpG rows excluded."""
    k, kp = np.indices(E.shape)
    local, mirror = (kp - k >= -4) & (kp - k <= 1), (k + kp >= 27) & (k + kp <= 32)
    keep = ~np.isin(k, CG) & ~(local & mirror)
    return float(E[local & keep].mean()), float(E[mirror & keep].mean())


def window_profile(tok, ipd):
    """eta2 of IPD[k] by base[k + d] pooled over the window positions, CpG positions excluded on both sides."""
    profile = {}
    for d in range(-4, 5):
        ks = [k for k in range(W) if k not in CG and k + d not in CG and 0 <= k + d < W]
        profile[f"{d:+d}"] = eta2(np.concatenate([ipd[:, k] for k in ks]), np.concatenate([tok[:, k + d] for k in ks]))
    return profile


def segment_profile(tok, ipd, pad):
    """eta2 of IPD[t] by base[t + d] pooled over the real positions of full-length segments."""
    profile = {}
    for d in range(-4, 5):
        a, b = slice(max(0, -d), CONTEXT - max(0, d)), slice(max(0, d), CONTEXT - max(0, -d))
        good = ~pad[:, a] & ~pad[:, b]
        profile[f"{d:+d}"] = eta2(ipd[:, a][good], tok[:, b][good])
    return profile


def up_and_down(profile):
    return float(np.mean([profile[f"{d:+d}"] for d in UPSTREAM])), float(np.mean([profile[f"{d:+d}"] for d in DOWNSTREAM]))


def r2(row, offsets):
    """R2 of log1p IPD[t] on the one-hot bases at t + d, d in offsets, over the real positions of one segment."""
    n = int((row[:, 3] == 0).sum())
    if n < 2000:
        return np.nan
    tok, ipd = row[:n, 0].astype(int), np.log1p(row[:n, 1])
    X = np.hstack([np.eye(5)[tok[4 + d:n - 4 + d]][:, :3] for d in offsets] + [np.ones((n - 8, 1))])
    y = ipd[4:n - 4]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def profile_test(profile, n):
    up, down = up_and_down(profile)
    floor = 3 / n
    return {"ipd_eta2_by_offset": profile, "upstream": up, "downstream": down, "up_over_down": up / down, "sampling_floor": floor,
            "pass": bool(up >= MIN_UP_OVER_DOWN * down and up >= 10 * floor)}


t1, t2_windows, t2_segments, t3, matrices, segments = {}, {}, {}, {}, {}, []

# ---------------------------------------------------------------- T1 and T2 on the CpG windows
w = np.asarray(np.load(CPG, mmap_mode="r")[:N_CPG_ROWS], dtype=np.float32)
tok, ipd = w[:, :, 0].astype(int), np.log1p(w[:, :, 1])
for view, sl in VIEWS.items():
    E = eta2_matrix(tok[sl], ipd[sl])
    local, mirror = band_mass(E)
    t1[view] = {"rows": int(len(tok[sl])), "local": local, "mirror": mirror, "local_over_mirror": local / mirror,
                "pass": bool(local / mirror >= MIN_LOCAL_OVER_MIRROR)}
    t2_windows[view] = profile_test(window_profile(tok[sl], ipd[sl]), len(tok[sl]) * (W - 8))
    matrices[view] = [[None if np.isnan(v) else float(v) for v in row] for row in E]
    print(f"T1 CpG {view}: local / mirror {local / mirror:.2f} | T2 up / down {t2_windows[view]['up_over_down']:.2f}")

# ---------------------------------------------------------------- T2 and T3 on the pretraining segments
s = np.asarray(np.load(SSL, mmap_mode="r")[:N_SEGMENT_ROWS], dtype=np.float32)
for view, sl in VIEWS.items():
    p = s[:N_PROFILE_ROWS][sl]
    pad = p[:, :, 3] == 1
    t2_segments[view] = profile_test(segment_profile(p[:, :, 0].astype(int), np.log1p(p[:, :, 1]), pad), int((~pad).sum()))
    print(f"T2 pretraining {view}: up / down {t2_segments[view]['up_over_down']:.2f}")
for view, first in (("forward view", 0), ("reverse view", 1)):
    for r in range(first, N_SEGMENT_ROWS, 2):
        up, down = r2(s[r], UPSTREAM), r2(s[r], DOWNSTREAM)
        if not np.isnan(up):
            segments.append({"view": view, "shard_row": r, "r2_upstream": up, "r2_downstream": down})

per_segment = pl.DataFrame(segments).with_columns(pl.lit(str(SSL.relative_to(ROOT))).alias("shard"))
per_segment.write_parquet(OUT / "per_segment.parquet")
for view in VIEWS:
    c = per_segment.filter(pl.col("view") == view)
    share = float((c["r2_upstream"] > c["r2_downstream"]).mean())
    t3[view] = {"segments": c.height, "median_r2_upstream": float(c["r2_upstream"].median()),
                "median_r2_downstream": float(c["r2_downstream"].median()),
                "share_upstream_above_downstream": share, "pass": bool(share >= MIN_SHARE_UP_ABOVE_DOWN)}
    print(f"T3 {view}: {c.height} segments, upstream above downstream in {share:.3f}")

# ---------------------------------------------------------------- verdict
tests = {
    "T1 band mass": {"criterion": f"CpG windows: local / mirror eta2 mass >= {MIN_LOCAL_OVER_MIRROR} in both views", "by_view": t1},
    "T2 offset profile, CpG windows": {"criterion": f"upstream over downstream eta2 >= {MIN_UP_OVER_DOWN} and upstream >= 10 x the sampling floor, in both views", "by_view": t2_windows},
    "T2 offset profile, pretraining segments": {"criterion": f"upstream over downstream eta2 >= {MIN_UP_OVER_DOWN} and upstream >= 10 x the sampling floor, in both views", "by_view": t2_segments},
    "T3 per read segment": {"criterion": f"pretraining segments: upstream R2 above downstream R2 in >= {MIN_SHARE_UP_ABOVE_DOWN} of segments, per view", "by_view": t3},
}
for t in tests.values():
    t["pass"] = all(c["pass"] for c in t["by_view"].values())
stats = {
    "hypothesis": "the 5mC windows and the pretraining segments pair each base with its own kinetics in both strand views",
    "verdict": "PASS" if all(t["pass"] for t in tests.values()) else "FAIL",
    "sources": {"cpg": str(CPG.relative_to(ROOT)), "pretraining": str(SSL.relative_to(ROOT))},
    "sample": {"cpg_rows": N_CPG_ROWS, "pretraining_rows_profile": N_PROFILE_ROWS, "pretraining_rows_per_segment": N_SEGMENT_ROWS,
               "window": "32 positions, the CpG at 15 and 16 excluded as IPD positions"},
    "tests": tests,
    "eta2_matrix": matrices,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"verdict {stats['verdict']}: " + ", ".join(f"{name} {'PASS' if t['pass'] else 'FAIL'}" for name, t in tests.items()))
print(f"wrote {OUT}/stats.json and per_segment.parquet")
