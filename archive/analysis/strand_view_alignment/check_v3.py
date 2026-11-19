"""Do the rebuilt stores pair each base with its own kinetics in both strand views? The check.py measurements on the v3
stores (cpg_neg_v3.memmap, yoran_raw_v3.memmap), written beside check.py so the old and the new numbers sit side by side.

Same instrument as check.py (IPD depends on the local sequence, so IPD[t] is explained by the bases near t with the same
offset profile in both views), on the rebuilt stores:
(1) CpG windows (unmethylated library, first 400k train rows): for IPD at window position k, the sequence position k'
    whose base explains it best (eta2 over the 4 bases), plus the band-mass ratio of tests/test_strand_views.py (mean eta2
    on k' - k in [-4, 1] over the mean on k + k' in [27, 32]) per parity.
(2) Pretraining segments (first 1,024 rows of shard_00000): odd row = reverse complement of the even row before it, and
    eta2 of IPD[t] by base[t + d] for d in -4 .. +4 by parity. After the fix both parities carry the forward profile.
(3) Per read segment (first 1,600 rows, full segments only): R2 of log1p IPD on the one-hot bases at the forward-view
    offsets (-4 .. +1) in the even row AND in the odd row (check.py used the mirrored offsets for the odd row, which was
    the arrangement of the old store); the mirrored R2 of the odd row is reported for contrast.
(4) Pretraining reads matched to their shard row by the first 80 stored bases (the native sequence now), the read's
    mapping strand against the view that has correspondence at the forward offsets: every cell should be near 1.
Skips a part whose store is not built yet. Outputs stats_v3.json beside this script. CPU, about 1 min.

    python analysis/strand_view_alignment/check_v3.py
"""

import json
from pathlib import Path

import numpy as np
import pysam

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CPG = ROOT / "data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy"
SSL = ROOT / "data/01_processed/ssl_sets/yoran_raw_v3.memmap/shard_00000.npy"
SSL_BAM = ROOT / "data/00_raw/unlabeled/yoran_kinetics_diploid.bam"
N_BAM_READS, N_MATCH_ROWS, KEY = 4000, 6000, 80  # reads scanned, shard rows indexed, bases in the match key
POSITIONS = (5, 8, 11, 20, 22, 26)  # away from the fixed CG at 15, 16
FWD_OFFSETS, MIRRORED_OFFSETS = list(range(-4, 2)), list(range(-1, 5))
R2_THRESHOLD = 0.03  # chance R2 with 18 regressors on about 4k positions is 0.0045
VIEWS = {"even rows (forward view)": slice(0, None, 2), "odd rows (reverse view)": slice(1, None, 2)}
stats = {"sources": {"cpg": str(CPG.relative_to(ROOT)), "ssl": str(SSL.relative_to(ROOT))}}


def eta2(v, g):
    """Share of the variance of v explained by the 4-level grouping g (one-way ANOVA effect size, between-group over
    total sum of squares; the R2 of v on indicators of g). Used because the base is a category with no numeric order,
    it sees any shape of dependence, and it pools over millions of positions with a sampling floor of about 3 / n."""
    m = v.mean()
    return float(sum((g == b).sum() * (v[g == b].mean() - m) ** 2 for b in range(4) if (g == b).any()) / ((v - m) ** 2).sum())


def r2(row, offsets):
    """R2 of log1p IPD[t] on the one-hot bases at t + d, d in offsets, over the real positions of one segment."""
    n = int((row[:, 3] == 0).sum())
    if n < 2000:
        return np.nan
    tok, ipd = row[:n, 0].astype(int), np.log1p(row[:n, 1])
    lo, hi = -min(offsets), n - max(offsets)
    X = np.hstack([np.eye(4)[tok[lo + d:hi + d]][:, :3] for d in offsets] + [np.ones((hi - lo, 1))])
    beta, *_ = np.linalg.lstsq(X, ipd[lo:hi], rcond=None)
    return float(1 - ((ipd[lo:hi] - X @ beta) ** 2).sum() / ((ipd[lo:hi] - ipd[lo:hi].mean()) ** 2).sum())


def band_ratio(tok, ipd):
    """Mean eta2 of IPD[k] by base[k'] on the local band k' - k in [-4, 1] over the mirror band k + k' in [27, 32]."""
    E = np.full((32, 32), np.nan)
    for k in [k for k in range(32) if k not in (15, 16)]:
        for kp in range(32):
            E[k, kp] = eta2(ipd[:, k], tok[:, kp])
    k, kp = np.indices(E.shape)
    local, mirror, rows = (kp - k >= -4) & (kp - k <= 1), (k + kp >= 27) & (k + kp <= 32), ~np.isin(k, (15, 16))
    both = local & mirror
    return float(np.nanmean(E[local & ~both & rows]) / np.nanmean(E[mirror & ~both & rows]))


# (1) CpG windows
if CPG.exists():
    w = np.asarray(np.load(CPG, mmap_mode="r")[:400_000], dtype=np.float32)
    tok, ipd = w[:, :, 0].astype(int), np.log1p(w[:, :, 1])
    cpg = {}
    for name, sl in VIEWS.items():
        cpg[name] = {"positions": [], "local_over_mirror": band_ratio(tok[sl], ipd[sl])}
        for k in POSITIONS:
            e = [eta2(ipd[sl, k], tok[sl, kp]) for kp in range(32)]
            cpg[name]["positions"].append({"k": k, "best_k_prime": int(np.argmax(e)), "eta2_best": max(e), "eta2_at_k_plus_1": e[k + 1], "eta2_at_32_minus_k": e[32 - k]})
            print(f"CpG v3 {name}: IPD[{k:2d}] best explained by the base at {int(np.argmax(e)):2d} (k + 1 = {k + 1}, 32 - k = {32 - k})")
        print(f"CpG v3 {name}: local / mirror band mass {cpg[name]['local_over_mirror']:.2f}")
    stats["cpg_v3"] = cpg
else:
    print(f"{CPG} not built yet: CpG part skipped")

# (2) to (4) pretraining store
if SSL.exists():
    s = np.asarray(np.load(SSL, mmap_mode="r")[:1600], dtype=np.float32)
    stok, spad = s[:, :, 0].astype(int), s[:, :, 3] == 1
    pairs = [(int((~spad[r]).sum()), r) for r in range(0, 200, 2)]
    rc_pairs = float(np.mean([np.array_equal(stok[r + 1, :n], (3 - stok[r, :n])[::-1]) for n, r in pairs]))
    print(f"pretraining v3: odd row = reverse complement of the preceding even row in {rc_pairs:.2f} of pairs")
    profile = {}
    for name, sl in VIEWS.items():
        tk, ip, pad = stok[:1024][sl], np.log1p(s[:1024][sl, :, 1]), spad[:1024][sl]
        profile[name] = {}
        for d in range(-4, 5):
            a, b = slice(max(0, -d), 4096 - max(0, d)), slice(max(0, d), 4096 - max(0, -d))
            good = ~pad[:, a] & ~pad[:, b]
            profile[name][f"{d:+d}"] = eta2(ip[:, a][good], tk[:, b][good])
        print(f"pretraining v3 {name}: eta2 by offset", {d: round(v, 4) for d, v in profile[name].items()})

    res = np.array([[r2(s[r], FWD_OFFSETS), r2(s[r + 1], FWD_OFFSETS), r2(s[r + 1], MIRRORED_OFFSETS)] for r in range(0, 1600, 2)])
    res = res[~np.isnan(res).any(1)]
    even_ok, odd_ok = res[:, 0] > R2_THRESHOLD, res[:, 1] > R2_THRESHOLD
    per_read = {"n_segment_pairs": len(res), "r2_threshold": R2_THRESHOLD, "offsets": "forward offsets in both rows",
                "both": float(np.mean(even_ok & odd_ok)), "even_view_only": float(np.mean(even_ok & ~odd_ok)),
                "odd_view_only": float(np.mean(~even_ok & odd_ok)), "neither": float(np.mean(~even_ok & ~odd_ok)),
                "corr_r2_even_odd": float(np.corrcoef(res[:, 0], res[:, 1])[0, 1]),
                "median_r2": {"even row, forward offsets": float(np.median(res[:, 0])), "odd row, forward offsets": float(np.median(res[:, 1])),
                              "odd row, mirrored offsets (the old arrangement)": float(np.median(res[:, 2]))}}
    print("pretraining v3, correspondence per read segment:", {k: round(v, 3) for k, v in per_read.items() if isinstance(v, float)})

    shard = np.load(SSL, mmap_mode="r")
    first = np.asarray(shard[0:N_MATCH_ROWS:2, :KEY, 0]).astype(np.int8)
    row_of = {first[i].tobytes(): 2 * i for i in range(len(first))}
    token = {"A": 0, "C": 1, "G": 2, "T": 3}
    matched = []
    with pysam.AlignmentFile(str(SSL_BAM), "rb", check_sq=False) as bam:
        for read, _ in zip(bam, range(N_BAM_READS)):
            if read.is_secondary or read.is_supplementary:
                continue
            q = read.get_forward_sequence()  # the native sequence, as the v3 zarr stores it
            r = row_of.get(np.array([token.get(b, 4) for b in q[:KEY]], dtype=np.int8).tobytes()) if q and len(q) >= 4096 else None
            if r is not None:
                pair = np.asarray(shard[r:r + 2], dtype=np.float32)
                matched.append((read.is_reverse, r2(pair[0], FWD_OFFSETS) > R2_THRESHOLD, r2(pair[1], FWD_OFFSETS) > R2_THRESHOLD))
    matched = np.array(matched)
    by_strand = {name: {"n": int((matched[:, 0] == flag).sum()), "even_view_has_correspondence": float(matched[matched[:, 0] == flag, 1].mean()),
                        "odd_view_has_correspondence": float(matched[matched[:, 0] == flag, 2].mean())}
                 for name, flag in (("forward_mapped", False), ("reverse_mapped", True))}
    print("pretraining v3 reads matched to shard rows, by mapping strand (forward offsets in both views):", by_strand)
    stats |= {"ssl_v3_odd_row_is_reverse_complement_of_even": rc_pairs, "ssl_v3_eta2_by_offset": profile,
              "ssl_v3_correspondence_per_read_segment": per_read, "ssl_v3_correspondence_by_mapping_strand": by_strand}
else:
    print(f"{SSL} not built yet: pretraining part skipped")

(OUT / "stats_v3.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats_v3.json")
