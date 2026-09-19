"""Are the kinetics aligned with the sequence in both strand views, in the CpG benchmark and in the pretraining corpus?

One hypothesis: every stored row pairs each base with its own kinetics, in the forward view and in the
reverse-complement view alike. Prompted by analysis/5mc_latent_pca: PC1 of the pretrained readout is the strand
view (r 0.89) and the class structure sits in the forward-view rows only. The instrument: IPD depends on the local
sequence, so in an aligned row IPD[t] is explained by the bases near t, with the same offset profile in both views
(the chemistry is strand-symmetric). Four checks, no model involved in the first three:

(1) CpG windows (unmethylated library, first 400k train rows; even = forward view, odd = reverse view): for IPD at
    window position k, the sequence position k' whose base explains it best (one-way ANOVA eta2 over the 4 bases).
(2) Pretraining segments (first 1,024 rows of shard_00000): odd row = reverse complement of the even row before it?
    and eta2 of IPD[t] by base[t + d] for d in -4 .. +4, by row parity.
(3) Pretraining, per read segment (first 1,600 rows, full segments only): R2 of log1p IPD on the one-hot bases at the
    forward-view offsets (-4 .. +1) in the even row and at the mirrored offsets (-1 .. +4) in the odd row. If each
    read has correspondence in exactly one view, the two R2 are anticorrelated and 'both' is empty.
(4) What it costs downstream: val3 AUROC of five d768 cells by row parity, from the rep-0 dumps in pred_metrics.parquet.
(5) The cause in the pretraining corpus: every raw BAM's sort order and share of reverse-mapped reads (first 2,000
    reads), and, for pretraining reads matched to their shard row by the first 80 stored bases, the read's mapping
    strand against the view that has correspondence. An aligned BAM stores SEQ reverse-complemented for
    reverse-mapped reads while the kinetics tags stay in native orientation, and scripts/bam_to_zarr.py takes
    query_sequence and the tags as they come.

Outputs stats.json beside this script. CPU, about 1 min.   python analysis/strand_view_alignment/check.py
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pysam
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CPG = ROOT / "data/01_processed/val_sets/cpg_neg_v2.memmap/train/shard_00000.npy"
SSL = ROOT / "data/01_processed/ssl_sets/yoran_raw.memmap/shard_00000.npy"
PRED_METRICS = ROOT / "data/02_analysis/pred_metrics.parquet"
RAW_BAMS = ROOT / "data/00_raw"
SSL_BAM = RAW_BAMS / "unlabeled/yoran_kinetics_diploid.bam"
N_BAM_READS, N_MATCH_ROWS, KEY = 4000, 6000, 80  # reads scanned, shard rows indexed, bases in the match key
POSITIONS = (5, 8, 11, 20, 22, 26)  # away from the fixed CG at 15, 16
FWD_OFFSETS, MIRRORED_OFFSETS = list(range(-4, 2)), list(range(-1, 5))
R2_THRESHOLD = 0.03  # chance R2 with 18 regressors on about 4k positions is 0.0045
CELLS = {"from scratch d768 1k": ("finetune_stable_joint", "random", 1000), "frozen SSL d768 1k": ("finetune_frozen_full", "ssl_58_best", 1000),
         "SSL fine-tuned d768 1k": ("finetune_stable_joint", "ssl_58_best", 1000), "from scratch d768 8M": ("finetune_stable_joint", "random", 8000000),
         "SSL fine-tuned d768 8M": ("finetune_stable_joint", "ssl_58_best", 8000000)}
VIEWS = {"even rows (forward view)": slice(0, None, 2), "odd rows (reverse view)": slice(1, None, 2)}


def eta2(v, g):
    """Share of the variance of v explained by the 4-level grouping g."""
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


# (1) CpG windows
w = np.asarray(np.load(CPG, mmap_mode="r")[:400_000], dtype=np.float32)
tok, ipd = w[:, :, 0].astype(int), np.log1p(w[:, :, 1])
cpg = {}
for name, sl in VIEWS.items():
    cpg[name] = []
    for k in POSITIONS:
        e = [eta2(ipd[sl, k], tok[sl, kp]) for kp in range(32)]
        cpg[name].append({"k": k, "best_k_prime": int(np.argmax(e)), "eta2_best": max(e), "eta2_at_k_plus_1": e[k + 1], "eta2_at_32_minus_k": e[32 - k]})
        print(f"CpG {name}: IPD[{k:2d}] best explained by the base at {int(np.argmax(e)):2d} (k + 1 = {k + 1}, 32 - k = {32 - k})")

# (2) pretraining segments: layout and offset profile
s = np.asarray(np.load(SSL, mmap_mode="r")[:1600], dtype=np.float32)
stok, spad = s[:, :, 0].astype(int), s[:, :, 3] == 1
pairs = [(int((~spad[r]).sum()), r) for r in range(0, 200, 2)]
rc_pairs = float(np.mean([np.array_equal(stok[r + 1, :n], (3 - stok[r, :n])[::-1]) for n, r in pairs]))
print(f"pretraining: odd row = reverse complement of the preceding even row in {rc_pairs:.2f} of pairs")
profile = {}
for name, sl in VIEWS.items():
    tk, ip, pad = stok[:1024][sl], np.log1p(s[:1024][sl, :, 1]), spad[:1024][sl]
    profile[name] = {}
    for d in range(-4, 5):
        a, b = slice(max(0, -d), 4096 - max(0, d)), slice(max(0, d), 4096 - max(0, -d))
        good = ~pad[:, a] & ~pad[:, b]
        profile[name][f"{d:+d}"] = eta2(ip[:, a][good], tk[:, b][good])
    print(f"pretraining {name}: eta2 by offset", {d: round(v, 4) for d, v in profile[name].items()})

# (3) pretraining, per read segment
res = np.array([[r2(s[r], FWD_OFFSETS), r2(s[r + 1], MIRRORED_OFFSETS)] for r in range(0, 1600, 2)])
res = res[~np.isnan(res).any(1)]
even_ok, odd_ok = res[:, 0] > R2_THRESHOLD, res[:, 1] > R2_THRESHOLD
per_read = {"n_segment_pairs": len(res), "r2_threshold": R2_THRESHOLD,
            "even_view_only": float(np.mean(even_ok & ~odd_ok)), "odd_view_only": float(np.mean(~even_ok & odd_ok)),
            "both": float(np.mean(even_ok & odd_ok)), "neither": float(np.mean(~even_ok & ~odd_ok)),
            "corr_r2_even_odd": float(np.corrcoef(res[:, 0], res[:, 1])[0, 1]),
            "median_r2": {"even row, forward offsets": float(np.median(res[:, 0])), "odd row, mirrored offsets": float(np.median(res[:, 1]))}}
print("pretraining, correspondence per read segment:", {k: round(v, 3) for k, v in per_read.items() if isinstance(v, float)})

# (4) downstream cost by view
pm = pl.read_parquet(PRED_METRICS).filter((pl.col("arch") == "d768_L8") & (pl.col("rep") == 0))
by_view = {}
for name, (experiment, init, size) in CELLS.items():
    path = pm.filter((pl.col("experiment") == experiment) & (pl.col("init_name") == init) & (pl.col("size") == size)).row(0, named=True)["path"]
    d = pl.read_parquet(path, columns=["label", "row", "logit"])
    y, logit, parity = d["label"].to_numpy(), d["logit"].to_numpy().astype(float), d["row"].to_numpy() % 2
    by_view[name] = {"n": d.height, "all": float(roc_auc_score(y, logit)), "even_rows_forward_view": float(roc_auc_score(y[parity == 0], logit[parity == 0])),
                     "odd_rows_reverse_view": float(roc_auc_score(y[parity == 1], logit[parity == 1]))}
    print(f"{name}: val3 AUROC all {by_view[name]['all']:.4f}, forward view {by_view[name]['even_rows_forward_view']:.4f}, reverse view {by_view[name]['odd_rows_reverse_view']:.4f}")

# (5) the cause: BAM alignment status, and mapping strand against the view with correspondence
bams = {}
for path in sorted(RAW_BAMS.glob("*/*.bam")):
    with pysam.AlignmentFile(str(path), "rb", check_sq=False) as bam:
        flags = [(read.is_unmapped, read.is_reverse) for read, _ in zip(bam, range(2000))]
        bams[str(path.relative_to(ROOT))] = {"sort_order": bam.header.to_dict().get("HD", {}).get("SO"), "reads_scanned": len(flags),
                                             "unmapped": sum(u for u, _ in flags), "reverse_mapped": sum(r and not u for u, r in flags)}
    print(f"{path.name}: {bams[str(path.relative_to(ROOT))]}")

shard = np.load(SSL, mmap_mode="r")
first = np.asarray(shard[0:N_MATCH_ROWS:2, :KEY, 0]).astype(np.int8)
row_of = {first[i].tobytes(): 2 * i for i in range(len(first))}  # first KEY tokens of every even row -> shard row
token = {"A": 0, "C": 1, "G": 2, "T": 3}
matched = []
with pysam.AlignmentFile(str(SSL_BAM), "rb", check_sq=False) as bam:
    for read, _ in zip(bam, range(N_BAM_READS)):
        q = read.query_sequence
        r = row_of.get(np.array([token.get(b, 4) for b in q[:KEY]], dtype=np.int8).tobytes()) if q and len(q) >= 4096 else None
        if r is not None:
            pair = np.asarray(shard[r:r + 2], dtype=np.float32)
            matched.append((read.is_reverse, r2(pair[0], FWD_OFFSETS) > R2_THRESHOLD, r2(pair[1], MIRRORED_OFFSETS) > R2_THRESHOLD))
matched = np.array(matched)
by_strand = {name: {"n": int((matched[:, 0] == flag).sum()), "even_view_has_correspondence": float(matched[matched[:, 0] == flag, 1].mean()),
                    "odd_view_has_correspondence": float(matched[matched[:, 0] == flag, 2].mean())}
             for name, flag in (("forward_mapped", False), ("reverse_mapped", True))}
print("pretraining reads matched to shard rows, by mapping strand:", by_strand)

stats = {"sources": {"cpg": str(CPG.relative_to(ROOT)), "ssl": str(SSL.relative_to(ROOT)), "dumps": str(PRED_METRICS.relative_to(ROOT))},
         "cpg_best_explaining_position": cpg, "ssl_odd_row_is_reverse_complement_of_even": rc_pairs,
         "ssl_eta2_by_offset": profile, "ssl_correspondence_per_read_segment": per_read, "val3_auroc_by_view": by_view,
         "raw_bams": bams, "ssl_correspondence_by_mapping_strand": by_strand}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"wrote {OUT}/stats.json")
