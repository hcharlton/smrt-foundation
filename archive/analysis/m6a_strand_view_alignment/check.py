"""Do the m6A windows pair each base with its own kinetics, in both strand populations of the store?

One hypothesis: every row of m6a_2_2.memmap is one of the two physical views of docs/indexing_bug_v3.md section 2
(sequence read 5' to 3' in the direction of one polymerase pass, kinetics of that pass under each base), for the
windows cut from the forward-strand pass and for those cut from the reverse-strand pass alike. The twin of
analysis/strand_view_alignment (5mC and pretraining stores); the m6A store was never examined (indexing_bug_v3
section 12).

Where a defect could sit. The shards are a positional copy of the fibertools training windows
(scripts/npy_to_m6a_memmap.py; full-scan audit 91,157,133 rows, 0 mismatches), so the frame is fibertools'
(train-m6A-calling, m6a_calling/m6adata.py). Their read holds r_ip = ri[::-1] (line 444), so r_ip[i] belongs to
read position i. For an A at read position p (strand 1) the window is [a, b) = [p - 7, p + 8) and they store
ip = r_ip[a:b][::-1] with the complemented, reversed sequence (lines 624 to 634): element m of the window is base
comp(S[b - 1 - m]) with kinetics r_ip[b - 1 - m] = ri[L - b + m], which is the section 2 reverse view
(sequence comp(S[a:b])[::-1], kinetics ri[L-b : L-a] as stored). For a T (strand 0) the window is S[a:b] with
fi[a:b], the forward view. Both hold only if the BAM they read kept SEQ in native orientation (an aligned BAM
stores SEQ reverse-complemented for reverse-mapped reads, defect B); the BAM is not available, so the rows decide.

The instrument is the one of the 5mC check: the polymerase's dwell time depends on the bases it has just passed
and the one it is adding, so in an aligned row the IPD at t is explained by the bases at t - 4 .. t + 1 and not by
those at t + 2 .. t + 4, on both strands. eta2 = one-way ANOVA effect size of log1p IPD by the base (4 groups).
Rows: negatives only (no modification signal at the centre), 25 neg/train shards evenly spaced over the leaf (no
RNG), strand from the source's strands.npy through the sidecar's source_row. Window = shard offsets 8 .. 22,
centre T at window index 7; the centre is excluded as IPD position (the site) and as base position (always T).

T1 band mass (defect A, a mirror inside the window). E[k, k'] = eta2 of IPD[k] by base[k'] per strand; mean on
   the local band k' - k in [-4, 1] at least twice the mean on the mirror band k + k' in [10, 15] (a mirrored
   window stores under k the IPD of 14 - k, explained by the bases at 14 - k + d). Threshold of
   tests/test_strand_views.py for CpG windows.
T2 offset profile. eta2 of IPD[k] by base[k + d] pooled over k, d = -4 .. +4, per strand; mean at d = -4 .. -2 at
   least three times the mean at d = +2 .. +4 (the pretraining-segment threshold) and at least ten times the
   sampling floor 3 / n, so that a ratio of two noise values cannot pass. PW reported beside IPD.
T3 per fiber (defect B, a share of molecules with sequence decoupled from kinetics). Per (fiber, strand) cell with
   at least 100 windows: R2 of IPD on the one-hot bases at the upstream offsets -4 .. -2 against the downstream
   offsets +2 .. +4; upstream above downstream in at least 90 percent of cells per strand. A decoupled or
   mirrored molecule is a coin toss, so half the molecules defective would give about 0.74.
T4 downstream. val3 AUROC by strand of seven d768 rep-0 cells and the reference CNN; absolute strand gap below
   0.01 (5mC: 0.185 for the pretrained cells on the defective store, 0.01 on the fixed one). Ranked on the logit
   column: the stored prob column is a float32 sigmoid and ties at 1.0 (analysis/m6a_prob_saturation).
Controls on the same rows, so the tests are shown to fail on a defective store: kinetics mirrored inside the
window (what defect A would write) and kinetics permuted over rows (seed 0, sequence decoupled).

Outputs stats.json and per_fiber.parquet beside this script. CPU, about 5 min.
gwf target analysis_m6a_strand_view_alignment.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STORE = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SOURCE = ROOT / "data/00_raw/labeled/m6a/PS00109_2_npy"
SIDECAR = STORE / "reference_scores.parquet"  # source_row, split, label, leaf, shard, shard_row, score per shard row
EXPERIMENTS = ROOT / "scripts/experiments"
LEAF, N_SHARDS = "neg/train", 25
LO, HI, CENTRE, W = 8, 23, 7, 15  # window = shard offsets 8 .. 22; centre T at window index 7
UPSTREAM, DOWNSTREAM = (-4, -3, -2), (2, 3, 4)
R2_POSITIONS = [4, 5, 6, 8, 9, 10]  # IPD positions whose bases at -4 .. +4 are inside the window, centre excluded
MIN_LOCAL_OVER_MIRROR, MIN_UP_OVER_DOWN, MIN_SHARE_UP_ABOVE_DOWN, MAX_STRAND_GAP = 2.0, 3.0, 0.90, 0.01
MIN_ROWS_PER_CELL = 100
STRANDS = {0: "strand 0 (T in the read, forward pass)", 1: "strand 1 (A in the read, reverse pass)"}
CELLS = {  # d768, rep 0, natural-prevalence val3 dumps
    "from scratch, 1k": "m6a_stable_joint/random/d768_L8/n1000",
    "frozen random, 1k": "m6a_frozen_full/random/d768_L8/n1000",
    "frozen SSL, 1k": "m6a_frozen_full/ssl_58_best/d768_L8/n1000",
    "SSL fine-tuned, 1k": "m6a_stable_joint/ssl_58_best/d768_L8/n1000",
    "from scratch, 8M": "m6a_stable_joint/random/d768_L8/n8000000",
    "frozen SSL, 8M": "m6a_frozen_full/ssl_58_best/d768_L8/n8000000",
    "SSL fine-tuned, 8M": "m6a_stable_joint/ssl_58_best/d768_L8/n8000000",
}


def eta2(v, g):
    """Share of the variance of v explained by the 4-level grouping g (between-group over total sum of squares)."""
    n, s, m = np.bincount(g, minlength=4)[:4], np.bincount(g, weights=v, minlength=4)[:4], v.mean()
    has = n > 0
    return float((n[has] * (s[has] / n[has] - m) ** 2).sum() / ((v - m) ** 2).sum())


def eta2_matrix(tok, kin):
    """E[k, k'] = eta2 of the kinetics at window position k by the base at k'. Row CENTRE is left nan."""
    E = np.full((W, W), np.nan)
    for k in [k for k in range(W) if k != CENTRE]:
        for kp in range(W):
            E[k, kp] = eta2(kin[:, k], tok[:, kp])
    return E


def band_mass(E):
    """Mean of E on the local band and on the mirror band, cells in both bands and the centre row and column excluded."""
    k, kp = np.indices(E.shape)
    local, mirror = (kp - k >= -4) & (kp - k <= 1), (k + kp >= 2 * CENTRE - 4) & (k + kp <= 2 * CENTRE + 1)
    keep = (k != CENTRE) & (kp != CENTRE) & ~(local & mirror)
    return float(E[local & keep].mean()), float(E[mirror & keep].mean())


def offset_profile(tok, kin):
    """eta2 of the kinetics at k by the base at k + d, pooled over the window positions, for d = -4 .. +4."""
    profile = {}
    for d in range(-4, 5):
        ks = [k for k in range(W) if k != CENTRE and k + d != CENTRE and 0 <= k + d < W]
        profile[f"{d:+d}"] = eta2(np.concatenate([kin[:, k] for k in ks]), np.concatenate([tok[:, k + d] for k in ks]))
    return profile


def up_and_down(profile):
    return float(np.mean([profile[f"{d:+d}"] for d in UPSTREAM])), float(np.mean([profile[f"{d:+d}"] for d in DOWNSTREAM]))


def r2(tok, kin, offsets):
    """R2 of the kinetics at R2_POSITIONS on the one-hot bases at the given offsets, rows and positions pooled."""
    X = np.hstack([np.eye(4)[tok[:, [k + d for k in R2_POSITIONS]].reshape(-1)][:, :3] for d in offsets]
                  + [np.ones((len(tok) * len(R2_POSITIONS), 1))])
    y = kin[:, R2_POSITIONS].reshape(-1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# ---------------------------------------------------------------- rows: negatives, 25 shards over the leaf, strand and fiber per row
shard_files = sorted((STORE / LEAF).glob("shard_*.npy"))
picked = [int(i) for i in np.linspace(0, len(shard_files) - 1, N_SHARDS).round()]
side = (pl.scan_parquet(SIDECAR).filter((pl.col("leaf") == LEAF) & pl.col("shard").is_in(picked))
        .select("source_row", "shard", "shard_row").sort("shard", "shard_row").collect())
rows = np.concatenate([np.asarray(np.load(shard_files[i], mmap_mode="r"), dtype=np.float32) for i in picked])
assert len(rows) == side.height, f"{len(rows)} shard rows against {side.height} sidecar rows"
assert (rows[:, LO + CENTRE, 0] == 3).all() and (rows[:, LO:HI, 3] == 0).all(), "window is not at offsets 8 .. 22 with a centre T"
source_row = side["source_row"].to_numpy()
strand = np.asarray(np.load(SOURCE / "strands.npy", mmap_mode="r")[source_row])
fiber = np.asarray(np.load(SOURCE / "fibers.npy", mmap_mode="r")[source_row])
tok, ipd, pw = rows[:, LO:HI, 0].astype(int), np.log1p(rows[:, LO:HI, 1]), np.log1p(rows[:, LO:HI, 2])
shuffled = np.random.default_rng(0).permutation(len(rows))
print(f"{len(rows):,} rows of {LEAF} from {N_SHARDS} of {len(shard_files)} shards; by strand {np.bincount(strand).tolist()}; {len(np.unique(fiber)):,} fibers")

# ---------------------------------------------------------------- T1 band mass, T2 offset profile
t1, t2, matrices = {}, {}, {}
for s, name in STRANDS.items():
    m = strand == s
    views = {name: ipd[m], f"control, kinetics mirrored in the window, {name}": ipd[m][:, ::-1],
             f"control, kinetics permuted over rows, {name}": ipd[shuffled][m]}
    for view, kin in views.items():
        E = eta2_matrix(tok[m], kin)
        local, mirror = band_mass(E)
        profile = offset_profile(tok[m], kin)
        up, down = up_and_down(profile)
        t1[view] = {"rows": int(m.sum()), "local": local, "mirror": mirror, "local_over_mirror": local / mirror}
        t2[view] = {"ipd_eta2_by_offset": profile, "upstream": up, "downstream": down, "up_over_down": up / down,
                    "sampling_floor": 3 / (int(m.sum()) * (W - 5))}  # 3 / n, n = rows x the 10 positions pooled at |d| = 4
        matrices[view] = [[None if np.isnan(v) else float(v) for v in row] for row in E]
        print(f"T1 {view}: local {local:.5f}, mirror {mirror:.5f}, ratio {local / mirror:.2f} | T2 up {up:.5f}, down {down:.5f}, ratio {up / down:.2f}")
    t2[name]["pw_eta2_by_offset"] = offset_profile(tok[m], pw[m])
for view in t1:  # controls carry no verdict
    t1[view]["pass"] = bool(t1[view]["local_over_mirror"] >= MIN_LOCAL_OVER_MIRROR) if view in STRANDS.values() else None
    t2[view]["pass"] = (bool(t2[view]["up_over_down"] >= MIN_UP_OVER_DOWN and t2[view]["upstream"] >= 10 * t2[view]["sampling_floor"])
                        if view in STRANDS.values() else None)

# ---------------------------------------------------------------- T3 per fiber and strand
fibers, fiber_idx = np.unique(fiber, return_inverse=True)
cells = []
for f in range(len(fibers)):
    for s in STRANDS:
        m = (fiber_idx == f) & (strand == s)
        if m.sum() >= MIN_ROWS_PER_CELL:
            cells.append({"fiber": str(fibers[f]), "strand": s, "rows": int(m.sum()),
                          "r2_upstream": r2(tok[m], ipd[m], UPSTREAM), "r2_downstream": r2(tok[m], ipd[m], DOWNSTREAM),
                          "r2_upstream_permuted": r2(tok[m], ipd[shuffled][m], UPSTREAM),
                          "r2_downstream_permuted": r2(tok[m], ipd[shuffled][m], DOWNSTREAM)})
per_fiber = pl.DataFrame(cells).with_columns(pl.lit(str(STORE.relative_to(ROOT))).alias("store"), pl.lit(LEAF).alias("leaf"))
per_fiber.write_parquet(OUT / "per_fiber.parquet")
t3 = {}
for s, name in STRANDS.items():
    c = per_fiber.filter(pl.col("strand") == s)
    share = float((c["r2_upstream"] > c["r2_downstream"]).mean())
    t3[name] = {"cells": c.height, "fibers": c["fiber"].n_unique(), "median_rows_per_cell": float(c["rows"].median()),
                "median_r2_upstream": float(c["r2_upstream"].median()), "median_r2_downstream": float(c["r2_downstream"].median()),
                "share_upstream_above_downstream": share, "pass": bool(share >= MIN_SHARE_UP_ABOVE_DOWN),
                "control_permuted_share_upstream_above_downstream": float((c["r2_upstream_permuted"] > c["r2_downstream_permuted"]).mean())}
    print(f"T3 {name}: {c.height} cells, upstream above downstream in {share:.3f} (permuted control {t3[name]['control_permuted_share_upstream_above_downstream']:.3f})")

# ---------------------------------------------------------------- T4 val3 by strand
val3 = (pl.scan_parquet(SIDECAR).filter(pl.col("split") == "val3")
        .select("source_row", "label", pl.col("shard").cast(pl.Int64), pl.col("shard_row").cast(pl.Int64).alias("row"), "score").collect())
val3 = val3.with_columns(pl.Series("strand", np.asarray(np.load(SOURCE / "strands.npy", mmap_mode="r")[val3["source_row"].to_numpy()]).astype(np.int8)))


def by_strand(y, score, strand):
    out = {}
    for name, m in [("all", np.ones(len(y), bool))] + [(STRANDS[s], strand == s) for s in STRANDS]:
        out[name] = {"rows": int(m.sum()), "prevalence": float(y[m].mean()), "auroc": float(roc_auc_score(y[m], score[m])),
                     "aupr": float(average_precision_score(y[m], score[m]))}
    out["auroc_strand_gap"] = out[STRANDS[0]]["auroc"] - out[STRANDS[1]]["auroc"]
    out["aupr_strand_gap"] = out[STRANDS[0]]["aupr"] - out[STRANDS[1]]["aupr"]
    out["pass"] = bool(abs(out["auroc_strand_gap"]) < MAX_STRAND_GAP)
    return out


t4 = {"reference CNN (fibertools)": by_strand(val3["label"].to_numpy(), val3["score"].to_numpy().astype(float), val3["strand"].to_numpy())}
for name, leaf in CELLS.items():
    d = (pl.read_parquet(EXPERIMENTS / leaf / "preds_val3.parquet", columns=["label", "shard", "row", "logit"])
         .join(val3.select("label", "shard", "row", "strand"), on=["label", "shard", "row"], how="inner"))
    assert d.height == val3.height, f"{name}: {d.height} joined rows against {val3.height} val3 rows"
    t4[name] = by_strand(d["label"].to_numpy(), d["logit"].to_numpy().astype(float), d["strand"].to_numpy())
    t4[name]["dump"] = str((EXPERIMENTS / leaf / "preds_val3.parquet").relative_to(ROOT))
for name, d in t4.items():
    print(f"T4 {name}: AUROC all {d['all']['auroc']:.4f}, strand 0 {d[STRANDS[0]]['auroc']:.4f}, strand 1 {d[STRANDS[1]]['auroc']:.4f}, gap {d['auroc_strand_gap']:+.4f}")

# ---------------------------------------------------------------- verdict
tests = {
    "T1 band mass": {"criterion": f"local / mirror eta2 mass >= {MIN_LOCAL_OVER_MIRROR} in both strands", "pass": all(t1[n]["pass"] for n in STRANDS.values()), "by_view": t1},
    "T2 offset profile": {"criterion": f"mean eta2 at d = -4 .. -2 over mean at d = +2 .. +4 >= {MIN_UP_OVER_DOWN} and >= 10 x the sampling floor, in both strands", "pass": all(t2[n]["pass"] for n in STRANDS.values()), "by_view": t2},
    "T3 per fiber": {"criterion": f"upstream R2 above downstream R2 in >= {MIN_SHARE_UP_ABOVE_DOWN} of (fiber, strand) cells with >= {MIN_ROWS_PER_CELL} windows, per strand",
                     "pass": all(t3[n]["pass"] for n in STRANDS.values()), "by_strand": t3},
    "T4 downstream": {"criterion": f"absolute strand gap in val3 AUROC < {MAX_STRAND_GAP} in every cell (logit column)", "pass": all(d["pass"] for d in t4.values()), "by_cell": t4},
}
stats = {
    "hypothesis": "every m6A row pairs each base with its own kinetics in the direction of the polymerase pass, in both strand populations",
    "verdict": "PASS" if all(t["pass"] for t in tests.values()) else "FAIL",
    "sources": {"store": str(STORE.relative_to(ROOT)), "source": str(SOURCE.relative_to(ROOT)), "sidecar": str(SIDECAR.relative_to(ROOT)),
                "frame": "train-m6A-calling m6a_calling/m6adata.py lines 441 to 445 and 624 to 643"},
    "sample": {"leaf": LEAF, "shards": picked, "rows": int(len(rows)), "rows_by_strand": {STRANDS[s]: int((strand == s).sum()) for s in STRANDS},
               "fibers": int(len(fibers)), "window": "shard offsets 8 .. 22, centre T at window index 7, centre row and column excluded"},
    "tests": tests,
    "eta2_matrix": matrices,
}
(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print(f"verdict {stats['verdict']}: " + ", ".join(f"{name} {'PASS' if t['pass'] else 'FAIL'}" for name, t in tests.items()))
print(f"wrote {OUT}/stats.json and per_fiber.parquet")
