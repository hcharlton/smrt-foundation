"""Physical tests of the strand views of the m6A store: does every row pair each base with its own kinetics?

The m6A twin of tests/test_strand_views.py. The shards are a positional copy of the fibertools training windows
(tests/test_npy_to_m6a_memmap.py covers the copy), so what is under test is the frame those windows were cut in:
strand 0 rows come from a T in the read (sequence as read, fi / fp), strand 1 rows from an A (sequence reverse
complemented, ri / rp). The property is the chemistry: IPD at t is explained by the bases at t - 4 .. t + 1 and
not by those at t + 2 .. t + 4, on both strands. Same statistics and thresholds as the 5mC tests, on the 15-base
window (shard offsets 8 .. 22, centre T at window index 7, excluded as IPD position and as base position).

There is no writer to parametrize and no BAM behind the windows, so the defective case is built from the same
rows: their kinetics mirrored inside the window (what defect A writes) and permuted over rows (sequence
decoupled from kinetics, what defect B leaves). Those are strict expected failures: the assertion runs and must
fail, which shows the tests can see the defects in this window geometry.

Rows: 4 neg/train shards evenly spaced over the leaf (negatives carry no modification signal), strand per row
from the source's strands.npy through the sidecar. Skips when the store or the source is absent. About 30 s.

    python -m pytest tests/test_m6a_strand_views.py -v
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/01_processed/val_sets/m6a_2_2.memmap"
SOURCE = ROOT / "data/00_raw/labeled/m6a/PS00109_2_npy"
LEAF, N_SHARDS = "neg/train", 4
LO, HI, CENTRE, W = 8, 23, 7, 15
UPSTREAM, DOWNSTREAM = (-4, -3, -2), (2, 3, 4)
MIN_LOCAL_OVER_MIRROR = 2.0  # tests/test_strand_views.py, CpG windows
MIN_UPSTREAM_OVER_DOWNSTREAM = 3.0  # tests/test_strand_views.py, pretraining segments
STRANDS = {0: "strand 0 (T in the read)", 1: "strand 1 (A in the read)"}
KINETICS = ["as stored",
            pytest.param("mirrored in the window", marks=pytest.mark.xfail(strict=True, reason="control: defect A")),
            pytest.param("permuted over rows", marks=pytest.mark.xfail(strict=True, reason="control: defect B"))]


def eta2(v, g):
    """Share of the variance of v explained by the 4-level grouping g."""
    n, s, m = np.bincount(g, minlength=4)[:4], np.bincount(g, weights=v, minlength=4)[:4], v.mean()
    has = n > 0
    return float((n[has] * (s[has] / n[has] - m) ** 2).sum() / ((v - m) ** 2).sum())


def local_over_mirror(tok, ipd):
    """Mean eta2 of IPD[k] by base[k'] on the local band k' - k in [-4, 1] over the mirror band k + k' in [10, 15]."""
    E = np.array([[eta2(ipd[:, k], tok[:, kp]) for kp in range(W)] for k in range(W)])
    k, kp = np.indices(E.shape)
    local, mirror = (kp - k >= -4) & (kp - k <= 1), (k + kp >= 2 * CENTRE - 4) & (k + kp <= 2 * CENTRE + 1)
    keep = (k != CENTRE) & (kp != CENTRE) & ~(local & mirror)
    return float(E[local & keep].mean() / E[mirror & keep].mean())


def upstream_and_downstream(tok, ipd):
    """Mean over the offsets of the pooled eta2 of IPD[k] by base[k + d], upstream and downstream."""
    def pooled(d):
        ks = [k for k in range(W) if k != CENTRE and k + d != CENTRE and 0 <= k + d < W]
        return eta2(np.concatenate([ipd[:, k] for k in ks]), np.concatenate([tok[:, k + d] for k in ks]))
    return float(np.mean([pooled(d) for d in UPSTREAM])), float(np.mean([pooled(d) for d in DOWNSTREAM]))


@pytest.fixture(scope="session")
def m6a_rows():
    """(tokens, log1p IPD, strand) of the sampled negative windows."""
    sidecar, strands = STORE / "reference_scores.parquet", SOURCE / "strands.npy"
    if not (sidecar.exists() and strands.exists() and (STORE / LEAF).is_dir()):
        pytest.skip("m6a_2_2.memmap, its sidecar or the source strands.npy is absent")
    files = sorted((STORE / LEAF).glob("shard_*.npy"))
    picked = [int(i) for i in np.linspace(0, len(files) - 1, N_SHARDS).round()]
    side = (pl.scan_parquet(sidecar).filter((pl.col("leaf") == LEAF) & pl.col("shard").is_in(picked))
            .select("source_row", "shard", "shard_row").sort("shard", "shard_row").collect())
    rows = np.concatenate([np.asarray(np.load(files[i], mmap_mode="r"), dtype=np.float32) for i in picked])
    assert len(rows) == side.height
    strand = np.asarray(np.load(strands, mmap_mode="r")[side["source_row"].to_numpy()])
    return rows[:, LO:HI, 0].astype(int), np.log1p(rows[:, LO:HI, 1]), strand


@pytest.fixture(params=KINETICS)
def views(request, m6a_rows):
    """Per strand (tokens, IPD), with the kinetics as stored or as a defect would have left them."""
    tok, ipd, strand = m6a_rows
    if request.param == "mirrored in the window":
        ipd = ipd[:, ::-1]
    if request.param == "permuted over rows":
        ipd = ipd[np.random.default_rng(0).permutation(len(ipd))]
    return {name: (tok[strand == s], ipd[strand == s]) for s, name in STRANDS.items()}


def test_m6a_layout(m6a_rows):
    """Window at offsets 8 .. 22 with the centre T, both strands present in near-equal numbers."""
    tok, _, strand = m6a_rows
    assert (tok[:, CENTRE] == 3).all() and tok.max() <= 3
    assert set(np.unique(strand)) == {0, 1} and 0.45 < strand.mean() < 0.55


def test_m6a_strands_are_locally_aligned(views):
    """Defect A. On both strands the IPD at k is explained by the bases near k, not near the mirror position 14 - k."""
    ratio = {name: local_over_mirror(tok, ipd) for name, (tok, ipd) in views.items()}
    assert all(r >= MIN_LOCAL_OVER_MIRROR for r in ratio.values()), (
        f"local / mirror eta2 mass per strand {ratio}, threshold {MIN_LOCAL_OVER_MIRROR}: a strand below 1 has its "
        f"kinetics mirrored inside the window")


def test_m6a_offset_profile_is_upstream(views):
    """Defects A and B. On both strands the bases at -4 .. -2 explain the IPD and those at +2 .. +4 do not."""
    floor = {name: 3 / (len(tok) * (W - 5)) for name, (tok, _) in views.items()}
    profile = {name: upstream_and_downstream(tok, ipd) for name, (tok, ipd) in views.items()}
    assert all(up >= MIN_UPSTREAM_OVER_DOWNSTREAM * down and up >= 10 * floor[name] for name, (up, down) in profile.items()), (
        f"(upstream, downstream) eta2 per strand {profile}, threshold {MIN_UPSTREAM_OVER_DOWNSTREAM} and ten times "
        f"the sampling floor {floor}: a strand without upstream mass has no sequence-to-kinetics correspondence")


def test_fibertools_reverse_window_is_the_reverse_view():
    """The slicing of train-m6A-calling (m6adata.py lines 444 and 629 to 634) equals the reverse view of
    docs/indexing_bug_v3.md section 2 on a read whose tags are in PacBio order (ri[j] belongs to position L - 1 - j)."""
    rng = np.random.default_rng(0)
    L, p, extend = 200, 120, 7
    seq = rng.integers(0, 4, L)
    seq[p] = 0  # an A in the read: strand 1
    kinetics_at_position = rng.integers(0, 256, L)  # reverse-pass kinetics of the base pair at each read position
    ri = kinetics_at_position[::-1]                 # as stored in the BAM
    a, b = p - extend, p + extend + 1

    r_ip = ri[::-1]                                 # their line 444
    theirs_kinetics = r_ip[a:b][::-1]               # their line 629
    theirs_sequence = (3 - seq[a:b])[::-1]          # their lines 631 to 634: complement, reversed

    assert np.array_equal(theirs_sequence, (3 - seq[a:b])[::-1])
    assert np.array_equal(theirs_kinetics, ri[L - b:L - a])  # section 2: ri[L-b : L-a] as stored, no flip
    assert theirs_sequence[extend] == 3                      # the centre of the stored window is T
    assert np.array_equal(theirs_kinetics, kinetics_at_position[a:b][::-1])  # element m belongs to position b - 1 - m
