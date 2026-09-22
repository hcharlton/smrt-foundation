"""Physical tests of the two strand views: does every stored row pair each base with its own kinetics?

IPD depends on the local sequence, so in an aligned row the IPD at position t is explained by the bases
at t-4 .. t+1 and not by those at t+2 .. t+4. That holds in the forward view and, because the chemistry
is the same on both strands, in the reverse view read 5' to 3'. The writers under test build the views;
the tests assert the physics, not the writers' slicing (docs/indexing_bug_v3.md, section 10). Each
fixture is parametrized over the writer module and built through its command line, which is the
contract the gwf templates use, so a new writer is tested by adding its module name to a list below.

Defect A (CpG writer, second flip of ri / rp): the odd rows' kinetics are mirrored inside the window.
Defect B (bam_to_zarr on an aligned BAM): reverse-mapped reads store SEQ reverse-complemented next to
native-orientation tags. Defect C (SSL writer, same-index flip): the odd rows pair a stretch of sequence
with the kinetics of another stretch. On the writers of 2026-09-19 the CpG test fails on the odd rows
(A), the zarr test fails on every reverse-mapped record (B) and the SSL test fails three of the four
(view, mapping strand) cells (B and C); the layout test passes. The v3 writers pass. The old writers stay
listed as strict expected failures (the test runs and must fail) until they move to archive/; the pairing
test shows the v2 and v3 CpG stores differ only in the odd rows' kinetics, reversed.

Fixtures: data/00_raw/labeled/unmethylated_subset.bam (995 unaligned reads, no modification signal,
88,050 CpG windows per view) and the first 1,000 records of data/00_raw/unlabeled/da1_subset_10k.bam
(coordinate-sorted, about half reverse-mapped, one supplementary record). About 3 min.

    python -m pytest tests/test_strand_views.py -v
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pysam
import pytest
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/data.yaml"
UNMETH_BAM = "data/00_raw/labeled/unmethylated_subset.bam"
ALIGNED_BAM, N_ALIGNED = "data/00_raw/unlabeled/da1_subset_10k.bam", 1000

# Writers under test. A module listed here must accept the flags its gwf template passes (templates.py:
# zarr_conversion, memmap_conversion, memmap_cpg_conversion) and write the same layout as the others.
ZARR_WRITERS = ["scripts.bam_to_zarr", "scripts.bam_to_zarr_v3"]
SSL_WRITERS = ["scripts.zarr_to_memmap_instanceNorm", "scripts.zarr_to_memmap_v3"]
CPG_WRITERS = ["scripts.zarr_to_methyl_memmap_v2", "scripts.zarr_to_methyl_memmap_v3"]
CPG_ZARR_WRITER = "scripts.bam_to_zarr_v3"  # the CpG BAMs are unaligned, so every zarr writer gives the same store
DEFECTIVE = {  # the writers of 2026-09-19 and the defect their output carries (docs/indexing_bug_v3.md)
    "scripts.bam_to_zarr": "defect B", "scripts.zarr_to_memmap_instanceNorm": "defect C",
    "scripts.zarr_to_methyl_memmap_v2": "defect A"}

CONTEXT, SHARD_SIZE, WINDOW = 4096, 16384, 32
CG = (15, 16)  # the CpG inside the 32-base window: fixed bases, no variance to explain
OFFSETS, UPSTREAM, DOWNSTREAM = range(-4, 5), (-4, -3, -2), (2, 3, 4)
MIN_CPG_LOCAL_OVER_MIRROR = 2.0  # measured on this fixture: forward view 7.1, mirrored reverse view 0.17
MIN_SSL_UPSTREAM_OVER_DOWNSTREAM = 3.0  # measured: aligned cells 8.7 to 12.3, defective cells 0.1 to 1.2
KINETICS = ("fi", "fp", "ri", "rp")
COMP = np.array([3, 2, 1, 0, 4])


def run(module, *args):
    """Run a writer through its command line from the repo root, as the gwf templates do."""
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, check=True, capture_output=True, text=True)


def expect_defect(request, *fixtures):
    """Mark the running test as a strict expected failure when a fixture was built by a known-defective writer;
    the test still runs, so its assertion message shows the defect on the old output."""
    reasons = [f"{m}: {DEFECTIVE[m]}" for f in fixtures for m in [request.node.callspec.params[f]] if m in DEFECTIVE]
    if reasons:
        request.applymarker(pytest.mark.xfail(strict=True, reason="; ".join(reasons)))


@pytest.fixture(scope="session")
def encode():
    token_map = yaml.safe_load(open(ROOT / CONFIG))["data"]["token_map"]
    table = np.full(128, token_map["N"], dtype=np.uint8)
    for base, token in token_map.items():
        table[ord(base)] = token
    return lambda seq: table[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]


def records(bam_path, n, encode, primary_only):
    """(is_reverse, native sequence) of the first n records a writer keeps: all four kinetics tags present with
    the sequence's length (empty strands are dropped) and, for the correct rule, primary records only."""
    kept = []
    with pysam.AlignmentFile(str(ROOT / bam_path), "rb", check_sq=False) as bam:
        for i, read in enumerate(bam):
            if i >= n:
                break
            if primary_only and (read.is_secondary or read.is_supplementary):
                continue
            if not all(read.has_tag(t) and len(read.get_tag(t)) == len(read.query_sequence) for t in KINETICS):
                continue
            kept.append((read.is_reverse, encode(read.get_forward_sequence())))
    return kept


def zarr_reads(path):
    """One (L, n_features) uint8 array per read, and the column index of each feature."""
    root = zarr.open(str(path), mode="r")
    indptr, data = root["indptr"][:], np.asarray(root["data"][:])
    cols = {f: i for i, f in enumerate(root.attrs["features"])}
    return [data[indptr[j]:indptr[j + 1]] for j in range(len(indptr) - 1)], cols


def matched_records(reads, encode):
    """The BAM records behind the zarr reads, positionally, under whichever keep rule reproduces the count."""
    for primary_only in (True, False):
        kept = records(ALIGNED_BAM, N_ALIGNED, encode, primary_only)
        if len(kept) == len(reads):
            return kept, primary_only
    raise AssertionError(f"{len(reads)} zarr reads match no keep rule on the first {N_ALIGNED} records")


class Profile:
    """eta2 of log IPD at t by the base at t + d, pooled over every segment added, for d in OFFSETS."""

    def __init__(self):
        self.n, self.s, self.q = {d: np.zeros(4) for d in OFFSETS}, {d: np.zeros(4) for d in OFFSETS}, {d: 0.0 for d in OFFSETS}

    def add(self, tok, ipd):
        for d in OFFSETS:
            a, b = max(0, -d), len(tok) - max(0, d)
            base, v = tok[a + d:b + d], ipd[a:b]
            ok = base < 4
            self.n[d] += np.bincount(base[ok], minlength=4)[:4]
            self.s[d] += np.bincount(base[ok], weights=v[ok], minlength=4)[:4]
            self.q[d] += float((v[ok] ** 2).sum())

    def eta2(self, d):
        n, s = self.n[d], self.s[d]
        m, has = s.sum() / n.sum(), n > 0
        return float((n[has] * (s[has] / n[has] - m) ** 2).sum() / (self.q[d] - n.sum() * m * m))

    def upstream_over_downstream(self):
        return np.mean([self.eta2(d) for d in UPSTREAM]) / np.mean([self.eta2(d) for d in DOWNSTREAM])


def eta2_matrix(tok, ipd):
    """E[k, k'] = eta2 of log IPD at window position k by the base at position k'."""
    E = np.zeros((WINDOW, WINDOW))
    for k in range(WINDOW):
        if k in CG:
            continue
        for kp in range(WINDOW):
            ok = tok[:, kp] < 4
            v, g = ipd[ok, k], tok[ok, kp]
            n, s, m = np.bincount(g, minlength=4)[:4], np.bincount(g, weights=v, minlength=4)[:4], v.mean()
            has = n > 0
            E[k, kp] = (n[has] * (s[has] / n[has] - m) ** 2).sum() / ((v - m) ** 2).sum()
    return E


def local_over_mirror(E):
    """Mass of E on the local band k' - k in [-4, 1] against the mirror band k + k' in [27, 32]."""
    k, kp = np.indices(E.shape)
    local, mirror = (kp - k >= -4) & (kp - k <= 1), (k + kp >= 27) & (k + kp <= 32)
    rows, both = ~np.isin(k, CG), local & mirror
    return E[local & ~both & rows].mean() / E[mirror & ~both & rows].mean()


# --- fixtures -----------------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def unmeth_zarr(tmp_path_factory):
    out = tmp_path_factory.mktemp("unmeth") / "unmeth.zarr"
    run(CPG_ZARR_WRITER, "--input_path", UNMETH_BAM, "--n_reads", 0, "--output_path", out, "--config", CONFIG)
    return out


@pytest.fixture(scope="session")
def cpg_rows_all(unmeth_zarr, tmp_path_factory):
    """Per CpG writer: every window of every split, float32 (N, 32, 4); rows alternate forward view, reverse view."""
    rows = {}
    for writer in CPG_WRITERS:
        out = tmp_path_factory.mktemp("cpg") / "cpg.memmap"
        run(writer, "--input_path", unmeth_zarr, "--output_path", out, "--config_path", CONFIG,
            "--shard_size", 4 * 2**20, "--max_shards", 0, "--context", WINDOW,
            "--val1_pct", 0.1, "--val2_pct", 0.1, "--val3_pct", 0.1, "--seed", 42)
        shards = [p for split in ("train", "val1", "val2", "val3") for p in sorted((out / split).glob("shard_*.npy"))]
        rows[writer] = np.concatenate([np.load(p).astype(np.float32) for p in shards])
    return rows


@pytest.fixture(scope="session", params=CPG_WRITERS)
def cpg_rows(request, cpg_rows_all):
    return cpg_rows_all[request.param]


@pytest.fixture(scope="session", params=ZARR_WRITERS)
def aligned_zarr(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("aligned") / "aligned.zarr"
    run(request.param, "--input_path", ALIGNED_BAM, "--n_reads", N_ALIGNED, "--output_path", out, "--config", CONFIG)
    return out


@pytest.fixture(scope="session", params=SSL_WRITERS)
def aligned_memmap(request, aligned_zarr, tmp_path_factory):
    out = tmp_path_factory.mktemp("ssl") / "aligned_raw.memmap"
    run(request.param, "--input_path", aligned_zarr, "--output_path", out, "--config_path", CONFIG,
        "--shard_size", SHARD_SIZE, "--max_shards", 0, "--context", CONTEXT,
        "--fwd_features", "seq", "fi", "fp", "--rev_features", "seq", "ri", "rp", "--reverse_complement")
    return out


# --- tests --------------------------------------------------------------------------------------------

def test_cpg_reverse_view_is_locally_aligned(request, cpg_rows):
    """Defect A. In both views the IPD at k is explained by the bases near k, not near the mirror position 31 - k."""
    expect_defect(request, "cpg_rows")
    tok, ipd = cpg_rows[:, :, 0].astype(int), np.log1p(cpg_rows[:, :, 1])
    views = {"forward view (even rows)": slice(0, None, 2), "reverse view (odd rows)": slice(1, None, 2)}
    ratio = {view: local_over_mirror(eta2_matrix(tok[sl], ipd[sl])) for view, sl in views.items()}
    assert all(r >= MIN_CPG_LOCAL_OVER_MIRROR for r in ratio.values()), (
        f"local / mirror eta2 mass per view {ratio}, threshold {MIN_CPG_LOCAL_OVER_MIRROR}: a view below 1 has "
        f"its kinetics mirrored inside the window (defect A)")


def test_zarr_sequence_is_native(request, aligned_zarr, encode):
    """Defect B. The zarr holds every read as sequenced (get_forward_sequence), primary records only."""
    expect_defect(request, "aligned_zarr")
    reads, cols = zarr_reads(aligned_zarr)
    kept, primary_only = matched_records(reads, encode)
    wrong = [rev for (rev, native), read in zip(kept, reads) if not np.array_equal(read[:, cols["seq"]], native)]
    assert primary_only and not wrong, (
        f"{'' if primary_only else 'secondary or supplementary records kept; '}{len(wrong)} of {len(reads)} "
        f"sequences differ from get_forward_sequence(), {sum(wrong)} of them reverse-mapped (defect B)")


def test_ssl_views_by_mapping_strand(request, aligned_zarr, aligned_memmap, encode):
    """Defects B and C. Both views of both mapping strands show the upstream dependency profile."""
    expect_defect(request, "aligned_zarr", "aligned_memmap")
    reads, cols = zarr_reads(aligned_zarr)
    kept, _ = matched_records(reads, encode)
    rows = np.concatenate([np.load(p, mmap_mode="r") for p in sorted(aligned_memmap.glob("shard_*.npy"))])
    cells, row = {}, 0
    for (rev, _), read in zip(kept, reads):
        strand = "reverse-mapped" if rev else "forward-mapped"
        for s in range(math.ceil(len(read) / CONTEXT)):
            pair, row = np.asarray(rows[row:row + 2], dtype=np.float32), row + 2
            if (s + 1) * CONTEXT > len(read):
                continue  # full segments only
            for view, r in (("even rows (forward view)", pair[0]), ("odd rows (reverse view)", pair[1])):
                cells.setdefault((view, strand), Profile()).add(r[:, 0].astype(int), np.log1p(r[:, 1]))
    assert row == len(rows), "two rows per segment, segments in read order"
    ratio = {cell: p.upstream_over_downstream() for cell, p in sorted(cells.items())}
    assert all(r >= MIN_SSL_UPSTREAM_OVER_DOWNSTREAM for r in ratio.values()), (
        f"upstream / downstream eta2 per (view, mapping strand) {ratio}, threshold {MIN_SSL_UPSTREAM_OVER_DOWNSTREAM}: "
        f"a cell near 1 pairs sequence with unrelated kinetics (defect B on the even rows of reverse-mapped reads, "
        f"defect C on the odd rows), a cell below 1 is the mirrored arrangement")


def test_ssl_layout(aligned_memmap):
    """Shard layout: float16 (rows, 4096, 4), odd row = reverse complement of the even row before it, same padding."""
    rows = np.load(sorted(aligned_memmap.glob("shard_*.npy"))[0], mmap_mode="r")
    assert rows.dtype == np.float16 and rows.shape[1:] == (CONTEXT, 4)
    for r in range(0, min(200, len(rows)), 2):
        even, odd = np.asarray(rows[r]), np.asarray(rows[r + 1])
        n = int((even[:, 3] == 0).sum())
        assert n > 0 and np.array_equal(odd[:, 3], even[:, 3])
        assert np.array_equal(odd[:n, 0].astype(int), COMP[even[:n, 0].astype(int)][::-1])



def test_cpg_v3_rows_pair_with_v2(cpg_rows_all):
    """The v3 CpG store has the same rows in the same order as the v2 store; only the odd rows' kinetics differ, and
    they are the v2 values reversed inside the window (so every replicate chunk keeps its membership)."""
    v2, v3 = "scripts.zarr_to_methyl_memmap_v2", "scripts.zarr_to_methyl_memmap_v3"
    if v2 not in cpg_rows_all or v3 not in cpg_rows_all:
        pytest.skip("needs both CpG writers")
    old, new = cpg_rows_all[v2], cpg_rows_all[v3]
    assert old.shape == new.shape
    assert np.array_equal(old[0::2], new[0::2]), "forward views must be identical"
    assert np.array_equal(old[1::2, :, [0, 3]], new[1::2, :, [0, 3]]), "reverse-view sequence and mask must be identical"
    assert np.array_equal(old[1::2, ::-1, 1:3], new[1::2, :, 1:3]), "reverse-view kinetics must be the v2 values reversed"


def test_ssl_rows_equal_the_construction(request, aligned_zarr, aligned_memmap):
    """Element-exact guard for the SSL writer, added once the construction had passed the physical tests: every even row
    is [seq, fi, fp][start:end] and every odd row is [rc(seq[start:end])[::-1], ri[L-end:L-start], rp[L-end:L-start]],
    pad channel 1 beyond the segment, for first, middle and partial last segments. Catches off-by-one and column swaps,
    which the pooled statistics cannot see."""
    expect_defect(request, "aligned_memmap")
    reads, cols = zarr_reads(aligned_zarr)
    rows = np.concatenate([np.load(p, mmap_mode="r") for p in sorted(aligned_memmap.glob("shard_*.npy"))])
    row, bad = 0, 0
    for read in reads:
        L = len(read)
        seq, fi, fp, ri, rp = (read[:, cols[k]].astype(np.float32) for k in ("seq", "fi", "fp", "ri", "rp"))
        for s in range(math.ceil(L / CONTEXT)):
            a, b = s * CONTEXT, min((s + 1) * CONTEXT, L)
            even, odd = np.asarray(rows[row], dtype=np.float32), np.asarray(rows[row + 1], dtype=np.float32)
            row += 2
            n = b - a
            expected_even = np.stack([seq[a:b], fi[a:b], fp[a:b]], 1)
            expected_odd = np.stack([COMP[seq[a:b].astype(int)][::-1], ri[L - b:L - a], rp[L - b:L - a]], 1)
            bad += not (np.array_equal(even[:n, :3], expected_even) and np.array_equal(odd[:n, :3], expected_odd)
                        and (even[:n, 3] == 0).all() and (odd[:n, 3] == 0).all() and (even[n:, 3] == 1).all() and (odd[n:, 3] == 1).all())
    assert row == len(rows) and bad == 0, f"{bad} segments differ from the construction (defect C, or an off-by-one)"
