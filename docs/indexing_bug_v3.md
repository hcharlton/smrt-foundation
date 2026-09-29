# Reverse-strand indexing bug, third iteration (v3)

*Found 2026-09-17. Nothing is fixed yet: no code changed, no data rebuilt, no run repeated.*
*Verified independently 2026-09-19 (Phase 0 of the fix plan, `~/.claude/plans/pasted-content-id-7305-make-a-graceful-shore.md`);*
*the corrections of that check are marked "2026-09-19" in place. Physical tests: `tests/test_strand_views.py`.*
*Evidence: `analysis/strand_view_alignment/` (check.py, stats.json), `analysis/5mc_latent_pca/`.*

Plan for fix: ~/.claude/plans/pasted-content-id-7305-make-a-graceful-shore.md

## 1. Summary

The reverse-strand view is built wrongly in both data stores, by three separate defects:

| | defect | file | effect |
|---|---|---|---|
| A | second flip of `ri` / `rp` in the CpG writer | `scripts/zarr_to_methyl_memmap_v2.py:136-139` | in every reverse-view CpG window (every odd shard row) the kinetics are mirrored inside the window: the value under base k belongs to base 31 - k |
| B | mapping strand ignored when reading aligned BAMs | `scripts/bam_to_zarr.py:51-52` | for reverse-mapped reads (about half of every unlabelled BAM) the zarr holds a reverse-complemented sequence next to native-orientation kinetics |
| C | sequence and `ri` flipped by the same index in the SSL writer | `scripts/zarr_to_memmap_instanceNorm.py:155` | the v1 bug, never fixed here: the reverse view pairs a stretch of sequence with the kinetics of a different stretch of the read |

B and C together mean that in the pretraining corpus every read has sequence-to-kinetics
correspondence in exactly one of its two views, so about half of all pretraining rows
carried kinetics unrelated to the sequence shown. A means that on the 5mC benchmark the
pretrained encoder transfers on the forward view only:

| val3 AUROC | all rows | forward view (even rows) | reverse view (odd rows) |
|---|---|---|---|
| from scratch d768, 1k | 0.613 | 0.613 | 0.612 |
| frozen SSL d768, 1k | 0.703 | 0.784 | 0.599 |
| SSL fine-tuned d768, 1k | 0.705 | 0.792 | 0.591 |
| logistic, one model for both views, 1k | 0.609 | 0.612 | 0.606 |
| logistic, one model per view, 1k | n/a | 0.656 | 0.655 |
| from scratch d768, 8M | 0.883 | 0.893 | 0.873 |
| SSL fine-tuned d768, 8M | 0.890 | 0.905 | 0.874 |
| logistic, one model for both views, 8M | 0.707 | 0.713 | 0.702 |
| logistic, one model per view, 8M | n/a | 0.788 | 0.777 |

Networks: rep-0 prediction dumps, the first 100k val3 rows per class. Logistic
(`analysis/5mc_raw_logistic`, kinetics + one-hot sequence): mean over replicates, the first
500k val3 rows per class, a superset of the dump rows. "One model per view" is trained on
the rows of one view of the same label chunk (half the rows) and scored on that view. Full
ladder in section 9.1.

From scratch is symmetric because a network trained on labels learns any fixed convention,
including a mirrored one. A linear model cannot: it has one weight per window position and
no way to condition on the view, so a single model has to compromise between the forward
footprint and its mirror image, and it gains 0.05 to 0.08 AUROC when each view gets its own
model (section 9.1). That is also why the bug survived two rounds of validation
(section 4). Every endpoint reported so far is the average of the two views.

## 2. Conventions and the correct construction

A read of length L with sequence S[0 .. L-1] in the orientation it was sequenced (native,
forward strand). PacBio per-base tags:

- `fi[i]`, `fp[i]`: forward-strand kinetics, aligned with S[i].
- `ri[j]`, `rp[j]`: reverse-strand kinetics, stored in reverse-strand order: `ri[j]` belongs
  to the base pair at forward position L - 1 - j. `bam_to_zarr.py:48` stores tags
  untouched, so the zarr keeps this order. (Stated the same way in
  `scripts/zarr_to_memmap_fwdrev.py:17-19` and in methodology 2026-05.)

The reverse view of the stretch [a, b) of the read is the reverse strand read 5' to 3':

    position k of the view:   base      = comp(S[b - 1 - k])          forward position b - 1 - k
                              kinetics  = ri at that base pair
                                        = ri[L - 1 - (b - 1 - k)]
                                        = ri[L - b + k]

so the correct reverse view is

    sequence  = comp(S[a:b])[::-1]
    kinetics  = ri[L-b : L-a], rp[L-b : L-a]        # as stored, NO flip

The slice `ri[L-b : L-a]` is already in the order of the reverse-complemented sequence:
its element m belongs to forward position b - 1 - m, and so does element m of
`comp(S[a:b])[::-1]`.

This arithmetic assumes the zarr holds S and the tags in the same (native) orientation.
That holds for unaligned BAMs and fails for reverse-mapped reads of an aligned BAM
(defect B).

**Verified on data (2026-09-19).** On 500 records of `da1_subset_10k.bam` (zarr and memmap built
with the current writers in a scratch directory), pooled eta2 of log IPD[t] by base[t + d] over full
4096-base segments, "upstream" = mean over d = -4 .. -2, "downstream" = mean over d = +2 .. +4, per
mapping strand:

| view construction | forward-mapped: up / down / ratio | reverse-mapped: up / down / ratio |
|---|---|---|
| forward view, stored seq (today) | 0.0084 / 0.0009 / 9.1 | 0.00003 / 0.00003 / 1.0 (B) |
| forward view, native seq (B fixed) | 0.0084 / 0.0009 / 9.1 | 0.0087 / 0.0010 / 8.7 |
| reverse view, native seq, `ri[L-b:L-a]` no flip (this section) | 0.0069 / 0.0006 / 12.3 | 0.0073 / 0.0008 / 9.8 |
| reverse view, native seq, that slice flipped (v2, legacy) | 0.00002 / 0.00002 / 0.9 | 0.00007 / 0.00007 / 1.1 |
| reverse view, native seq, same-index flip (v1, SSL writer) | 0.00001 / 0.00001 / 1.2 | 0.00005 / 0.00006 / 0.9 |
| reverse view, today's writer on the stored seq (C on B) | 0.00001 / 0.00001 / 1.2 | 0.0007 / 0.0071 / 0.1 (mirrored) |

The construction above gives the reverse view the forward view's profile for both mapping strands
(forward view 0.0115 0.0091 0.0045 0.0052 0.0008 0.0084 | 0.0024 0.0001 0.0003 at d = -4 .. +4;
reverse view 0.0092 0.0074 0.0042 0.0061 0.0008 0.0070 | 0.0013 0.0001 0.0003). Both flipped
variants are noise. Today's writer reproduces the cross-tab of section 7.

### 2.1 What the PacBio format specification says

Source: PacBio BAM format specification 13.0, sections "Use of read tags for HiFi
per-read-base kinetic information" and "Alignment: the contract for a mapper"
(https://pacbiofileformats.readthedocs.io/en/13.0/BAM.html, retrieved 2026-09-17).

**Order of the reverse tags.** "Forward is defined and stored with respect to the orientation
represented in `SEQ` and is considered to be the native orientation. Reverse tags are stored
in the opposite direction, e.g. from the last base to the first. As with other
PacBio-specific tags, aligners will not re-orient these fields." The specification's
example, shown as stored in the BAM:

    Original                                          Clipped to [1, 4)
      SEQ:  A   A   C   C   G   T   T   A   G   C       SEQ:  A   C   C
    fi/fp: f0, f1, f2, f3, f4, f5, f6, f7, f8, f9     fi/fp: f1, f2, f3
    ri/rp: r9, r8, r7, r6, r5, r4, r3, r2, r1, r0     ri/rp: r3, r2, r1

The subscript is the SEQ position the value belongs to. That is the only reading the
clipped block allows: if the subscript were the reverse strand's own index, the stored
array would be index-aligned with SEQ and clipping to [1, 4) would keep stored elements
1 .. 3, that is r8, r7, r6, not r3, r2, r1. So stored element m belongs to SEQ position
L - 1 - m, which is the convention of section 2, and the specification's clip of [1, 4) is
stored elements [6, 9) = [L - end, L - start): the slice the legacy parquet and v2 take.

What the example then shows about the two frames, for the clipped read:

| frame | sequence | reverse kinetics | pairing |
|---|---|---|---|
| reverse frame (a reverse view) | reverse complement of A C C = G G T, from SEQ positions 3, 2, 1 | r3, r2, r1 as stored | aligned: no flip needed |
| forward frame (the fwdrev writers) | A C C, SEQ positions 1, 2, 3 | r1, r2, r3 = the stored slice flipped | aligned |
| v2 and the legacy dataset | G G T, SEQ positions 3, 2, 1 | r1, r2, r3 = the stored slice flipped | r1 under the base of position 3: mirrored (defect A) |
| SSL writer, same-index flip of [1, 4) | G G T | stored elements 3, 2, 1 = r6, r7, r8 | values of another stretch of the read (defect C) |

**Aligned BAMs.** "An aligner is expected to accept BAM input and produce aligned BAM output,
where each aligned BAM record in the output preserves intact all tags present in the
original record. The aligner should not attempt to orient or complement any of the tags.
(Note that this contrasts with the handling of SEQ and QUAL, which are mandated by the
BAM/SAM specification to be (respectively) reverse-complemented, and reversed, for reverse
strand alignments.)" And in the kinetics section: "Unlike `SEQ` and `QUAL`, aligners will
not orient these tags." Defect B is therefore documented behaviour of the format, and
restoring a common orientation is the consumer's job. The measured cross-tab of section 7
(forward-mapped reads: even view 0.933; reverse-mapped reads: odd view 0.968) is what the
contract predicts. It also gives an equivalent way to state the fix: relative to the
STORED sequence of a reverse-mapped read, the roles swap, `ri` / `rp` are index-aligned with
SEQ and `fi` / `fp` run from the last base to the first. Restoring native orientation
(section 6) is the simpler of the two and keeps "forward" meaning "as sequenced" for every
read.

**Other requirements of that section, checked against the pipeline.**

- "Flanking zeroes in kinetics arrays should be ignored for the respective strand." The
  pipeline does not mask them (a zero enters as a real value). Measured on the first 3,000
  reads of each BAM: 2.3 percent of pretraining reads and 1.3 to 1.5 percent of 5mC reads
  have any flanking zero, typically a single position (median 1; 7 for `ri` in the
  pretraining BAM), a share of all kinetics positions that rounds to 0.0000. Zeros inside
  the covered stretch: 0.0002 to 0.0008 of positions. Not material; a mask would be the
  correct handling.
- Empty kinetics lists for a filtered-out orientation: `bam_to_zarr.py` already drops such
  reads (length check). Corrected 2026-09-19: such reads exist. In the first 20,000 yoran
  records `rn` = 0 in 395 (2.0 percent), `fn` = 0 in 138 (0.7 percent), both in 28; the 505
  records with an empty list (2.5 percent) are the ones the length check drops.
  `da1_subset_10k.bam`: 6 records (`rn` = 0). The 5mC subsets: none. The drop is right (no
  reverse view without reverse kinetics); a test that replays the BAM against the zarr must
  apply the same rule.
- `fn` and `rn` are integers per read (number of complete passes), not per-base arrays;
  `configs/data.yaml:17` lists them under `per_base_tags`. Not examined further.
- "The IPD (interpulse duration) value associated with a base is the number of frames
  preceding its incorporation, while the PW (pulse width) is the number of frames during its
  incorporation": as the Methods state. The stored values are codec V1 codes (0 to 255), and
  the pipeline normalises the code (log1p, z-score) without decoding to frames. Monotone,
  so harmless for ranking; the Methods should say codec values.

## 3. History: what each version did

| version | code | base shown at k comes from forward position | kinetics at k come from forward position | verdict |
|---|---|---|---|---|
| v1 | `archive/zarr_to_methyl_memmap.py:134` (`np.flip(read_rev, axis=0)` on the whole read, then window extraction) | L - 1 - p | p | kinetics from the mirror-image location of the molecule: no site information |
| legacy parquet | `archive/legacy_dataset_script_unmodified.py:102-113` | (stores forward S[a:b]) | `ri[L-b : L-a]`, element m from b - 1 - m | correct slice, reverse-strand order |
| legacy dataset | `smrt_foundation/dataset.py:584-585` (`torch.flip` of the complemented sequence AND of `kin_t[:, 2:4]`) | b - 1 - k | a + k | mirrored inside the window |
| v2 | `scripts/zarr_to_methyl_memmap_v2.py:131` and `136-139` | b - 1 - k | a + k | identical to the legacy dataset: mirrored inside the window |
| correct | section 2 | b - 1 - k | b - 1 - k | |

v1 took the reverse kinetics from the wrong place in the read, so half the rows carried no
information about the site. That is consistent with the regression from about 80 to about
70 percent accuracy of 2026-02 (experiment_log rows supervised_16 to supervised_18): an
average over informative forward rows and uninformative reverse rows. The per-view
accuracies of those runs were not recorded.

v2 fixed that. The explicit slice `ri[L-end : L-start]` brought the kinetics back to the
right window. But v2 was written to reproduce the legacy pipeline (its docstring, line 110:
"Mirrors legacy_dataset_script_unmodified.py"), and `LegacyMethylDataset` flips that slice a
second time. v2 copied the second flip. Its own comments show the slip: line 133 says
"flip to align with RC'd seq", line 138 says "flip to forward-strand order". Those are two
different frames: the sequence ends up in the reverse-strand frame, the kinetics in the
forward-strand frame. The legacy reverse view had been mirrored all along.

## 4. Why it passed validation twice

1. The acceptance criterion for v2 was supervised accuracy: supervised_17 (fi / fp only)
   and supervised_18 (v2 shards) both returned to about 80 percent, equal to legacy. v1
   lost information, which a supervised model shows. v2 permutes information inside the
   window, which a supervised model does not show: from scratch is 0.613 / 0.612 on the two
   views today.
2. The reference was wrong in the same way, so "matches legacy" certified the bug.
3. The unit tests assert the definition, not a physical property:
   `tests/test_zarr_to_methyl_memmap_v2.py:275-276` and
   `tests/test_cpg_pipeline_fidelity.py:431-435` both expect `ri[rev_start:rev_end][::-1]`.
4. The 2026-05 alignment check that concluded "reverse-kinetics alignment is correct"
   (negative_results 2026-05-07) was run on a different writer,
   `scripts/bam_to_labeled_memmap.py`, which keeps the sequence AND all kinetics in the
   forward frame (`ri[::-1]`, lines 237-240) and is self-consistent. Methodology 2026-05
   then cited `zarr_to_methyl_memmap_v2.py:136-139` as the matching pattern. It matches for
   the kinetics; v2 additionally reverse-complements the sequence, which is the mismatch.
5. On 2026-09-01 the docstring of `scripts/zarr_to_memmap_fwdrev.py:27-32` noted that the
   single-view SSL writer still uses `np.flip(read_rev[start:end])` and judged it "benign
   ... because the script writes the reverse view as a separate sample". It is not benign:
   inside that sample the sequence and the kinetics are paired position by position.

Only a pretrained encoder can expose either defect, because it arrives with a fixed
expectation of how kinetics relate to the neighbouring bases. It was found through the PCA
of the pretrained readout (`analysis/5mc_latent_pca`): PC1 is the strand view (r = +0.89
with row parity; +0.03 for the same encoder at random init).

## 5. Defect A: the CpG writer mirrors the reverse kinetics

**Now.** `scripts/zarr_to_methyl_memmap_v2.py`, in `extract_cpg_windows`:

```python
131        rev_seq = rc_lookup[seq[win_start:win_end].astype(np.uint8)][::-1]
...
136        ri_window = ri[rev_start:rev_end]  # reverse strand order
137        rp_window = rp[rev_start:rev_end]
138        ri_aligned = ri_window[::-1]  # flip to forward-strand order
139        rp_aligned = rp_window[::-1]
...
143        rev_row[:, 1] = ri_aligned
144        rev_row[:, 2] = rp_aligned
```

With `rev_start = L - win_end` (line 97): `ri_aligned[k] = ri[L - win_start - 1 - k]`, which
belongs to forward position `win_start + k`, under a base from forward position
`win_end - 1 - k`. The two coincide only where `2k = 31`, that is nowhere: every reverse
row is mirrored about the window centre. Line 131 is correct.

**Evidence** (`check.py` part 1; unmethylated library, first 400k train rows). IPD depends on
the local sequence, so the sequence position whose base best explains IPD[k] locates the
kinetics:

| IPD at k | 5 | 8 | 11 | 20 | 22 | 26 |
|---|---|---|---|---|---|---|
| forward rows: best position (rule k + 1) | 6 | 9 | 12 | 21 | 19 | 27 |
| reverse rows: best position (mirror rule 32 - k) | 27 | 22 | 21 | 12 | 10 | 6 |

Forward rows follow k + 1 at 5 of 6 positions. Reverse rows follow 32 - k at 5 of 6, which
is the forward rule applied to the mirror position: (31 - k) + 1.

Amendment 2026-09-19: k + 1 is the majority rule, not a law. The pooled profile has two strong
offsets, d = -4 and d = +1 (eta2 0.0080 and 0.0122 over the 88,050 windows of the unmethylated
subset; 0.0115 and 0.0084 on pretraining segments), and d = 0 is weak (0.0008), so the
single-position argmax hits k + 1 at 19 of 26 positions on the full subset. The acceptance test
compares the mass of eta2 on the local band k' - k in [-4, 1] with the mass on the mirror band
k + k' in [27, 32] instead (section 10).

**Change.**

- Lines 136-139 and 143-144: drop the second flip.

  ```python
          # ri / rp are stored in reverse-strand order, which is already the order of the
          # reverse-complemented window: element m belongs to forward position win_end - 1 - m
          rev_row[:, 1] = ri[rev_start:rev_end]
          rev_row[:, 2] = rp[rev_start:rev_end]
  ```

- Docstrings and comments that describe the flip as the alignment step: lines 11-13,
  110-113, 129, 133-135.
- `schema.json` (written near line 198): record the convention, as the fwdrev writer does
  (`"rev_kinetics_indexing": "ri[L-win_end:L-win_start]"`), and a new `source` value so
  fixed shards cannot be confused with v2 shards.
- Write to new roots (`cpg_{pos,neg}_v3.memmap`), keeping the v2 shards. Window discovery
  (`find_cpg_positions`) and the split (`permutation_v1`, seed 42) are untouched, so the
  rebuilt shards have the same rows in the same order and only columns 1 and 2 of the odd
  rows change. Every replicate chunk keeps its membership, so old and new runs pair.
- Tests that encode the wrong definition: `tests/test_zarr_to_methyl_memmap_v2.py:275-276`
  and `tests/test_cpg_pipeline_fidelity.py:431-435` (expected = the slice, no `[::-1]`);
  docstring at `tests/test_cpg_pipeline_fidelity.py:402-404`. Add the physical test of
  section 10.
- `smrt_foundation/dataset.py:585` has the same second flip. `LegacyMethylDataset` is
  deprecated; fix it or mark it, so it is not used as a reference again.

The CpG zarrs themselves are correct: the 5mC BAMs are unaligned (section 6).

## 6. Defect B: `bam_to_zarr` ignores the mapping strand

**Now.** `scripts/bam_to_zarr.py`, in `_process_read`:

```python
48          tag_data = read.get_tag(tag) if read.has_tag(tag) else None
...
51          'seq': read.query_sequence,
52          'qual': np.frombuffer(read.qual.encode('ascii'), dtype=np.uint8) - 33
```

An aligned BAM stores SEQ and QUAL reverse-complemented for reads mapped to the reverse
strand, while the PacBio per-base tags stay in native orientation. `query_sequence` returns
SEQ as stored. `is_reverse` is not read anywhere in `scripts/` or `smrt_foundation/`.

**Evidence** (`check.py` part 5, `stats.json` key `raw_bams`). Every unlabelled BAM is
coordinate-sorted with no unmapped reads and about half reverse-mapped; the 5mC BAMs are
unaligned:

| BAM (first 2,000 records) | sort order | unmapped | reverse-mapped |
|---|---|---|---|
| unlabeled/yoran_kinetics_diploid.bam | coordinate | 0 | 1,015 |
| unlabeled/da1_kinetics_diploid.bam | coordinate | 0 | 1,015 |
| unlabeled/ob006 .. ob009_kinetics_diploid.bam | coordinate | 0 | 932 to 936 |
| labeled/methylated_hifi_reads.bam, unmethylated_hifi_reads.bam (+ subsets) | unknown | all | 0 |

Fixture record (2026-09-19): `data/00_raw/unlabeled/da1_subset_10k.bam` has 10,000 records,
coordinate-sorted, 4,956 reverse-mapped, 0 unmapped, 0 secondary, 10 supplementary (the first at
record 946), 0 hard-clipped, 1,065 soft-clipped, lengths 3,592 to 41,638 (median 16,434), 9,998 of
length at least 4096. `get_forward_sequence()` equals the reverse complement of `query_sequence`
for all 4,956 reverse-mapped records and equals it for the 5,044 forward-mapped;
`get_forward_qualities()` is consistent for all 10,000. The 5mC subsets have 995 records each, all
unmapped, all tags full length. Tag types (pysam): `fi`, `fp`, `ri`, `rp` are `B,C` uint8 arrays
(codec V1) in every BAM family; `fn`, `rn` are `C` integers.

For a reverse-mapped read with native sequence N: the zarr row m holds Q[m] = comp(N[L-1-m])
next to fi[m], which belongs to N[m]. Sequence and forward kinetics are from different
places in the read.

**Change.**

- Lines 51-52: take the sequence and qualities in native orientation for every read.
  pysam provides both (verified on this BAM: `get_forward_sequence()` equals the reverse
  complement of `query_sequence` for a reverse-mapped read). For forward-mapped and
  unmapped reads the calls return what the current code returns, so the CpG zarrs do not
  change.

  ```python
      # native (as-sequenced) orientation for every read: an aligned BAM stores SEQ and
      # QUAL reverse-complemented for reverse-mapped reads, the per-base tags stay native
      read_data |= {
          'seq': read.get_forward_sequence(),
          'qual': np.asarray(read.get_forward_qualities(), dtype=np.uint8),
      }
  ```

- Top of `_process_read` (line 39): skip `read.is_secondary or read.is_supplementary`. In
  the first 20,000 yoran records 19 are supplementary (0 secondary, 0 hard-clipped): the
  same molecule entering the corpus twice.
- Same two changes in `scripts/bam_to_labeled_memmap.py:69-73`, which reads the same
  aligned BAMs with the same calls.
- Not examined: whether `sm`, `sx`, `sa`, `fn`, `rn` (`configs/data.yaml:17`) are per-base
  and native-oriented. The four kinetics tags are (the cross-tab below is the proof).

## 7. Defect C: the SSL writer flips sequence and `ri` by the same index

**Now.** `scripts/zarr_to_memmap_instanceNorm.py`, reverse segment of [start, end):

```python
155                  seg_rev_data =np.flip(read_rev[start:end], axis=0)
156                  if use_rc and (seq_idx_rev is not None):
157                      seq_floats = seg_rev_data[:, seq_idx_rev]
158                      seq_ints = seq_floats.astype(np.int8)
159                      seq_rc = rc_lookup[seq_ints]
160                      seg_rev_data[:,seq_idx_rev] = seq_rc.astype(np.float16)
```

`read_rev` has columns [seq, ri, rp] indexed by storage position (line 131). Position k of
the view shows comp(S[end-1-k]) with `ri[end-1-k]`, which belongs to forward position
L - 1 - (end-1-k) = L - end + k. A different stretch of the read, running the other way.
This is v1's bug (section 3), per segment instead of per read. v2 was a new CpG-only
script, so this writer was never touched.

**How B and C combine** (the zarr orientation differs by mapping strand):

| read | even row (forward view) | odd row (reverse view) |
|---|---|---|
| forward-mapped (zarr = native) | S with fi: correct | comp(S) reversed with kinetics of another stretch: noise (C) |
| reverse-mapped (zarr = reverse complement, tags native) | reverse-complemented sequence with native fi: noise (B) | C's flip undoes the BAM's reverse complement: native sequence with the reverse-strand kinetics of the same base pair. Locally aligned, in a third arrangement (opposite strand, forward frame), with the mirrored dependency profile |

**Evidence.**

- `check.py` part 2: odd row = reverse complement of the preceding even row in 100 of 100
  pairs. eta2 of IPD[t] by base[t + d]: forward rows 0.0015 to 0.0027 at d = -4 .. +1 and
  0.0000 to 0.0001 at d >= +2; reverse rows the mirror image, 0.0010 to 0.0027 at
  d = -1 .. +4 and 0.0000 to 0.0002 at d <= -2.
- Part 3, per read segment (713 pairs, R2 threshold 0.03, chance 0.0045): correspondence
  in the even view only 51.9 percent, odd view only 44.2 percent, both 0.3 percent, neither
  3.6 percent; r = -0.70 between the two R2.
- Part 5, 723 BAM reads matched to their shard row by the first 80 stored bases:

  | mapping strand | n | even view has correspondence | odd view has correspondence |
  |---|---|---|---|
  | forward-mapped | 374 | 0.933 | 0.008 |
  | reverse-mapped | 349 | 0.003 | 0.968 |

**Change.** Lines 155-160: build the reverse view from two slices (section 2), valid once
the zarr is native-oriented (defect B fixed first).

```python
                # reverse view of [start, end): the reverse-complemented sequence of that stretch with the
                # reverse-strand kinetics of the same base pairs. ri / rp are stored in reverse-strand order
                # (ri[j] belongs to forward position r_len - 1 - j), so the matching slice is
                # [r_len - end, r_len - start), already in the order of the reverse-complemented sequence.
                seg_rev_data = read_rev[r_len - end : r_len - start].copy()       # kinetics columns, no flip
                if seq_idx_rev is not None:
                    seq_ints = read_rev[start:end, seq_idx_rev][::-1].astype(np.int8)
                    seg_rev_data[:, seq_idx_rev] = (rc_lookup[seq_ints] if use_rc else seq_ints).astype(np.float16)
```

Check: position k shows comp(S[end-1-k]); its kinetics are `ri[r_len - end + k]`, which
belongs to forward position r_len - 1 - (r_len - end + k) = end - 1 - k. The per-read MAD
normalisation (lines 136-141; `normalize_read_mad` takes medians over axis 0) is column-wise
and does not depend on row order.

Also correct the "benign" paragraph in `scripts/zarr_to_memmap_fwdrev.py:27-32`.

## 8. Other code paths

| code | reverse handling | status |
|---|---|---|
| `scripts/zarr_to_methyl_memmap_fwdrev.py:149-150` | forward frame: S[a:b] with `ri[L-b:L-a][::-1]` | self-consistent and correct (unaligned BAMs) |
| `scripts/zarr_to_memmap_fwdrev.py:22-23` | same, on the pretraining zarr | correct for forward-mapped reads; for reverse-mapped reads all four kinetics channels sit against a reverse-complemented sequence (defect B). Derived from the arithmetic, not measured |
| `scripts/bam_to_labeled_memmap.py:237-240` (tissue) | forward frame, reads the aligned BAMs directly (`query_sequence`, line 72) | same exposure to defect B. Derived, not measured. The 2026-05 per-base symmetry test compares class means and cannot see a half-misaligned corpus |
| `smrt_foundation/dataset.py:584-585` | second flip | same as defect A; deprecated |
| `archive/zarr_to_methyl_memmap.py:134` | whole-read flip | v1; archived |
| `scripts/npy_to_m6a_memmap.py` | none: a positional copy of fibertools windows in one frame; no BAM, no reverse view, no `ri` / `rp` (`strands.npy` in every source dir is unread) | examined 2026-09-19: immune to A, B and C by construction; imports `ShardWriter` from the v2 module (line 47) |
| `scripts/validate_memmap_instanceNorm.py` (the gwf `validate_memmap` target) | checks only that the odd row's sequence is the reverse complement of the even row's | never reads `ri` / `rp`: why the corpus "validated clean" (added 2026-09-19) |
| `scripts/validate_zarr.py:56` | asserts zarr seq == `query_sequence` on a synthetic unaligned read | blind to B; codifies the untranslated SEQ as the spec (added 2026-09-19) |
| `smrt_foundation/augment.py:85-106` (`reverse_complement`) | flips the whole 4-channel row and complements the sequence | on a single-view row this is the v2 mirror; inert (`revcomp_p` 0 everywhere, not imported by `_shared_train.py`); never enable it on single-view rows (added 2026-09-19) |
| `report/datasets/make_table.py:94`, `report/pretraining_runs/make_table.py:86` | write the reverse-view wording of `schema.json` into ST3 / ST2 | wording changes at fold-in (added 2026-09-19) |

## 9. Consequences

**What stands.** Every arm saw the same data, so the comparison of SSL against from scratch
is fair as measured, and so are the paired lifts, the linear baseline and the label
efficiency as numbers. From scratch is unaffected in level (it learns the mirrored
convention).

**What changes.**

- Every 5mC endpoint averages a view where the pretrained encoder transfers (0.78 to 0.79 at
  1k for d768) and one where it sits below from scratch (0.59 to 0.60 against 0.61). The
  reported lift understates what the encoder does on correctly built input, by an amount no
  rebuild has measured.
- The encoder learned the sequence-to-kinetics relation from about half of its rows, in two
  different arrangements, and saw the other half as sequence with unrelated kinetics. What a
  corpus without B and C yields is unknown.
- The Methods sentence "an additional step was needed to align the reverse strand to the
  correct kinetics" is wrong as implemented.
- The IPD floor mixes the two views. Its per-parity split (centre C 0.514 forward, 0.574
  reverse, `analysis/5mc_ipd_floor/stats.json`) was the first visible symptom and was read
  as chemistry.
- The two-view step of `analysis/5mc_aggregation_assumptions` compared non-equivalent views.
- The PCA slide `report/slides/5_4_pca_readout`: the tight mixed cluster is the reverse-view
  rows. Best single PC 0.699 over all rows, 0.795 on forward-view rows, 0.542 on
  reverse-view rows.

**Affected artifacts.**

- Zarrs built from aligned BAMs: `data/01_processed/ssl_sets/{yoran,da1,ob007,...}.zarr`
  (defect B), and every memmap built from them, including `yoran_raw.memmap` (B + C) and
  `yoran_fwdrev.memmap` (B).
- `data/01_processed/val_sets/cpg_{pos,neg}_v2.memmap` and their subset / twoway variants:
  odd rows (defect A). Even rows and both CpG zarrs are correct.
- Every SSL checkpoint trained on those stores, including all widths of ssl_58.
- Every result on the v2 shards: supervised_18 / 20, the pretraining probe, all fine-tune
  arms (the 5mC rows of `ft_metrics.parquet`), the IPD floor, `analysis/5mc_raw_logistic`,
  both PCAs, the manuscript figures and `report/slides`.
- m6A: the shards are correctly built (examined 2026-09-29, section 12); the encoder applied to them is the affected one.

### 9.1 Does the pretraining claim survive on correctly built rows? (the linear baseline by view)

The question the defects raise: once each view gets a consistent model, the linear baseline
is much stronger. Does the gap to the pretrained model close? It does not.

**Logistic regression by view** (`analysis/5mc_raw_logistic`, kinetics + one-hot sequence, val3
AUROC, mean over replicates). "Both views" = one model on the whole chunk, scored per view.
"Per view" = a model trained on one view of the same chunk (half the rows) and scored on it.

| labels | both views: all / forward / reverse | per view: forward / reverse |
|---|---|---|
| 1k | 0.609 / 0.612 / 0.606 | 0.656 / 0.655 |
| 5k | 0.663 / 0.666 / 0.660 | 0.740 / 0.730 |
| 10k | 0.674 / 0.679 / 0.669 | 0.753 / 0.744 |
| 100k | 0.703 / 0.708 / 0.699 | 0.784 / 0.773 |
| 8M | 0.707 / 0.713 / 0.702 | 0.788 / 0.777 |

The mirror costs a single linear model 0.05 to 0.08 at every rung. The linear model saturates
near 0.79 (0.784 at 100k, 0.788 at 8M).

**Networks on forward-view rows** (d768, rep-0 dumps, first 100k val3 rows per class; trained on
the mixed chunk, half of whose rows are mirrored):

| labels | from scratch | frozen SSL | SSL fine-tuned | frozen SSL minus per-view logistic |
|---|---|---|---|---|
| 1k | 0.613 | 0.784 | 0.792 | +0.128 |
| 5k | 0.675 | 0.817 | 0.822 | +0.077 |
| 10k | 0.698 | 0.829 | 0.836 | +0.076 |
| 100k | 0.793 | 0.855 | 0.864 | +0.071 |
| 8M | 0.893 | 0.881 | 0.905 | +0.093 |

**Same rows, same classifier, only the representation varied** (`analysis/5mc_forward_view_probe`:
forward-view rows of the arms' chunks, sklearn logistic regression, C selected on val2, scored
on the forward rows of the first 50k val3 rows per class, one normaliser fit on the 100k chunk):

| labels (forward rows used) | raw window, 192-d | pretrained d768 readout, 768-d | readout minus raw | replicates ahead |
|---|---|---|---|---|
| 1k (500) | 0.638 | 0.789 | +0.151 | 5 of 5 |
| 5k (2,500) | 0.738 | 0.824 | +0.086 | 5 of 5 |
| 10k (5,000) | 0.752 | 0.832 | +0.080 | 3 of 3 |
| 100k (50,000) | 0.782 | 0.859 | +0.077 | 1 of 1 |

Reading. On correctly built rows the pretrained representation is worth 0.15 AUROC over the
raw window at 1k labels and about 0.08 from 5k to 100k, under an identical linear classifier.
With 500 labelled forward rows the readout (0.789) is above what the raw window reaches with
50,000 (0.782) and level with the linear model's ceiling at 8M (0.788): a label efficiency
of at least 100x against the linear baseline. The claim of the manuscript survives the fix
in the one comparison that can be made today without rebuilding anything.

What does change: from scratch. On forward rows a per-view linear model beats the
from-scratch network at 1k, 5k and 10k (0.656 / 0.740 / 0.753 against 0.613 / 0.675 / 0.698),
ties it at 100k and is far behind at 8M (0.788 against 0.893). The from-scratch network was
trained on mixed views and has to learn two conventions from its labels, so it is handicapped
here by an amount only a rebuild can measure.

The probe's own random-init control did not run (the job was stopped 2026-09-17 after the
first two representations; a rerun writes all three, about 20 min CPU), and the readout's
selected C is the bottom of the grid (0.001) at every rung, so the readout numbers are a
lower bound and the grid should be extended downward. Two controls already on record answer
the same question, whether the gain is pretraining or any nonlinear 768-d embedding of the
window: the frozen random-init d768 arm (`finetune_frozen_full`, init `random`, the same MLP
head and mixed-view training as frozen SSL; rep-0 dumps, forward-view rows) scores
0.596 / 0.649 / 0.676 / 0.755 / 0.800 at 1k / 5k / 10k / 100k / 8M against frozen SSL's
0.784 / 0.817 / 0.829 / 0.855 / 0.881, below even the per-view logistic on the raw window at
every rung up to 100k; and unsupervised, the best PC of the random-init readout separates
forward-view rows at 0.621 against 0.794 pretrained (`analysis/5mc_latent_pca`). Random
features do not produce the gain; pretraining does. The missing probe row completes the
probe's table and nothing else rests on it.

## 10. Acceptance test for any fix

A physical test, independent of how the writer is coded. It would have failed v1, the
legacy dataset, v2, and the current pretraining corpus. For each stored view separately,
on rows without a modification signal (the unmethylated library, or any pretraining rows):

1. For several window positions k, the sequence position whose base best explains IPD[k]
   (eta2 over the four bases) is k + 1, in the forward view AND in the reverse view.
2. The offset profile (eta2 of IPD[t] by base[t + d]) is the same in both views: non-zero
   at d = -4 .. +1, zero at d >= +2.
3. Per read, both views have correspondence (R2 of log1p IPD on the one-hot bases at
   offsets -4 .. +1 above 0.03), for forward-mapped and reverse-mapped reads alike.
4. Downstream: a pretrained model's val3 AUROC is the same on even and odd rows.

All four are implemented in `analysis/strand_view_alignment/check.py`; 1 and 2 run on the
subset BAM fixtures and belong in `tests/`.

Amendment 2026-09-19: implemented as `tests/test_strand_views.py` with band-mass statistics
instead of the argmax of item 1 (see section 5). CpG windows: the mean eta2 of IPD[k] by base[k']
on the local band k' - k in [-4, 1] must exceed twice the mean on the mirror band k + k' in
[27, 32], in both views (measured on the 88,050-window unmethylated subset: forward view 7.1, v2
reverse view 0.17, the section 2 reverse view 6.0). Pretraining segments: the mean eta2 at
d = -4 .. -2 must exceed three times the mean at d = +2 .. +4 in each (view, mapping strand) cell
(measured on 1,000 records of `da1_subset_10k.bam`: aligned cells 8.7 to 12.3, defective cells 0.1
to 1.2). Plus the zarr test of defect B (every record equals `get_forward_sequence()`, primary
records only) and the layout test. Per-segment R2 (item 3) stays in `check.py` for the cross-tab
on the real stores; each fixture is parametrized over the writer module, so the same test fails on
the old writer and passes on a fixed one.

```bash
python -m pytest tests/test_strand_views.py -v          # 3 min; fails on the 2026-09-19 writers for the documented reasons
python analysis/strand_view_alignment/check.py          # 30 s, CPU; rewrites stats.json
python -m pytest tests/test_zarr_to_methyl_memmap_v2.py tests/test_cpg_pipeline_fidelity.py -v
```

## 11. Order of work, and the cheap experiment first

Dependencies: B before C (C's arithmetic assumes a native-oriented zarr). A is independent
of both.

1. A alone needs no pretraining: fix the CpG writer, rebuild the CpG shards (CPU), rerun the
   frozen readout at 1k to 10k with the EXISTING ssl_58 encoder. Hypothesis, not a result: a
   correctly built reverse-view window is the same kind of object as a forward-view window,
   which the encoder handles (0.78), so the reverse rows should move toward the forward
   rows. This measures how much of the understatement is recoverable without a new encoder.
2. B, then C: rebuild the zarrs of the aligned BAMs, rebuild the pretraining memmap, run the
   acceptance test, pretrain again, rerun the arms.

## 11.1 Where the stores are built and consumed (what a fix has to touch besides the writers)

**Registry and targets.** `workflow.py` `CONFIG['datasets']` (lines 57-119) maps each BAM to
its zarr and the memmap variants it wants built; `register_dataset` (from line 286) emits one
gwf target per step, named `<dataset>_to_zarr` and `<dataset>_to_<variant>`, all in group
`data`. The variant tables (lines 265-280): `SSL_VARIANTS` (`memmap`, `memmap_raw`,
`memmap_filter_qual`, `memmap_fwdrev`) for every dataset whose name does not start with
`cpg`, `CPG_VARIANTS` (`memmap`, `memmap_fwdrev`) for the rest. The stores behind the
manuscript:

| store | dataset entry, variant | gwf target | template, script | notes |
|---|---|---|---|---|
| `data/01_processed/ssl_sets/yoran.zarr` | `yoran`, `zarr` | `yoran_to_zarr` | `templates.zarr_conversion` (templates.py:110) runs `python -m scripts.bam_to_zarr --optional_tags sm sx` | defect B lives here; same for `da1`, `ob007` |
| `data/01_processed/ssl_sets/yoran_raw.memmap` | `yoran`, `memmap_raw` | `yoran_to_memmap_raw` | `templates.memmap_conversion` (templates.py:132) runs `python -m scripts.zarr_to_memmap_instanceNorm`, `normalize=False`, `shards=0`, `reverse_complement=True` (default, line 141) | defect C; the pretraining store of every ssl_58 run |
| `data/01_processed/val_sets/cpg_{pos,neg}_v2.memmap` | `cpg_pos` / `cpg_neg`, `memmap` | `cpg_pos_to_memmap`, `cpg_neg_to_memmap` | `templates.memmap_cpg_conversion` (templates.py:210) runs `python -m scripts.zarr_to_methyl_memmap_v2` with the split percentages and seed from `CONFIG` | defect A; the zarrs `cpg_{pos,neg}.zarr` are correct (unaligned BAMs) |
| `data/01_processed/val_sets/ssl_pair_val_yoran_v1.memmap` | `yoran`, `ssl_pair_val` | wired explicitly from `memmap_raw` (workflow.py, after line 320) | `scripts/build_ssl_pair_val.py` | derived from the pretraining store: rebuild after it |

Slurm options for these steps (templates.py:41-42): `BAM_SCAN` 12 cores, 128 GB, 18 h;
`MEMMAP` 8 cores, 64 GB, 18 h. Sizes: `yoran_raw.memmap` is 8,197 shards of 537 MB (about
4.4 TB); the CpG stores are 18 / 3 / 3 / 3 (pos) and 54 / 8 / 8 / 8 (neg) shards of
4,194,304 x 32 x 4 float16 (1.07 GB each). faststorage compresses, so `du` understates.

Found 2026-09-22: `yoran_raw.memmap` is a truncated build, and the ssl_58 runs read an even shorter
one. The GenomeDK writer job (37773919) started shard_00000 at 15:06 on 2026-05-07 and was killed
on 2026-05-08 08:30 after 8,197 full shards (134.3M rows, 4.40 TB nominal, the first 16,299,788 of
23,412,948 reads, 69.6 percent); the zarr yields 96.5M segments, 192.97M rows, 11,778 shards
(6.32 TB nominal). The four ssl_58 `_long` runs (jobs 583887 to 583890, Gefion nodes, launched
2026-05-07 15:48) report `SSL dataset: 108216320 reads` in their stdout, which is exactly 6,605
shards: they read a copy of the store that held 6,605 shards at the time (its provenance is not on
record; the GenomeDK build had about 330 shards at that hour, so it was not that copy). Because the
writer is sequential and deterministic over the same zarr, the first 6,605 shards of any build are
the same rows: the ssl_58 corpus is the first 13,135,127 reads (56.1 percent) of the
coordinate-sorted BAM, i.e. the first chromosomes, 3.55 TB nominal. The v3 rebuild writes the
complete store (11,768 shards); a node's 6.4 TB NVMe cannot hold it, so a pretraining job stages a
subset (`stage.n_shards`). The Phase 3 configs
(`scripts/experiments/ssl_64_autoencoder_indexed/size_*/config.yaml`, methodology 2026-09-22) stage
a seeded random 8,197 shards, the old store's shard count spread over the genome (decided
2026-09-22 against matching the 6,605: the ssl_58 comparison is a footnote, and at a fixed step
budget the difference is 24 percent more distinct segments, not more steps); the staged list is
written to `<exp_dir>/staged_shards.txt`, so the draw is an artifact, not a seed.

**New roots, not overwrites.** Give the fixed stores new keys and paths (`memmap_raw_v3`,
`cpg_*_v3.memmap` or similar) so every existing checkpoint and result keeps the data it was
made from; a new variant key is one row in the variant table plus the key in the dataset
entry. The CpG rebuild reproduces the same rows in the same order (section 5).

Amendment 2026-09-19: "one row plus one key" covers the memmaps only. The zarr step is not
table-driven: `register_dataset` hard-codes `templates.zarr_conversion` (workflow.py:291) and a
dataset entry has one `zarr` key, so a native-oriented zarr (defect B) needs a sibling template
and a registration route (the fix plan uses a `datasets_v3` entry registered through
`register_dataset` with a `zarr_template` keyword). Two further places name the pretraining store
implicitly: `templates.py:469` (`stage_cmd` copies from `data/01_processed/ssl_sets/<ssl_dataset>`)
and `templates.py:497` (the default `ssl_dataset`); a store under the same directory needs no
change there.

**Consumers that name the stores.** Every one of these has to point at the new roots for a
rerun on fixed data:

- SSL configs: `ssl_dataset: 'yoran_raw.memmap'` in `scripts/experiments/ssl_58_autoencoder_grid/*/config.yaml`,
  resolved in `_shared_train.py:478-481` to `data/01_processed/ssl_sets/<name>` unless
  `SMRT_SSL_MEMMAP_DIR` stages it. Their probe paths `probe_{pos,neg}_train` and
  `probe_{pos,neg}_val` point at `cpg_*_v2.memmap/train` and `cpg_*_v2.memmap/val`; the
  `val` leaf no longer exists (the four-way split has `val1`, `val2`, `val3`), so a new
  pretraining run needs those lines changed anyway.
- Fine-tune configs: `pos_data_train`, `neg_data_train`, `pos_data_val1`, `neg_data_val1`,
  `pos_data_val` (= val2), `neg_data_val` in `scripts/experiments/finetune_*/config.yaml`
  (lines 32-37 in `finetune_frozen_full`).
- Defaults in scripts: `scripts/ft_eval.py:60-65` (`DEFAULT_{POS,NEG}_{TRAIN,VAL1,VAL3}`),
  `scripts/predict.py:10-11` (docstring example), `workflow.py:981-982` (`_pos_root`,
  `_neg_root` for the analysis targets), `scripts/build_ssl_pair_val.py:44`.
- Diagnostics under `analysis/` hard-code the v2 roots (`5mc_ipd_floor`, `5mc_raw_logistic`,
  `5mc_window_pca`, `5mc_latent_pca`, `5mc_forward_view_probe`, `strand_view_alignment`,
  `ssl_input_view`, `ssl_input_example`); rerun the ones whose statement should hold on the
  fixed store, starting with `strand_view_alignment/check.py` (section 10).

**Tests.** `tests/test_cpg_pipeline_fidelity.py:57-58` discovers `methylated_subset.bam` /
`unmethylated_subset.bam` (unaligned, 995 reads each), so no existing fixture can exercise
defect B; `data/00_raw/unlabeled/da1_subset_10k.bam` is coordinate-sorted with about half its
reads reverse-mapped and is the natural fixture for a `bam_to_zarr` strand test (expected
after the fix: `seq` equals `get_forward_sequence()` for every record, and check (2) of
section 10 passes on both row parities of a memmap built from it). Assertions that encode the
current definition and must change with defect A: `tests/test_zarr_to_methyl_memmap_v2.py:275-276`,
`tests/test_cpg_pipeline_fidelity.py:431-435`. Related: `tests/test_zarr_to_memmap_fwdrev.py:5-10`
repeats the "benign" claim about the SSL writer in its docstring. Corrected 2026-09-19:
`tests/test_ssl_pair_val.py:562-568` only documents a one-time manual build and its class skips
when `ct22_5reads_raw.memmap` is absent (it is), so no test exercised `zarr_to_memmap_instanceNorm`
before `tests/test_strand_views.py`. Run after any change:

```bash
python -m pytest tests/test_strand_views.py tests/test_cpg_pipeline_fidelity.py tests/test_zarr_to_methyl_memmap_v2.py tests/test_zarr_to_memmap_fwdrev.py tests/test_ssl_pair_val.py -v
python analysis/strand_view_alignment/check.py
```

**Order and cost of a full rebuild** (section 11): `<aligned datasets>_to_zarr` (BAM scan,
hours each) -> `yoran_to_memmap_raw` (4.4 TB written) -> pair-val sets -> pretraining
(the d768 run took 96 wall hours on 8 GPUs; GenomeDK has 2 x 4 H200) -> the fine-tune arms
(each about 2 to 20 min on an L40S, 120 runs per arm) -> `ft_collect` / `pred_collect` ->
analysis and report targets. The CpG-only path (defect A) is `cpg_{pos,neg}_to_memmap` on
the existing zarrs plus a frozen-arm rerun, and needs none of the above.

## 12. Not examined

- (Examined 2026-09-29, no longer open.) The m6A shards' frame: analysis/m6a_strand_view_alignment, gwf target, tests/test_m6a_strand_views.py.
  Both strand populations of m6a_2_2.memmap are physical views: local / mirror eta2 mass 9.12 (T in the read) and 10.08 (A in the read),
  upstream over downstream 14.9 and 32.5, upstream R2 above downstream R2 in 0.977 and 0.967 of (fiber, strand) cells, largest strand gap
  in val3 AUROC 0.0017. The fibertools slicing (m6adata.py lines 444, 624 to 634) equals the section 2 reverse view; their code carried
  the mirror from 2022-09-22 to 2022-10-19 (commit fd61f62). Still not examined: m6a_2_2_cell2 and m6a_revio.
- Orientation of the non-kinetics per-base tags (`sm`, `sx`, `sa`, `fn`, `rn`).
- Whether anything downstream of `bam_to_labeled_memmap.py` (tissue experiments) changes;
  its exposure to defect B is derived from the code, not measured.
- Which strand's modification each view reports. The correct reverse view (section 2) pairs
  the reverse-strand sequence with the reverse-strand pass kinetics, as the forward view
  pairs the forward-strand sequence with the forward-strand pass kinetics; the biology of
  which template strand each pass reads is outside this note.
