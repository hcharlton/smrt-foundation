# Datasets

## Pretraining corpus

| item | value |
|---|---|
| source BAM | yoran_kinetics_diploid.bam |
| instrument | REVIO |
| SMRT cells (movies) | 10: m84108_250708_182754_s4, m84108_250930_153107_s2, m84108_251007_115244_s1, m84108_260120_175010_s3, m84108_260120_195315_s2, m84108_260120_215618_s4, m84108_260120_235923_s1, m84108_260128_150543_s3, m84108_260128_170854_s1, m84108_260128_191201_s2 |
| library pools | 5: 2025_32_162pool, 2025_32_162pool2, 2025_63_sperm_pool, 2025_63_sperm_pool2, 32_blood_pool |
| biosamples / read groups | 10 / 24 |
| binding kit | 103-496-900 |
| sequencing kit | 103-496-700 |
| read type | CCS |
| reads in the store | 23,412,948 (348,090,581,425 bases; mean read length 14,867) |
| read order | the BAM's order (@HD SO:coordinate) |
| segment length (bases) | 4096 |
| views per tile | forward and reverse-complement |
| channels | seq, fi, fp, mask |
| segments of the full tiling | 192,970,492 (2 x ceil(length / 4096) per read) |
| segments on disk now | 134,299,648 in 8,197 shards of 16,384 (69.6% of the full tiling, in read order) |
| segments used in pretraining (logged at job start) | 108,216,320 (the first 6,605 shards) |
| reads covered by the pretraining segments | 13,135,127 (56.1% of the reads in the store, the first in read order) |
| labels | none |

## 5mC benchmark

| item | value |
|---|---|
| source BAMs | methylated_hifi_reads.bam (positive class), unmethylated_hifi_reads.bam (negative class) |
| instrument / movies | SEQUELII; m64168_200823_191315 (pos), m64168_200820_000733 (neg); one SMRT cell each |
| kits (binding / sequencing) | 101-789-500 / 101-826-100 |
| reads (pos / neg) | 607,872 / 1,904,593 |
| mean read length (pos / neg) | 8,555 / 8,805 bases |
| label | the library's methylation status, assigned to every window of every read |
| window | 32 bases centred on each CpG; two rows per site (forward view with fi/fp, reverse view with ri/rp re-indexed to the reverse complement) |
| channels | seq, kin1, kin2, mask |
| windows (pos / neg / total) | 106,979,430 / 322,307,468 / 429,286,898 |
| CpG sites (windows / 2) | 214,643,449 |
| natural positive fraction | 0.249 (every training and evaluation set is drawn class-balanced) |
| windows per read (pos / neg) | 176 / 169 |
| split | by read, seed 42, scheme permutation_v1, train 0.70 / val1 0.10 / val2 0.10 / val3 0.10 |
| rows per split (pos / neg) | train 74,823,594 / 225,620,658; val1 10,743,220 / 32,261,026; val2 10,712,592 / 32,223,986; val3 10,700,024 / 32,201,798 |
| approx. molecules per class in a training block | 1k: 3, 5k: 14, 10k: 29, 100k: 290, 8M: 23,174 (first-n rows per class in stored read order; exact counts in the text) |

## m6A benchmark

| item | value |
|---|---|
| source | fibertools training data, PS00109_2_npy; chemistry sequel_ii_2.2 |
| label provenance | ipdSummary GMM MM/ML tags, min_ml 200 presumed (m6adata defaults); not semi-supervised-refined (verified 2026-08-26) |
| window | 15 bases in the source, placed at offsets 8-22 of a 32-base row (centre T at index 15); 17 of 32 positions padded and flagged in the mask channel |
| frame | windows are in the revcomp frame of the base incorporated opposite the m6A adenine; strand handling done upstream |
| kinetics | raw 0-255 PacBio codec values (source values * 255) |
| windows (pos / neg / total) | 11,770,451 / 79,386,682 / 91,157,133 |
| natural positive fraction | 0.1291 |
| fibers | 236,153 |
| split | by fiber, seed 42, scheme fiber_permutation_v1, train 0.70 / val1 0.10 / val2 0.10 / val3 0.10 |
| rows per split (pos / neg) | train 8,243,025 / 55,594,048; val1 1,169,482 / 7,923,030; val2 1,181,429 / 7,935,271; val3 1,176,515 / 7,934,333 |
| fibers per split | train 165,308; val1 23,615; val2 23,615; val3 23,615 |
| suspect positives at the reference CNN's t95 | t95 = 0.6274; train 21.0%; val1 21.1%; val2 21.0%; val3 21.0% (negatives below 0.6% in every split) |

Sources (collected by scripts/dataset_inventory.py into data/02_analysis/datasets.parquet): BAM headers (@HD SO; every @RG PM / PU / LB / SM, DS of the first) via pysam; memmap schema.json files; .npy shard headers for row counts; zarr indptr and data shapes for reads and bases, and the indptr tiled as the SSL writer tiles it (segments per read, reads per shard); m6a_2_2.memmap/partition.csv; analysis/m6a_label_noise/stats.json; data/02_analysis/ssl_runs.parquet for the logged segment count. Species and library preparation are not recorded in these artifacts.
