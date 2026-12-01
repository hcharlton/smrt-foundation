# Scripts

Entry points, invoked as modules from the repo root (`python -m scripts.<name>`) or through the gwf targets of `workflow.py`. Each is a thin command line; the method lives in `smrt_foundation/`.

- Data pipeline: `bam_to_zarr.py` (unaligned BAMs, the two CpG libraries), `bam_to_zarr_v3.py` (aligned BAMs in native orientation, the pretraining corpus), `zarr_to_memmap_v3.py` (pretraining segments, both strand views), `zarr_to_methyl_memmap_v3.py` (CpG windows, four-way read-level split), `npy_to_m6a_memmap.py` with `audit_m6a_memmap.py` and `score_m6a_reference.py` (Fiber-seq m6A windows from the unpacked fibertools arrays: fibre-level split with a persisted partition.csv, a reverse-translation audit of every shard row, and the shipped reference CNN scored over every source window), `build_ssl_pair_val.py` (pairs of segments at known gaps), `stage_ssl_to_tmpdir.sh` (staging of pretraining shards to node-local disk).
- Pretraining: `experiments/ssl_64_autoencoder_indexed/` holds the trainer (`_shared_train.py`) and one directory per width with its config, its `train.py` shim and its milestones.
- Fine-tuning: `partitions.py` (the label blocks of every run and the val3 subset, two tables), `encoder_oracle.py` (the best in-training probe milestone per width), `finetune.py` (one run of the registry in `smrt_foundation/config.py`: trains, selects, scores, writes its tables), `scratch_winners.py` (the winner of the from-scratch recipe search per width and rung), `collect.py` (the four tables of every run, each as one file), `score.py` (scores a saved checkpoint again, by hand).
- Collectors: `ssl_collect.py` and `ssl_curves_collect.py` (pretraining runs: job facts, milestones, loss and probe curves), `dataset_inventory.py` (dataset facts from BAM headers, stores and the staged pretraining subset), `collect_index.py` (the index of `data/02_analysis/`), `report_manifest.py` with `utils/report_items.py` (the registry and manifest of the report items).

## Strand order: the three defects the v3 writers fix

A HiFi read carries kinetics for both strands. PacBio stores the reverse-strand tags (`ri`, `rp`) from the last base to the first: element j belongs to forward position L - 1 - j. An aligner reverse-complements the stored sequence of a reverse-mapped read and leaves the tags as they are. Three order errors of the first writers follow from these two conventions. The code refers to them by letter:

- **A, CpG windows** (`zarr_to_methyl_memmap_v3.py`). The reverse view sliced `ri` / `rp` at the mirrored coordinates and then flipped the slice a second time, so the kinetics were mirrored inside the window: the value under base k belonged to base 31 - k.
- **B, BAM to zarr** (`bam_to_zarr_v3.py`). The sequence was taken as the BAM stores it, so a reverse-mapped read of an aligned BAM held a reverse-complemented sequence beside native-order kinetics. The v3 writer restores the native orientation and keeps one record per molecule. An unaligned BAM is not affected, which is why the two 5mC libraries keep `bam_to_zarr.py`.
- **C, pretraining segments** (`zarr_to_memmap_v3.py`). The reverse row flipped sequence and reverse tags by the same index, which paired a stretch of sequence with the kinetics of another stretch of the read.

`tests/test_strand_views.py` and `tests/test_m6a_strand_views.py` assert the physics instead of the slicing: in a correctly built row the IPD at a position is explained by the bases upstream of it, in both views.
