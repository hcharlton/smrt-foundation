# smrt-foundation

A pretrained model for boosting the label efficiency of PacBio SMRT modification callers. PacBio HiFi reads carry per-base polymerase kinetics that encode base modifications, and supervised classifiers for 5mC and m6A are well established, but each new modification needs a library of validated examples that can be expensive or unavailable. We pretrain a kinetics encoder on an unlabeled corpus of HiFi reads with a masked reconstruction task and show that fine-tuning it beats the same architecture trained from scratch at every label budget on two benchmarks, with the largest gains where labels are scarce. On 5mC at 1k total labels (half for training, half for checkpoint selection) the d768 encoder reaches 0.830 AUROC fine-tuned against 0.719 from scratch, a level the from-scratch model needs about 224k labels to match (0.825 AUROC with the encoder frozen); fine-tuning won 820 of 820 paired runs on 5mC (400 of 400 against a recipe-searched from-scratch baseline at 1k to 10k) and 814 of 816 on m6A.

## Data

HiFi reads come with two channels per base that a normal sequencing read does not have: pulse width (`pw`, split into `fp`/`rp` for the forward and reverse strands) and interpulse duration (`ipd`, `fi`/`ri`). The polymerase is sensitive to base modifications, so the kinetics carry a per-site footprint of methylation and other damage processes. Both are stored as single-byte codec values in the BAM and are log1p transformed and z-scored online during training; nothing on disk is normalized.

Three datasets, all held as sharded float16 memmaps under `data/01_processed/` (untracked):

- **Pretraining corpus.** One chimpanzee, ten Revio SMRT cells over ten tissues, no labels. Reads are tiled into non-overlapping 4096-base segments, one per strand view, and the model trains on random 512-base crops. The `ssl_64` encoders are pretrained on a seeded subset of 8,197 of the 11,768 shards (134.3M segments) from this store (`yoran_raw_v3.memmap`).
- **5mC benchmark.** The PacBio Sequel II CpG training set: HG002 DNA, one library fully methylated with M.SssI and one untreated, so every CpG of a read carries the library's label. Sliced into 32-base single-strand windows centred on the CpG and split 70/10/10/10 into train/val1/val2/val3 with every read in exactly one partition (`cpg_{pos,neg}_v3.memmap`).
- **m6A benchmark.** The fibertools 2.2 Fiber-seq training set (CHM1), labels from the fibertools GMM calls at 12.9 percent prevalence, 15-base windows padded to 32, split 70/10/10/10 by fiber (`m6a_2_2.memmap`).

Every downstream run draws both its training half and its checkpoint-selection half from the train split; val1 is read only by the in-training pretraining probe (tracked as an oracle reference), and val3 is scored once. The 5mC endpoint is AUROC on a balanced 1M-window subset spread across val3; the m6A endpoint is AUPRC on a 1M-window subset spread across val3 at natural prevalence.

## Model

All models share one encoder (`smrt_foundation/model.py`):

```
Input [B, T, 4]   (seq token, IPD, PW, pad mask)
  │
  ├─ SmrtEmbedding
  │    nuc: Embedding(5, d/2)            (scaled by sqrt(d))
  │    kin: Linear(2, d/2)               (scaled by sqrt(d))
  │    concat + LayerNorm                →  [B, T, d]
  │
  ├─ CNN: residual blocks, two stride-2 (4x downsample on T and on the pad mask)
  │    [B, T, d]                         →  [B, T/4, d]
  │
  ├─ Sinusoidal positional encoding
  │
  └─ Transformer (n_layers x Pre-LN attn + 4x MLP)
       [B, T/4, d]                       →  [B, T/4, d]
```

The manuscript grid is d_model/n_layers in 128/4, 256/8, 512/8 and 768/8 with 2, 4, 8 and 12 heads, 1.2M to 72M encoder parameters. The CNN stem is the small-receptive-field variant (`SmrtEncoderSmallRF`, 27 bases), so each latent stays local inside the 512-base pretraining crop. The downstream readout is the single latent at index 4 of the 32-base window.

**Pretraining** (`SmrtAutoencoderSmallRF`, `MaskedReconstructionLoss`). Kinetics-only masking with probability 0.15 per position dilated by 10 bases, about 80 percent of each crop masked, the masked values zeroed in place (the channel mean after normalization). A deliberately shallow decoder of two transposed convolutions brings the latents back to input resolution and the loss is the MSE on the masked positions. AdamW at 3e-4, weight decay 0.02, 30k warmup steps and a cosine floor of 1.5e-5 reached at 1M steps, saving milestones every 10k steps (up to 2.4M to 5.7M steps depending on width). Each downstream run selects its starting milestone from 16 evenly spaced candidates with a frozen linear probe fit on its own training half and scored on its own selection half; the last milestone and the best in-training 5mC val1 probe milestone are recorded as reference rules. On an earlier build of the corpus, four other objective families were also compared (contrastive masked prediction in the style of wav2vec 2.0, SimCLR with augmentation and with neighbour-window invariance, and a masked autoencoder with a sparse encoder); the in-place masked autoencoder transferred best on the probe.

**Readouts** (`scripts/finetune.py`, `smrt_foundation/training.py`). Every series shares the label partitions, the seeds and the 13-rung ladder from 1k to 5M total labels (1k, 2k, 3k, 5k, 10k, 30k, 50k, 100k, 300k, 500k, 1M, 3M, 5M), split half for training and half for checkpoint selection (selection capped at 1M rows). In the main design, class-balanced label blocks are strided so windows sit roughly one molecule apart, with 25 replicates per rung up to 50k and 5 above (4 at 5M on m6A). Three main series are evaluated: the frozen encoder with a shallow readout (`Linear(d, d/2)`, GELU, `Linear(d/2, 1)`; head lr 3e-3, 10 percent warmup, up to 20 passes), the end-to-end fine-tuned encoder (head 3e-3, encoder 3e-5, 30 percent warmup, up to 60 passes, no early stopping; checkpoint chosen at the first maximum of selection-half AUROC over 40 geometric evaluations), and the same architecture trained from scratch under the fine-tuning recipe. A frozen randomly initialized encoder serves as the control for the frozen series; a recipe-searched from-scratch baseline (5mC, 1k to 10k) and a consecutive-window arm drawing adjacent rows of a few molecules (both benchmarks, 1k to 10k) are included alongside the main ladder.

## Pipeline

```
BAM (HiFi reads with ip / pw tags)
  │  scripts/bam_to_zarr.py        unaligned BAMs (the 5mC libraries)
  │  scripts/bam_to_zarr_v3.py     aligned BAMs, native orientation (the corpus)
  ▼
zarr (uint8 CSR: data[total_bases, n_features] + indptr[n_reads + 1])
  │
  ├── scripts/zarr_to_memmap_v3.py          4096-base segments, both strand views
  └── scripts/zarr_to_methyl_memmap_v3.py   32-base windows centred on CpG sites, split by read
      scripts/npy_to_m6a_memmap.py          the fibertools npy arrays into the same window format
  ▼
sharded .npy (float16 [shard_size, context, n_features]), one directory per split
  │
  ▼
ShardedMemmapDataset (pretraining) / smrt_foundation/chunks.py (fine-tuning label blocks)
```

The mask channel is the last feature column (1.0 padding, 0.0 data); sequence tokens are A=0, C=1, G=2, T=3, N=4 (`configs/data.yaml`). Pretraining reads contiguous blocks of 2048 rows from the shards instead of random rows; fine-tuning slices deterministic strided or contiguous partitions recorded in `data/02_analysis/partitions.parquet`.

The steps after the raw data are targets of one gwf DAG: `workflow.py` registers the datasets, the pretraining runs, the fine-tuning registry in `smrt_foundation/config.py`, the analysis targets and the report items, and `templates.py` holds the job templates. Fine-tune runs write their tables and checkpoints under `data/03_runs/`, the collectors join them into `data/02_analysis/`, and the figures and tables under `report/` are rendered from those parquets with a hash-checked manifest (`report/MANIFEST.json`).

## Repo

```
smrt_foundation/    the package: model, dataset, normalization, loss, optim, utils,
                    plus the fine-tuning layer (config, chunks, training, selection, scoring, tables)
scripts/            pipeline scripts, finetune.py, score.py, collect.py, partitions.py,
                    scratch_winners.py, encoder_oracle.py, collectors and report_manifest.py;
                    scripts/experiments/ holds the pretraining runs only
configs/            data.yaml: token map, kinetics features, CpG window parameters
analysis/           one-hypothesis diagnostics and monitors, each folder self-contained
report/             one script per manuscript figure or table, rendered by gwf run report
tests/              pipeline-fidelity, fine-tuning and collector tests (tests/readme.md)
archive/            retired code and earlier Part A artifacts kept for provenance (archive/README.md)
workflow.py         the gwf DAG;  templates.py  the job templates;  status.sh  the short status
data/ training_logs/ tracking/   untracked: the stores and runs, TensorBoard events, research record
```

Install the package in editable mode and run the test suite from the repository root:

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest tests/ -v
```

The manuscript is being prepared for submission. The model weights and a concise script for generating embeddings from a BAM are planned to be made available with it.
