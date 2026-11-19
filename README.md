# smrt-foundation

A pretrained model for boosting the label efficiency of PacBio SMRT modification callers. PacBio HiFi reads carry per-base polymerase kinetics that encode base modifications, and supervised classifiers for 5mC and m6A are well established, but each new modification needs a library of validated examples that can be expensive or unavailable. We pretrain a kinetics encoder on an unlabeled corpus of HiFi reads with a masked reconstruction task and show that fine-tuning it beats the same architecture trained from scratch at every training set size on two benchmarks, with the largest gains where labels are scarce. On 5mC at 1k labels the d768 encoder reaches 0.814 AUROC fine-tuned against 0.688 from scratch, a level the from-scratch model needs about 73k labels to match; fine-tuning won 58 of 60 paired runs on 5mC and 60 of 60 on m6A. [STALE: numbers of the earlier encoders and protocol; restate from the rerun.]

## Data

HiFi reads come with two channels per base that a normal sequencing read does not have: pulse width (`pw`, split into `fp`/`rp` for the forward and reverse strands) and interpulse duration (`ipd`, `fi`/`ri`). The polymerase is sensitive to base modifications, so the kinetics carry a per-site footprint of methylation and other damage processes. Both are stored as single-byte codec values in the BAM and are log1p transformed and z-scored online in the dataloader; nothing on disk is normalized.

Three datasets, all held as sharded float16 memmaps under `data/01_processed/` (untracked):

- **Pretraining corpus.** One chimpanzee, ten Revio SMRT cells over ten tissues, no labels. Reads are tiled into non-overlapping 4096-base segments, one per strand view, and the model trains on random 512-base crops. The ssl_64 encoders are pretrained on this store (`yoran_raw_v3.memmap`).
- **5mC benchmark.** The PacBio Sequel II CpG training set: HG002 DNA, one library fully methylated with M.SssI and one untreated, so every CpG of a read carries the library's label. Sliced into 32-base single-strand windows centred on the CpG and split 70/10/10/10 into train/val1/val2/val3 with every read in exactly one partition (`cpg_{pos,neg}_v3.memmap`).
- **m6A benchmark.** The fibertools 2.2 Fiber-seq training set (CHM1), labels from the fibertools GMM calls at 12.9 percent prevalence, 15-base windows padded to 32, same split (`m6a_2_2.memmap`).

Val1 selects the pretraining checkpoint, val2 the fine-tuning checkpoint, val3 is scored once. The 5mC performance is AUROC on a balanced 1M-window val3 subset, the m6A performance is AUPR on the full val3 at natural prevalence. [STALE: both checkpoints are chosen on the selection half of each label budget, drawn from the train split; val3 is scored once, on a fixed 1M-window subset spread over the split, m6A at natural prevalence.]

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

The manuscript grid is d_model/n_layers in 128/4, 256/8, 512/8 and 768/8 with 2, 4, 8 and 12 heads, 1.2M to 72M parameters. The CNN stem is the small-receptive-field variant (`SmrtEncoderSmallRF`, about 27 bases), so each latent stays local inside the 512-base pretraining crop. The downstream readout is the single latent at index 4 of the 32-base window.

**Pretraining** (`SmrtAutoencoderSmallRF`, `MaskedReconstructionLoss`). Kinetics-only masking with probability 0.15 per position dilated by 10 bases, about 80 percent of each crop masked, the masked values set to the channel mean. A deliberately shallow decoder of two transposed convolutions brings the latents back to input resolution and the loss is the MSE on the masked positions. AdamW at 3e-4, weight decay 0.02, 30k warmup steps and a cosine floor of 1.5e-5 reached at 1M steps. Every 10k steps a frozen linear probe on the 5mC val1 windows scores the encoder; the checkpoint with the best probe top-1 is the one every downstream run loads. [STALE: each downstream run picks its milestone by a linear probe on its own label budget, among 16 evenly spaced milestones; the last milestone and the best in-training probe are reference rules.] Four other objective families were tried on the same corpus (contrastive masked prediction in the style of wav2vec 2.0, SimCLR with augmentation and with neighbour-window invariance, a masked autoencoder with a sparse encoder); the in-place masked autoencoder transferred best on the probe. [CHECK: the families were compared on the first build of the corpus and their figure leaves the report.]

**Readouts** (`scripts/finetune.py`). Three series share the data, the seeds and the ladder of 1k, 5k, 10k, 100k and 8M training windows with 5, 5, 3, 1, 1 replicates: the frozen encoder with a shallow head (Linear(d, d/2), GELU, Linear(d/2, 1); head lr 3e-3), the end-to-end fine-tuned encoder (head 3e-3, encoder 3e-5, 30 percent warmup, no early stopping) and the same architecture trained from scratch under the fine-tuning recipe. A frozen randomly initialized encoder is the control for the frozen series. [STALE: thirteen rungs of 1k to 5M total labels, half for training and half for selection, the labels of a budget drawn about one molecule apart, 25 replicates up to 50k and 5 above; a from-scratch baseline with its own searched recipe and an arm on consecutive windows are added.]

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
ShardedMemmapDataset (pretraining) / LabeledMemmapDataset (classification)
```

The mask channel is the last feature column (1.0 padding, 0.0 data); sequence tokens are A=0, C=1, G=2, T=3, N=4 (`configs/data.yaml`). The dataloaders read contiguous blocks of 2048 rows from the shards instead of random rows.

The steps after the raw data are targets of one gwf DAG: `workflow.py` registers the datasets, the experiments (`FINETUNE_EXPERIMENTS`, `SSL_EXPERIMENTS`), the analysis targets and the report items, and `templates.py` holds the job templates. Fine-tune runs write their results into the experiment directory, the collectors join them into `data/02_analysis/`, and the figures and tables under `report/` are rendered from those parquets. [STALE: the experiments are the registry in smrt_foundation/config.py; runs write to data/03_runs/.]

## Repo

```
smrt_foundation/    the package: model, dataset, normalization, loss, optim, utils
scripts/            pipeline scripts, finetune.py, score.py, the collectors;
                    scripts/experiments/<name>/ holds one config.yaml per experiment
configs/            data.yaml: token map, kinetics features, CpG window parameters
analysis/           one-hypothesis diagnostics, each folder self-contained with its outputs
report/             one script per manuscript figure or table, rendered by gwf run report
tests/              pipeline-fidelity and unit tests (tests/readme.md)
workflow.py         the gwf DAG;  templates.py  the job templates;  status.sh  the short status
data/ training_logs/ tracking/   untracked: the stores, the TensorBoard events, the research record
```

[STALE: the package gains config, chunks, training, selection, scoring and tables; scripts/ holds finetune.py, score.py, collect.py, partitions.py, scratch_winners.py and encoder_oracle.py beside the pipeline scripts; scripts/experiments/ holds the pretraining runs only.]

The manuscript is being prepared for submission. The model weights and a concise script for generating embeddings from a BAM are planned to be made available with it.
