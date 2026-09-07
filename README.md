# smrt-foundation

A foundation model for PacBio SMRT reads. The ambition is a downstream classifier built on a pretrained encoder that beats one trained from random init by some meaningful margin, especially in the label-scarce regime where SSL is supposed to help. Several iterates of architecture are tested including a direct analog of wav2vec 2.0 for kinetics, minus the quantization module, an autoencoder, and a SimCLR style contrastive task. The supervised baseline at full data sits at about 82% top-1 on single-strand CpG methylation in a 32 bp window (`supervised_20`). The autoencoder lineage is the SSL family that has produced positive transfer over random init where it beats the supervised analog by around 8 percent top 1 and 10 percent auroc for 10k labels.

## Data

PacBio HiFi reads come with two channels per base that a normal sequencing read does not have: pulse width (`pw`, split into `fp`/`rp` for forward/reverse strands) and interpulse duration (`ipd`, `fi`/`ri`). The polymerase is sensitive to base modifications, so the kinetics carry a per-site footprint of methylation and other damage processes. PacBio resolves dual-strand CpG methylation natively, but most other modifications do not have a public model. 

The current downstream task is binary CpG methylation classification on a single strand: take a 32 bp window centered on a CpG, encode it, attach a shallow head, predict methylated vs unmethylated.

## Projection state

**Supervised baseline.** `supervised_20` reaches about 82% top-1 on full data with a CNN-transformer at d=128, L=4. The v2 of that recipe (`supervised_40_baseline_v2`) was still climbing at epoch 20 (0.808 to 0.818). A capacity sweep across d=128/256/512/768 (`supervised_51_baseline_size_grid`) is in flight on Gefion to test whether v40's plateau is capacity-bound.

**Autoencoder SSL** Two pretext tasks have produced positive transfer over random init, both autoencoders. `ssl_25` (CpG-data autoencoder, ctx=32) reaches 66% linear-probe top-1, a few pp above random-init probe. `ssl_29` (25G OB007 reads, ctx=128) reaches 63%. Fine-tuning the `ssl_25` encoder (`supervised_27`) brings it to 79% top-1, which is a 13pp recovery over the linear probe and within a few pp of the full-data supervised baseline. The full-data comparison is confounded by schedule differences and by pretraining and fine-tuning sharing a distribution, but the more interesting question is the small-n regime, where SSL and pretraining can yield improvements over a purely supervised model in data-abundance. `supervised_47` (random-init data scaling), `supervised_50` (random vs `ssl_55` vs `ssl_57` finetune at 10k / 100k / 8M), and `supervised_51_finetune_ssl58_grid` (random vs `ssl_58` finetune at the same train sizes) are the relevant comparisons.

`ssl_58_autoencoder_grid` is the current scale-up of the working recipe. Same 4-size grid (d128/d256/d512/d768) at ctx=512 with `SmrtAutoencoderSmallRF` (small-RF CNN, r0=27) and `MaskedReconstructionLoss`. The structural argument for it is concrete: the autoencoder loss directly penalizes losing per-position kinetic variation (the signal methylation lives in), it has no projection head and no all-gather in the loss path so none of the dimensional-collapse or NCCL-deadlock pathways from `ssl_57` apply, and the small-RF CNN keeps each latent's receptive field local at ctx=512 rather than smearing it across the whole window. Modern post-`ssl_57` harness: no `accelerator.prepare(scheduler)`, `ChunkedRandomSampler` for sequential shard reads, step-based cadences for probe and resume, step-0 baseline on the random-init encoder, encoder-only `step_<N>.pt` milestones, dual-set pair-val (yoran in-distribution and ob007 held-out). Pass criterion at d=128: probe top-1 at least 0.67 and non-decreasing over the last three evals. The `size_*_long` variants of the same grid extend the cosine tail to a 96h walltime without reshaping the curve, so smaller models that finish the 1M-step schedule get to settle at min-lr instead of being clipped at walltime.

**Contrastive is paused.** Variants `ssl_50` through `ssl_57` either failed to beat the random-init probe or collapsed dimensionally during training. The diagnosis from the `ssl_57` post-mortem is structural: contrastive learning enforces an invariance, and every readily available pair definition tried (within-read crops, neighbor-window pairs, same-tissue pairs) ends up suppressing the per-position kinetic variation that methylation lives in. Lower LR delays collapse without changing the destination. Smaller receptive field does not change the contrastive optimum. Worth revisiting if a fundamentally different positive-pair definition shows up (coverage-based pairs are the most interesting candidate). As mentioned in the manuscript, contrastive can be very powerful if pretraining aligns well with the downstream task, but that isn't the case here until we think of a better way of engineering views that is useful for methylation.



## Shared encoder

All SSL and supervised models share `SmrtEncoder` (`smrt_foundation/model.py`). Forward path:

```
Input [B, T, 4]   (seq token, IPD, PW, pad mask)
  │
  ├─ SmrtEmbedding
  │    nuc: Embedding(5, d/2)            (scaled by sqrt(d))
  │    kin: Linear(2, d/2)               (scaled by sqrt(d))
  │    concat + LayerNorm                →  [B, T, d]
  │
  ├─ CNN: 11 ResBlocks, two stride-2 (4x downsample on T and on the pad mask)
  │    [B, T, d]                         →  [B, T/4, d]
  │
  ├─ Sinusoidal positional encoding
  │
  └─ Transformer (n_layers x Pre-LN attn + 4x MLP)
       [B, T/4, d]                       →  [B, T/4, d]
```

Default d=128, L=4, H=4. Receptive field of the standard CNN is about 107 bp; `SmrtEncoderSmallRF` is about 27 bp, used by `ssl_58` to keep the per-latent receptive field local relative to ctx=512.

## Repo

```
smrt_foundation/    package: model, dataset, normalization, loss, optim
scripts/            data pipeline scripts and per-experiment dirs under scripts/experiments/
configs/            shared configs (data.yaml is the source of truth for token map and CpG pipeline params)
docs/               status.md, experiment_log.md, methodology.md, negative_results.md
analysis/           EDA and probe scripts (each in its own subdir with a plot.py / build.py)
report/             final manuscript plots   
tests/              pipeline-fidelity and unit tests (see tests/readme.md)
workflow.py         gwf DAG orchestrator
templates.py        file for holding the pure functions that create gwf jobs
run.sh / test.sh / plot.sh   environment-detecting submission scripts (largely phased out by GWF)
```

Each experiment lives in its own directory under `scripts/experiments/<name>/` with a `config.yaml` (resources plus hyperparameters) and a `train.py`, often a thin wrapper into a shared loop (e.g. `_shared_train.py` for the size-grid experiments). Archived experiments are submitted with `bash run.sh scripts/experiments/<name>` and the script picks the right backend automatically. New, streamlined versions of the succesful runs are implemnted as a part of the GWF workflow. Job output lands as `<jobid>.out` in the experiment directory rather than `.gwf/logs/`. EDA plots and tests use the same pattern (`bash plot.sh analysis/eda/<name>`, `bash test.sh tests/<file>`). Each training script has an internal `DEFAULT` dict that fills in any keys missing from `config.yaml`, so configs from older experiments still load when the harness gains a new knob.


