# Methodology Log

## 2026-02: Hybrid Embedding (Split Nucleotide + Kinetics)

**Motivation:** PacBio data has two fundamentally different input types: categorical nucleotide tokens (A/C/G/T/N) and continuous kinetics values (IPD, pulse width).

**Method:** `SmrtEmbedding` concatenates a learned `Embedding(5, d/2)` for nucleotides with a `Linear(2, d/2)` projection for kinetics, followed by LayerNorm. Both branches are scaled by `sqrt(d_model)`.

**Justification:** Linear projection preserves numeric relationships between kinetics values (a 2× difference in IPD maps to a 2× difference in embedding space). A shared embedding would force continuous values through a discrete lookup, destroying this structure.

## 2026-02: CNN with 4x Downsampling Before Transformer

**Motivation:** Raw PacBio reads are 4000-20000 bases. Self-attention is O(T^2), making full-length sequences computationally prohibitive.

**Method:** 11 ResBlocks with two stride-2 layers produce 4× downsampling. GroupNorm (not BatchNorm) for per-sample stability. Receptive field ≈ 107 bases.

**Justification:** 4× reduction makes T=4096 sequences tractable (1024 positions for attention). The 107-base receptive field captures multi-base kinetics context. GroupNorm avoids batch-level statistics that could collapse per-read variation.

## 2026-02: Input-Level Masking (Not Latent-Level)

**Motivation:** Original `Smrt2Vec` masked at the latent level (after CNN). The CNN's 107-base receptive field meant adjacent unmasked latents shared 96% of input bases with masked positions, making reconstruction trivially easy.

**Method:** `Smrt2VecInputMask` zeros kinetics channels (IPD, PW) at the input level before the CNN. Sequence tokens are preserved. A conservative downsampling rule maps input masks to latent masks (any overlapping masked input → latent is masked).

**Justification:** Information genuinely disappears at the input. The CNN cannot fill in missing kinetics from overlapping receptive fields. Forces the encoder to learn from broader context rather than local interpolation.

## 2026-02: Per-Read MAD Normalization for SSL Memmaps

**Motivation:** Raw kinetics values vary across reads due to sequencing conditions (polymerase speed, loading concentration). Global z-score is sensitive to outliers.

**Method:** `normalize_read_mad` applies per-read: log1p → subtract median → divide by MAD × 1.4826 (consistency constant for Gaussian equivalence).

**Justification:** MAD is robust to outliers (a single extreme IPD value doesn't distort the entire read's normalization). Per-read normalization removes inter-read variation while preserving intra-read kinetics patterns.

## 2026-02: Global KineticsNorm for Online Normalization

**Motivation:** Per-read MAD normalization requires the full read at inference time (not available for short CpG windows). Need a normalization that works on fixed-length windows.

**Method:** `KineticsNorm` computes global mean/std from a sample of the training data (excluding padding positions), then applies log1p + z-score normalization to each window independently. Same instance shared between pretraining and probe evaluation.

**Justification:** Global statistics are stable and reproducible. Sharing the normalization instance between SSL and downstream prevents distribution shift at transfer time (a lesson from experiment 21 where separate normalization caused mismatch).

## 2026-02: Separate Positive/Negative Shard Directories for Labeled Data

**Motivation:** CpG methylation is a binary classification task. Need balanced training data from methylated and unmethylated reads.

**Method:** `LabeledMemmapDataset` loads from two directories (pos/neg). Labels are assigned based on directory membership (pos=1.0, neg=0.0). Optional balancing truncates to `min(len(pos), len(neg))` shards.

**Justification:** Keeps data generation simple (one script per condition). Directory-based labeling avoids encoding labels in the tensor format. Balance option prevents class imbalance from dominating BCE loss.

## 2026-02: Center-Position Classification Head

**Motivation:** CpG methylation is a site-specific prediction. A fixed-length context window is centered on the CpG site.

**Method:** `DirectClassifier` extracts the center position from the encoder output: `c[:, T//2, :]` → MLP → logit. No pooling or attention aggregation.

**Justification:** The CpG site is always at the center by construction. Using only the center position avoids diluting the signal with flanking context that may not be informative. Simpler than attention pooling with fewer parameters to overfit.

## 2026-03: AgInfoNCE with max_negatives Subsampling

**Motivation:** Input-level masking with p_mask=0.15 produces many masked positions. With 8 GPUs and all_gather, the similarity matrix can exceed GPU memory.

**Method:** `AgInfoNCE` optionally subsamples masked positions to `max_negatives` before computing the similarity matrix. Targets are gathered across all ranks for more negatives.

**Justification:** Subsampling keeps memory tractable without fundamentally changing the contrastive objective. More negatives (via all_gather) make the task harder and the representations more discriminative.

## 2026-03: Shallow Decoder for Masked Autoencoder

**Motivation:** A deep decoder can reconstruct inputs from minimal encoder features, allowing the encoder to be lazy.

**Method:** `SmrtDecoder` has only two ConvTranspose1d layers (4× upsampling to reverse CNN) and a single linear layer (d→2 kinetics channels).

**Justification:** With minimal reconstruction capacity in the decoder, the encoder must learn rich, informative representations to support accurate kinetics reconstruction. This is the same design principle as MAE (He et al., 2022): asymmetric encoder-decoder where the encoder does the heavy lifting.

## 2026-03: Pretraining Data Scale Must Exceed Labeled Data

**Motivation:** Exp 27 fine-tuned the exp 25 autoencoder encoder and reached 79% — 3pp below the supervised baseline trained from scratch (82%). The pretraining data (CpG memmap with labels removed) is a subset of the fine-tuning data (same CpG memmap with labels). At a 1:1 unlabeled:labeled ratio, pretraining provides no information advantage.

**Observation:** wav2vec 2.0 uses 10-6000x more unlabeled data than labeled. The SSL value proposition is leveraging abundant unlabeled data that can't be labeled. When pretraining and fine-tuning use the same data, pretraining adds only a different loss function's inductive bias, not additional information.

**Implication:** Future pretraining experiments should use a larger unlabeled corpus (e.g., the full ob007_raw.memmap at ~839K reads) and fine-tune on a smaller labeled subset. The data regime mismatch (full reads vs CpG windows) remains a challenge but fine-tuning may bridge it where linear probing couldn't.

## 2026-03: SSL on Downstream Data Distribution (CpG Windows)

**Motivation:** Experiments 21-24 trained SSL on full-read segments (ob007_raw.memmap, context=4096 or 128) but evaluated on 32-base CpG windows. Three mismatches: data distribution (genome-wide vs CpG-biased), context length (128→32), and normalization statistics. All three compound to prevent transfer.

**Method:** Experiments 25/26 train SSL directly on the CpG memmap data (pos + neg combined, labels discarded). Context=32 matches the probe exactly. KineticsNorm computed from CpG data. Both autoencoder and contrastive architectures tested head-to-head on the same data.

**Justification:** This is a diagnostic experiment. If probe accuracy improves significantly, the bottleneck was data regime, not the pretraining objective. If it doesn't, the reconstruction/contrastive loss itself is insufficient for learning discriminative methylation features regardless of data. Reduced mask_size from 10 to 5 (proportional to shorter context: 5/32 ≈ 10/64).

## 2026-03: Cosine Schedule with 25% Warmup

**Motivation:** Transformer training is sensitive to learning rate scheduling. Too-fast warmup destabilizes attention weights; no warmup causes divergence.

**Method:** Linear warmup over 25% of total steps, then cosine decay to 5% of peak LR.

**Justification:** 25% warmup is conservative but stable for the relatively small model (128d, 4 layers). Cosine decay is smooth and avoids the sharp transitions of step schedules. The 5% minimum LR floor prevents complete stagnation in late training.

## 2026-03: Data-Budget Controlled Comparison (exp 28)

**Motivation:** Exp 27 (fine-tuned autoencoder encoder) reached 79% vs exp 20's 82%, but the comparison is confounded: exp 20 trains on the full dataset while exp 27 uses ds_limit=20M. The 3pp deficit might be explained by data budget alone rather than pretraining being harmful.

**Method:** Exp 28 reruns exp 20's DirectClassifier from scratch with ds_limit=20M, matching exp 27's data budget exactly. All other hyperparameters (lr=3e-3, 20 epochs, single-stage optimizer) remain identical to exp 20.

**Justification:** This is the minimal control needed to interpret exp 27. If exp 28 also lands at ~79%, the deficit is from the smaller data budget, not from pretraining. If exp 28 still reaches ~82%, pretraining is actively hurting by 3pp under these conditions.

## 2026-03: Random Cropping for Large-Scale Pretraining (exp 29)

**Motivation:** Previous SSL experiments pre-segment reads into fixed windows, creating a fixed-size dataset. With 839K reads and context=128, this yields ~27M windows. Training for 3000 epochs on a fixed dataset would simply overfit reconstruction.

**Method:** Instead of pre-segmenting, exp 29 randomly crops a 128-base window from each 4096-base read at each epoch. The crop position is sampled uniformly at runtime, so the model sees different subsequences every epoch. This creates a virtually infinite dataset from the same reads.

**Justification:** Random cropping makes long training schedules meaningful: 3000 epochs x 839K reads = 2.5B training windows, each unique. This is the first experiment with a genuine data scale advantage over the labeled CpG data (~40M windows). The 128-base crop length matches exp 24's context while being large enough for the 107-base CNN receptive field.

## 2026-03: Receptive Field Logging

**Motivation:** The CNN's receptive field determines how much local context the encoder uses at each position. When comparing experiments with different kernel configurations or context lengths, the effective receptive field relative to context is an important architectural parameter.

**Method:** `model.encoder.cnn.r0` is computed from the CNN's kernel sizes and strides and logged to both stdout and TensorBoard at training startup.

**Justification:** Avoids manually re-deriving the receptive field from kernel configs when reviewing experiment logs. Makes it immediately visible whether the receptive field exceeds the context window (which would mean every output position sees the entire input).

## 2026-04: Small-RF CNN Variant (CNNSmallRF, r0=27)

**Motivation:** Empirical measurement of the mask-sampling geometry in `scripts/experiments/ssl_26_cpg_contrastive/measure_mask_fractions.py` and the receptive-field comparison across exp 21/23/26 revealed a structural problem at ctx=32: the default CNN's receptive field (107) exceeds the context (32), so every CNN output latent is a function of the entire input. Masked-prediction SSL objectives (both contrastive and autoencoder) implicitly depend on per-latent locality — the "predict the missing position given the surrounding context" framing is degenerate when the context IS the entire input. This is the same architectural issue regardless of `p_mask`, `mask_size`, or the specific loss. Exp 25's autoencoder nonetheless reached ~66% probe and exp 27's fine-tune reached 79%, 3pp short of the supervised baseline (82%); the A1 hypothesis is that restoring locality closes that gap.

**Method:** `CNNSmallRF` (`smrt_foundation/model.py`) is a new CNN class with 4 ResBlocks (k=3, k=3, k=3 stride=2, k=3 stride=2) instead of the default's 11 blocks. Receptive field drops from 107 to 27, which fits comfortably inside ctx=32. The 4× downsampling ratio is preserved so latent counts and positional geometry match the default encoder at equal contexts — probe head, decoder, and SSL wrapper return signatures are all unchanged. Two companion classes (`SmrtEncoderSmallRF`, `SmrtAutoencoderSmallRF`) wrap the new CNN and inherit all forward-path methods from their non-variant parents by calling `nn.Module.__init__` to skip the parent constructor. State-dict keys are not interchangeable with the default classes because the ResBlock counts differ; these are fresh-training-only variants.

**Justification:** A1 is the minimum-viable architectural test of the RF hypothesis: one new encoder class, zero new data pipelines, zero new loss functions, zero new probe infrastructure. If exp 30 (autoencoder at ctx=32 with CNNSmallRF) matches or beats exp 25, the RF mismatch was a contributing factor. If exp 30 goes on to fine-tune ≥82%, the mismatch was the dominant remaining bottleneck and the foundation-model target is hit. If exp 30 matches exp 25 at ~66% and fine-tunes at ~79%, the RF was not dominant and the remaining gap must come from elsewhere (loss objective, optimizer schedule, or data scale). In all three cases the result is informative and bounds the next decision.

The RF=27 choice is conservative: 27/32 ≈ 0.84 of the context window, which leaves enough latent diversity for per-position representations to differ without losing so much kinetic context that the encoder starves. Smaller alternatives (RF=19 with 2 stride blocks, or patch embedding with RF=4) are available as follow-up variants if A1 partially resolves the gap.

## 2026-04: SimCLR Instability Diagnostics (grad_norm, embed_z_std, embed_z_norm)

**Motivation:** `ssl_51_simclr_grid_r1/size_d768_L8` ran on the full `ob007_raw.memmap` for 30 h / 55 epochs and collapsed: NT-Xent loss descended from 7.0 to 6.5, then spiked to ~7.8 (near the `log(2N-1) ≈ 8.32` upper bound for effective batch 2048) and plateaued there; probe_top1 decayed from 0.61 on the first eval to 0.50. The d128/d256/d512 points in the same grid trained cleanly under the reduced-data regime (0.63/0.65/0.675 best probe_top1) with identical code, so the failure was specific to the large-model + full-data combination. Loss trajectory (down then up, not monotone-down) ruled out the "shortcut / overfitting" label — under a shortcut the SSL objective gets easier, not harder. Without step-level instrumentation we cannot distinguish the two leading candidate mechanisms (mid-training gradient explosion versus dimensional collapse of the projection), and therefore cannot choose between the fixes that those mechanisms imply (gradient clipping + lower `max_lr` versus longer warmup / larger effective batch / architectural regularizer).

**Method:** Three scalars are logged per training step in `_shared_train.py`, alongside `train_loss`, `learning_rate`, and `epoch`:

- `grad_norm` — total L2 norm across all model parameters, returned by `accelerator.clip_grad_norm_(model.parameters(), max_norm=float('inf'))` immediately after `accelerator.backward(loss)` and before `optimizer.step()`. `max_norm=inf` means "report but do not clip." Swapping in a finite value at the same call-site enables clipping without further restructuring.
- `embed_z_std` — mean over the 128 projection channels of the per-channel standard deviation across the concatenated `[z1; z2]` batch, computed under `torch.no_grad()` on the raw projection outputs *before* NTXent's internal `F.normalize`. Approaches 0 under dimensional / representation collapse.
- `embed_z_norm` — mean L2 norm of the unnormalized projection vectors. Tracks absolute embedding scale; useful for distinguishing "representations collapsed to the origin" from "representations collapsed onto a low-dimensional subspace of the sphere."

All three are reduced across ranks via `accelerator.reduce(..., reduction='mean')` so they report global state, not a single rank's slice.

**Justification:** The two mechanisms have distinguishable signatures in these scalars. A grad-norm that spikes or climbs monotonically in the window just before the loss blow-up points at a training-instability / no-grad-clip failure and argues for `clip_grad_norm_(..., 1.0)` plus a lower `max_lr` for the largest model. A flat or falling grad-norm while `embed_z_std` decays toward zero points at dimensional collapse and argues for longer warmup, larger effective batch (gradient accumulation), or a method with an explicit decorrelation term (VICReg / Barlow Twins). The metrics cost one extra `accelerator.reduce` + `.item()` sync per step on three scalars, which is negligible against the per-step compute of a 102M-parameter model. They are purely observational — no training math changes — so they can be added mid-sweep without invalidating comparisons against earlier runs from the same shared loop (comparisons on `train_loss` / `probe_top1` remain apples-to-apples; the new scalars are simply absent from prior TB event files).

## 2026-04: Persistent Normalization Stats in Checkpoints

**Motivation:** Every training script that uses `KineticsNorm` samples ~1M data points to compute mean/std statistics at startup. Those stats are what the model is actually trained on — a `(log1p(x) - mean) / std` transform on kinetics channels [1, 2]. At inference time a new input has to be normalized with the *same* stats or the model sees a distribution shift it was never trained to handle. Two prior patterns each had a failure mode:

1. **Recompute stats at inference time.** Re-instantiating `KineticsNorm(inference_data)` fits fresh statistics from whatever data is on hand. Only safe if that data exactly matches the training distribution, and even in that case the random sampling adds ~1e-4 of noise vs the training stats. On a novel BAM (different sample, different polymerase conditions), this normalizes out the exact distribution shift the model needs to see.
2. **Reimplement the save boilerplate in every train.py.** Before this change, any experiment that persisted stats wrote `{'norm_means': norm_fn.means.detach().cpu(), 'norm_stds': norm_fn.stds.detach().cpu(), 'norm_log_transform': norm_fn.log_transform}` by hand. Three lines of duplicated boilerplate, with no canonical key schema kept in sync between training scripts and inference code.

**Method:** `KineticsNorm` now exposes a three-method API for stats persistence (`smrt_foundation/normalization.py`):

- `norm_fn.save_stats()` — instance method. Returns `{'norm_means', 'norm_stds', 'norm_log_transform'}` with tensors detached to CPU. Ready to merge into a `torch.save(...)` dict via `**` unpacking.
- `KineticsNorm.load_stats(state)` — classmethod. Extracts the three `norm_*` keys from either a full checkpoint dict or a bare stats dict (other keys are ignored). Defaults `norm_log_transform=True` when absent. Delegates internally to `from_stats`.
- `KineticsNorm.from_stats(means, stds, log_transform=True, eps=1e-8)` — classmethod. Low-level constructor that takes raw tensors directly. Kept for callers that already have stats in hand; most code with a checkpoint should use `load_stats` instead so the key schema stays in one place.

**Integration template for a new train.py:**

```python
from smrt_foundation.normalization import KineticsNorm

# ... dataset setup ...
train_norm_fn = KineticsNorm(tmp_ds, log_transform=True)

# ... training loop ...

# Per-epoch (or final) checkpoint save:
torch.save({
    'model_state_dict': unwrapped.state_dict(),
    'encoder_state_dict': unwrapped.encoder.state_dict(),
    'config': config,
    'epoch': epoch,
    'metrics': metrics,
    **train_norm_fn.save_stats(),   # drops in norm_means, norm_stds, norm_log_transform
}, save_path)
```

**Inference template:**

```python
import torch
from smrt_foundation.normalization import KineticsNorm

ckpt = torch.load('scripts/experiments/<name>/checkpoints/epoch_NN.pt', map_location='cpu')
# ... reconstruct model from ckpt['config'] and load ckpt['model_state_dict'] ...
norm_fn = KineticsNorm.load_stats(ckpt)   # reads norm_* keys, ignores everything else

with torch.no_grad():
    logits = model(norm_fn(x))
```

**When to apply this:** any new training script under `scripts/experiments/` that uses `KineticsNorm` — which should be all of them going forward, since `ZNorm` is deprecated in favor of `KineticsNorm` (they are equivalent on no-padding CpG data; `KineticsNorm` additionally handles padded SSL data correctly). The only line to add is `**norm_fn.save_stats()` inside the `torch.save(...)` dict. No per-script key management, no reimplementation of the detach/CPU incantation.

**When NOT to apply this:** if a script's checkpoint is purely a throwaway (smoke-test runs, benchmark scripts that never load back), skipping `save_stats` is fine. Any checkpoint that might be loaded for inference, fine-tuning, or probe evaluation should include the stats.

**Justification:** 
- *Single source of truth.* The `norm_*` key schema lives in exactly one place (`save_stats` / `load_stats`). If it ever changes — say, to include an `eps` field or version number — only those two methods need updating, with no audit across every train.py and inference script.
- *Bit-exact reproducibility.* Verified end-to-end: `train_norm_fn(x)` and `KineticsNorm.load_stats(ckpt)(x)` produce identical outputs at float32 precision, not "within sampling noise". This matters because a 1e-4 shift in normalization is enough to nudge near-boundary CpG classifications across threshold.
- *No training data required at inference.* Re-instantiating `KineticsNorm(ds)` needs the full training dataset on disk to sample from. `load_stats(ckpt)` only needs the checkpoint file, which is useful for deployment, cross-cluster reproducibility, and sharing a model without shipping the corpus.
- *Symmetric API.* `save_stats()` on the training side pairs 1:1 with `load_stats()` on the inference side. Any code reviewer can read a single line (`**norm_fn.save_stats()`) and immediately know what's in the checkpoint and how to load it back.

## 2026-04-28: Contrastive SSL experiments named for the invariant encoded

**Decision:** Contrastive (SimCLR-family) SSL experiments are named for the *invariant the encoder is being asked to learn*, not the architectural mechanism. The invariant is the property of the input that the encoder is trained to ignore — equivalently, the property that defines what makes two views a positive pair.

Examples:
- `ssl_56_simclr_neighbor_invariance` — positives are nearby windows on the same molecule; encoder asked to be invariant to small position shifts.
- A future `ssl_NN_simclr_strand_invariance` — positives are fwd and rev kinetic passes of the same molecule; encoder asked to be invariant to which strand the polymerase traversed.
- *Not:* `ssl_56_simclr_localpair` (mechanism description), `ssl_56_simclr_lnhead_v2` (architectural revision label).

Sub-experiment subdirectories within a single contrastive experiment can describe the *parameter being varied* (e.g., `gap_16/`, `gap_32/` in ssl_56) — that's a property of the sweep design and doesn't violate the convention.

Architectural tweaks orthogonal to the invariant (e.g., `ssl_55_simclr_grid_lnhead` — a LayerNorm fix to the projection head) keep the mechanism-based naming, since they're testing a fix to the architecture given the invariant, not exploring a different invariant.

**Justification:**
- *Experiment log readability.* The log becomes a record of which invariants did or didn't transfer to the downstream task (CpG methylation classification), not a list of loss formulations or architectural revisions. Two contrastive runs with the same architecture but different positive-pair definitions are testing fundamentally different hypotheses about what features transfer; the directory name should make that explicit.
- *Future-proofing.* When the project moves on from contrastive SSL or adds non-SimCLR contrastive methods (e.g., MoCo, DINO), the invariant-named directories still describe what was learned. A method-named directory (`ssl_NN_simclr_*`) becomes meaningless if the method is later replaced.
- *Discoverability.* When asking "have we already tested whether the encoder should be position-invariant within a read?", the answer is in the directory name, not in the README of one of N similarly-named runs.

**Scope:** This convention applies to *contrastive* (positive/negative pair) SSL only. Masked-prediction SSL (Smrt2Vec, autoencoder lineages) names by mechanism since the invariant framing doesn't directly apply — there's no positive/negative pair, only "predict the masked thing." Supervised experiments name by what they're testing (data scaling, baseline control, etc.).

## 2026-05: Single-Pass BAM → Labeled Memmap for Tissue Classification

**Motivation:** The tissue-provenance classification task needs windowed reads with per-read tissue labels. The existing `yoran.zarr` does not store `read.query_name`, so it cannot be joined to `yoran_read_labels.txt` post-hoc without a second BAM pass to recover names. Any drift between the two passes would silently shift labels relative to data and produce plausible-looking but wrong accuracy. For a feasibility study, that's the worst possible failure mode.

**Method:** `scripts/bam_to_labeled_memmap.py` walks the BAM once and writes data shards, a labels sidecar, and a `manifest.parquet` in the same iteration loop. Label assignment, kinetics extraction, crop, and shard write all happen at the same point in the same loop, so the row at `(shard_idx, row_idx)` and the label at `labels_NNNNN.npy[row_idx]` are produced together. Misattribution is structurally impossible. Per-tissue read names are pre-sampled from the labels file (not from the BAM) so the cap is unbiased w.r.t. BAM read order.

**Justification:** Skips a 1.6 TB intermediate zarr we don't need for this task and removes the names-out-of-sync silent-failure mode. The manifest is the load-bearing artifact for tests, downstream cell-level splitting, and per-tissue diagnostics; keeping it as a separate parquet (rather than baking labels into shard filenames or the data tensor) lets the same memmap be split read-level OR held-out-cell without rebuilding.

**Manifest as the single source of truth for labels.** An earlier revision also wrote a `labels_NNNNN.npy` sidecar parallel to each data shard, carrying `(tissue_id, cell_id)` per row. That redundancy was dropped: the manifest already has those columns plus `read_name`, `cell_str`, `tissue_str`, `crop_start`, and `read_length`, so a separate sidecar adds maintenance burden without adding information. `TissueMemmapDataset` (in `smrt_foundation/dataset.py`) reads the manifest at construction time, applies an optional polars `filter_expr` for train/val splitting, and indexes shard slices on demand.

## 2026-05: Raw uint8 on Disk; Online Normalization in the Dataloader

**Motivation:** Different normalization schemes (per-read MAD on the cropped window, per-batch z-score, no normalization, learned normalization) each have different transfer-time properties. Baking one scheme into the persisted artifact (as `zarr_to_memmap_instanceNorm.py` does) locks future experiments into that one choice.

**Method:** `bam_to_labeled_memmap.py` writes `dtype=uint8` shards holding the raw BAM tag values (sequence tokens, fi/fp/ri/rp, optional sm/sx) with no log1p or MAD transform. `schema.json` records `"normalize": "none"`. The dataset class is responsible for casting to float and applying whatever normalization the experiment wants.

**Justification:** Storage halves vs float16, IO is faster, and normalization choice becomes an experimental knob rather than a one-way commitment. Matches the precedent already in `bam_to_zarr.py` and `zarr_to_methyl_memmap_v2.py`, which store raw bytes; the older `zarr_to_memmap_instanceNorm.py` is a legacy pattern not propagated forward.

## 2026-05: Forward + Forward-Aligned-Reverse Kinetics in Each Window

**Motivation:** PacBio CCS reads have kinetics from two passes of the polymerase: `fi/fp` from the forward strand and `ri/rp` from the reverse. Both carry independent information about base modifications and polymerase damage. The methyl-classification path (v2 pipeline) already uses both via separate forward and reverse views per CpG window; for tissue classification a single per-read window is enough, but discarding half the kinetics signal would be a needless loss.

**Method:** Each output row of `bam_to_labeled_memmap.py` carries both kinetics views aligned to the same forward-strand position. Channels are `[seq, fi, fp, ri, rp, *optional_tags, mask]`. PacBio stores `ri[i] / rp[i]` in reverse order (i.e., `ri[i]` is the kinetics measured at forward-strand position `L-1-i`); we reverse the per-read array (`ri[::-1].copy()`) before slicing so column `j` of the output row corresponds to forward-strand position `crop_start + j` for all four kinetics columns.

**Justification:** Aligning all kinetics to a single forward-strand frame lets a position-aware encoder consume both signals at the same coordinate without a second view, and it sidesteps the v1 archived-script bug that flipped only the sequence and kinetics jointly with `np.flip` on the whole read (which silently misaligned `ri/rp` against the reverse-complemented sequence). Doing the alignment via explicit reverse-indexing matches `zarr_to_methyl_memmap_v2.py:136-139` and keeps the cropping operation a single contiguous slice across all columns.

## 2026-05: Random Crop at Build Time, Determinstic per Seed

**Motivation:** PacBio HiFi reads are typically 10-25 kb. A `context=4096` window covers a small fraction of any one read. Choosing which crop to keep on disk has consequences: deterministic center-crop biases away from start-of-read polymerase warmup; multiple non-overlapping crops per read inflate effective sample size and risk train/val leakage at the read level; random crop at training time precludes a fixed-shape memmap.

**Method:** One random crop per accepted read, drawn at build time from a single `np.random.RandomState(seed + 1)` advancing once per accepted read in BAM iteration order. A separate `RandomState(seed)` drives per-tissue read-name sampling so changing `--tissues` or `--max_reads_per_tissue` doesn't shift crop draws via shared RNG state. The crop start is recorded in `manifest.parquet` so tests can reconstruct the exact slice from the BAM.

**Justification:** Matches the existing pattern in `zarr_to_methyl_memmap_v2.py:207`. Avoids `hash(read.query_name)` for per-read seeding because Python's `hash()` is randomized across processes via `PYTHONHASHSEED` and would silently break determinism. BAM iteration order is itself deterministic, so a single advancing RNG suffices and the dataset is fully reproducible from `--seed`.

## 2026-05-12: Four-Way CpG Partition for Clean SSL → FT Comparison

**Motivation:** The in-training SSL probe and the supervised FT validation read the same files. Probe-eval and FT-val both point at `data/01_processed/val_sets/cpg_pos_v2.memmap/val` and `cpg_neg_v2.memmap/val`. The train/val split is deterministic (seed=42, 80/20, set in `scripts/zarr_to_methyl_memmap_v2.py:155-246`), so the same 20% of CpG-windowed reads is the probe target on every SSL checkpoint and the validation target on every FT run. `scripts/utils/select_best_ssl_checkpoint.py:187-204` then picks the SSL checkpoint with the highest smoothed `probe_top1` on that partition, and FT initializes from it. The val_top1 that FT reports is then a number measured on reads the SSL selection had already optimized for. This is implicit val-set selection across roughly 100 checkpoints per SSL run, and the resulting FT numbers are biased upward on the SSL-init arm. The random-init FT arm does not get this advantage, so the SSL → FT lift we have been reporting is asymmetrically inflated.

The bias is not catastrophic in magnitude. For N=100 checkpoints and probe noise around 0.5-1pp top-1, the expected over-selection from picking the max is in the 1-3pp range. But that is roughly the size of the LP→FT gap that supervised_53 is built to study, so the puzzle of "ssl_58 has a small LP→FT gap at scale" may partly be an artifact of this leakage rather than a real phenomenon about top-layer reconstruction-saturation. F1-F4 cannot cleanly resolve their target hypotheses while the comparison metric is biased.

There is a second, distinct selection step that also needs an unbiased partition: the FT-recipe comparison. supervised_53 runs four treatments (midlayer, lpft_lldr, decoder_init, recipe_match), and within each SSL experiment we want to pick the best treatment. If we use one held-out partition to do both the SSL ckpt selection *and* the FT recipe selection, then any cross-experiment comparison reads from a partition that has been selected on twice. The clean structure is one held-out partition per selection step, plus one for the final cross-experiment comparison.

**Probe mechanics for reference.** The probe is a single `nn.Linear(d_model, 1)` trained with Adam (lr=3e-3, 3 epochs, BCE-with-logits) on center-latent-pooled features from the frozen encoder; `scripts/experiments/ssl_58_autoencoder_grid/_shared_train.py:208-224`. It already has *separate* config-key pairs for probe-train (`probe_pos_train` / `probe_neg_train`) and probe-eval (`probe_pos_val` / `probe_neg_val`), so the four-way refit needs no changes to the probe's internals; it is purely a data-layout change.

**Method:** Regenerate the CpG memmaps with a four-way partition rather than the existing two-way.

- Extend `scripts/zarr_to_methyl_memmap_v2.py` to support a four-way split: `train` / `val1` / `val2` / `val3`, with distinct seeds per partition so that adding val2/val3 does not perturb the existing val1 (= existing val) reads by construction. Sketch sizing: `train` ~ 65-70%, `val1` ~ 10%, `val2` ~ 10%, `val3` ~ 10-15%. Existing `cpg_{pos,neg}_v2.memmap/val` is renamed in place to `cpg_{pos,neg}_v2.memmap/val1` (zero-cost rename), and the new `val2/` and `val3/` directories are carved out of the existing `train/`.
- Roles per partition:

  | Partition | Used by | Role |
  |---|---|---|
  | `train` | FT encoder+head training, probe-head training | training data |
  | `val1` | probe-eval, `select_best_ssl_checkpoint.py` | SSL checkpoint selection |
  | `val2` | FT in-training tracking, FT recipe selection within an experiment (e.g., which of F1-F4 wins for a given SSL ckpt) | within-experiment FT selection |
  | `val3` | cross-experiment final reporting, one shot per question | the only number that appears in the experiment log / README |

- Config plumbing on the SSL side: `probe_pos_train` / `probe_neg_train` point at new `train`; `probe_pos_val` / `probe_neg_val` point at `val1`. This is the same code path the probe already runs; only the directory paths change. SSL probe history from past runs remains comparable.
- Config plumbing on the supervised side: new keys `pos_data_train` / `neg_data_train` point at new `train`; existing `pos_data_val` / `neg_data_val` point at `val2`; new keys `pos_data_test` / `neg_data_test` point at `val3`. `scripts/ds_grid_v3.py:442-444` already constructs `val_ds` from the val keys; add a parallel `test_ds` construction and a single end-of-training forward pass that writes `test_top1` / `test_loss` to the run's metrics output.
- Reporting discipline: `test_top1` is the only number that gets read into the experiment log, the README, or any cross-experiment summary. `val_top1` (now measured on val2) is for picking the best step within a single FT run and for comparing recipes inside a single experiment. Probe `val1` accuracy stays as the SSL selection metric. If a future analysis loops over multiple FT recipes and picks "the best one on val3," val3 stops being clean for that report — discipline is to fix the recipe ahead of time or use val2 for the recipe selection, and reserve val3 for one shot.

**Dataflow and why shared `train` between the probe and FT is not contamination.** The four partitions are consumed in a specific temporal sequence per SSL experiment:

1. *SSL pretraining.* The encoder trains on `yoran_raw.memmap`, not on any CpG partition. Encoder checkpoints save every 10k steps to disk.
2. *In-training probe* (called every 10k steps during SSL). For each saved checkpoint, fit a fresh 1-layer linear head on `train` features (3 epochs, frozen encoder, BCE), measure top1 on val1, log `probe_top1` to `probe_history.csv`, throw the head away. The encoder on disk is byte-identical before and after.
3. *SSL checkpoint selection.* Across the roughly 100 checkpoints in an SSL run, `select_best_ssl_checkpoint.py` picks the step with the highest smoothed `probe_top1`. This is the only place val1 enters any selection decision.
4. *FT.* Load the selected encoder, initialize a new head, train the full encoder + head on `train`. Track in-training metrics on val2 every N steps. Save FT checkpoints.
5. *FT recipe selection* (across F1-F4 within one supervised_53 experiment). Whichever treatment scores highest on val2 is the winner for that SSL experiment.
6. *Cross-experiment final report.* The winning (SSL ckpt × FT recipe) configurations across SSL experiments are evaluated one shot each on val3. These are the only numbers that appear in the experiment log or README.

A natural concern looking at this flow: the probe head fits on `train` in step 2, and FT also trains on `train` in step 4. Both consume the same data. Is that a contamination path into the val3 number reported in step 6?

No. The two uses of `train` are structurally disconnected. The probe head's weights are discarded after each call, and the encoder is frozen during the probe (`with torch.no_grad()` in `_shared_train.py:218`), so probe gradients never touch the encoder. The checkpoint loaded in step 4 is byte-for-byte what step 1 produced. Whatever the probe did with `train` does not propagate into the model FT trains.

What the probe does propagate forward is a single scalar per checkpoint: `probe_top1` on val1, used in step 3 for selection. Both `probe_top1` (a function of train→val1 generalization) and the eventual `FT_val3` (a function of train→val3 generalization) are noisy estimates of the same underlying quantity, namely how well does this encoder's features support a CpG classifier trained on `train`. Because val1 and val3 are random IID subsets of the same population, the encoder that maximizes `probe_top1` on val1 is approximately the encoder that maximizes the underlying quantity, plus selection noise. The `FT_val3` measurement is on a different sample, so the selection inflation regresses to the mean. The 1-3pp bias from max-of-N selection lives on val1, not on val3.

A concrete way to feel this: imagine running the whole pipeline twice with the same `train` reads and the same SSL checkpoints, but different RNG seeds for the val1/val2/val3 carving. The checkpoint that wins `probe_top1` might differ between the two seeds (different selection noise drawing different "winners"), but the `FT_val3` numbers averaged across the two runs converge to the same underlying value. That is the property "val3 is unbiased" cashes out as.

Where shared `train` does matter is for the external validity of the result, not its leakage status. If `train`, val1, val2, and val3 are all carved from a single CpG corpus (one sequencing batch, one tissue, one instrument), every metric we measure is conditioned on that distribution. We have no answer to "how does the model generalize to data drawn from a different distribution." That is a real limitation, but it is not selection contamination, and adding a separate `probe_train` partition would not improve it. Only acquiring genuinely held-out external data would.

**Backwards compatibility.** Full backwards compat is not achievable because old `train` ∪ old `val` is the entire dataset, so any new partition is drawn from one of the two. Choosing existing val as the new val1 (zero role change for the probe) and carving val2/val3 out of existing train preserves the SSL probe history exactly and keeps `val3` disjoint from old FT *training* data. But old FT models were initialized from SSL checkpoints selected on the old probe-val set (which is the new val1), and old probe-val is a strict superset of new val3 reads' surrounding population, so old runs' val3 numbers are still SSL-selection-contaminated by the ~1-3pp described above. Practical implication:

- Past SSL probe trajectories (the `probe_history.csv` files across the ssl_58 grid) are byte-identical valid under the new scheme; the partition they were measured on is now named val1.
- Past FT runs (supervised_27, supervised_50, supervised_51) cannot produce truly unbiased numbers under the new scheme without re-training. Their existing val_top1 numbers (now measured on what is val2 + val3 reads combined) remain useful as upper bounds.
- supervised_53 (F1-F4) was built but had not yet submitted at the time the leakage was found, so it can be the first wave to produce unbiased val3 numbers.

**Justification:** The four-way partition is the minimum that supports the two distinct selection steps already in the pipeline (SSL ckpt selection on val1; FT recipe selection on val2) plus one held-out partition for the cross-experiment report (val3). Three partitions are not enough: pooling SSL ckpt selection and FT recipe selection on the same val partition reproduces the leakage one level up. Five would be overkill: there is no third selection step inside a single FT run that would need its own protected partition; in-training step selection within FT is what val2 already covers.

The cleanest property of this scheme is that the probe path needs no code change. Its internal train/eval separation already exists; we are only relabeling the directory it points at on the eval side. The behavioral change is entirely on the supervised side, where FT grows a second eval pass (`test_top1` on val3) at the end of training.

Compute cost is trivial. Regenerating the v2 memmaps is a few hours of single-node CPU work. The final `test_top1` eval at FT time is a single forward pass over roughly 10% of the val-equivalent data. No GPU training is repeated.

## 2026-05-19: Four-Way Partition Implementation — Equal Vals, Reuse v2 Path

**Decision:** The four-way partition (2026-05-12) is implemented in `scripts/zarr_to_methyl_memmap_v2.py` with two deviations from the original sketch.

1. **70 / 10 / 10 / 10** (equal val partitions), not 60 / 20 / 10 / 10. The original sketch reused the existing v2 `val/` (20%) as val1 so past probe trajectories would be measured on bit-identical reads. Equal vals sacrifice that bit-identity in exchange for ~12.5% more FT training data. At ~220M total CpG sites the probe-metric standard error at val1 = 10% (~22M sites) is `sqrt(0.5·0.5/22e6) ≈ 1e-4`, so the larger val1 was costing data without improving selection quality — the 1-3pp `argmax_k(probe_top1)` inflation it was meant to dampen is driven by inter-checkpoint training-stochasticity variance, not by val sampling noise at this N.

2. **Regenerate at the canonical `cpg_{pos,neg}_v2.memmap/` path; manually rename the old 2-way data to `cpg_{pos,neg}_v2_deprecated.memmap/` before regeneration.** An earlier draft proposed a fresh `cpg_{pos,neg}_v3.memmap/` path and a script-and-function rename to drop the `_v2` suffix entirely. Both were reverted in favor of the smaller diff. Reasons: (a) the gwf CONFIG registry and the active experiment configs already pin the `_v2` path string, so a v3 bump (or a rename to no-suffix) would cascade into multi-file path edits at the same time as the script's behavioral change, conflating two diffs that should be reversible separately; (b) the disambiguator that actually matters going forward is the new `schema.json` `splits` block (`scheme: "permutation_v1"`), not the filename — any future layout change can bump `scheme` in place without filename churn; (c) the `_v2` name in 8+ existing methodology log entries (2026-02 through 2026-05-12) is the unambiguous identifier of "the active CpG methyl pipeline at that time," and a rename would erode those breadcrumbs without replacing them with anything load-bearing. Cost: `cpg_*_v2.memmap/` now denotes two distinct layouts depending on time (pre-2026-05-19: 2-way; post: 4-way); the `schema.json` `splits.scheme` field is the disambiguator if a future loader ever needs to handle both, and on disk the `_deprecated` suffix on the old directories is the human-visible signal.

**Split scheme on disk:** single `np.random.RandomState(42).permutation(N_reads)`, then contiguous slice assignment `[0:0.1N]→val1`, `[0.1N:0.2N]→val2`, `[0.2N:0.3N]→val3`, `[0.3N:]→train`. Disjoint and exhaustive by construction (the four slices partition `range(N)` exactly when `val{1,2,3}_pct = 0.10`). The schema.json written into each split dir carries a `splits` block (`train_pct`, `val{1,2,3}_pct`, `seed`, `scheme: "permutation_v1"`) so the on-disk layout is self-documenting and any future re-split scheme can be distinguished by the `scheme` string without filename archaeology.

**Justification for the 70% train choice over 65%:** at this corpus scale FT runs are step- or epoch-limited rather than data-limited (the largest supervised runs use `ds_limit` well below the 80% old-train budget), so the 5pp more training data is not load-bearing for absolute accuracy. The reason to pick 70 over 65 anyway is symmetry — three equally-sized val partitions are interchangeable in role-assignment if a future analysis needs to rotate them (e.g., swap val2 ↔ val3 to spot-check whether a single FT-recipe winner is val2-specific). A 65/15/10/10 layout would not support that without re-balancing on disk.

**Status of the gwf wiring:** `workflow.py` `memmap_cpg_conversion` (lines 395-420) now passes `--val1_pct / --val2_pct / --val3_pct` (defaults 0.10 each) instead of the removed `--val_pct`. The CONFIG entries for `cpg_pos` / `cpg_neg` keep their existing `memmap` paths (`data/01_processed/val_sets/cpg_{pos,neg}_v2.memmap`). Operator step before triggering the DAG: rename the existing `cpg_{pos,neg}_v2.memmap/` directories on disk to `cpg_{pos,neg}_v2_deprecated.memmap/`. After that, `gwf run` on the `cpg_*_to_memmap` targets will regenerate the four-way layout at the canonical path.

**Follow-ups deferred:**
- Experiment configs (ssl_58 / ssl_59 / ssl_60 / supervised_53): `probe_pos_val` / `probe_neg_val` and `pos_data_val` / `neg_data_val` keys need their subdirectory swapped from `…/val` to `…/val1` and `…/val2` respectively, plus new `pos_data_test` / `neg_data_test` keys at `…/val3` on the supervised side. The memmap path string itself (`cpg_pos_v2.memmap`) does not change — only the trailing subdirectory. Done at launch time, one experiment at a time.
- `scripts/ds_grid_v3.py:431-445` — needs a parallel `test_ds` construction and an end-of-training forward pass that emits `test_top1` / `test_loss` to the run's metrics output. This is the only structural change on the supervised side; the existing `val_ds` path is unchanged.
- `tests/test_zarr_to_methyl_memmap_v2.py` — currently hardcodes `train`/`val` and asserts the 80/20 fraction. Tests fail under the new layout until reworked; the test fixtures also still pass the removed `val_pct=0.2` kwarg to the now-renamed signature, which is a separate import/call fix. Reworked after a first regeneration on Gefion confirms the four-way output is well-formed.

## 2026-05-19: Four-Way Partition — Consolidated FT Evaluation Pipeline (scripts/ft_eval.py)

**Decision:** The FT-side evaluation pipeline downstream of the four-way partition is implemented as a single file `scripts/ft_eval.py` with two subcommands (`reprobe`, `evaluate`), plus a small ckpt-save addition to `scripts/ds_grid_v3.py` and a one-flag change to `scripts/utils/select_best_ssl_checkpoint.py`. The figure (val1 → SSL ckpt selection, val2 → FT recipe selection, val3 → cross-experiment eval) is implemented as logical separation between subcommands, not file separation. Val3 lives exclusively in `ft_eval evaluate` — `ds_grid_v3.py` has no awareness of val3, which **reverses** the earlier 2026-05-19 entry's proposal to wire `test_top1` plumbing into FT.

Two earlier drafts of this work split the pipeline differently — first across `scripts/utils/{reprobe_ssl_checkpoint,select_best_ft_recipe,inter_ssl_eval}.py` plus `scripts/run_ft_pipeline.sh` (a bash orchestrator), then collapsed into one `ft_eval.py` with three subcommands (the third being `all`, a Python-via-subprocess sbatch orchestrator). The current shape drops `all` too: orchestration is shell concern (Slurm `--dependency=afterok`), not Python concern, and folding it into the pipeline file blurred that boundary. The runbook below is the replacement.

**Components:**

- **`scripts/ft_eval.py`** (new). Single file with two subcommands and shared helpers. Each invocation handles one logical unit:
  - `python -m scripts.ft_eval reprobe --exp_dir <ssl_size_dir>` — post-hoc linear probe over every `step_*.pt` in **one SSL experiment dir** against val1. Writes `probe_history_val1.csv` into the exp_dir (preserving the historical `probe_history.csv` written by the in-training probe in `training_logs/`). Resume-safe. Probe recipe mirrors the in-training probe exactly: Adam lr=3e-3, 3 epochs, `nn.Linear(d_model, 1)` head on center-position pooled features `c[:, T//2, :]`, BCEWithLogitsLoss, balanced sampling, ds_limit=500k.
  - `python -m scripts.ft_eval evaluate --ft_exp_dir <ft_dir> [--init_name ssl_58_best]` — walks **one FT experiment dir** (`<ft_exp_dir>/<recipe>/<init>/<arch>/n<size>/results.csv`, recipes default `midlayer,lpft_lldr,decoder_init,recipe_match`), picks the row with max val_accuracy per (init, arch, size), loads each winner's `best_ckpt.pt`, runs a single forward pass over val3 with `BinaryAccuracy/AUROC/AveragePrecision/F1Score` + BCE loss, writes `inter_ssl_eval.csv`. Prints the row with max `test_top1` as the "Best" Finetuned Artifact. Recipe selection and val3 eval are combined in one pass — no intermediate manifest file on disk (an optional `--manifest_out` writes one for debugging).

- **`scripts/utils/select_best_ssl_checkpoint.py`** (companion, modified). Default `metric_csv` changed from `'probe_history.csv'` to `None` — which now auto-prefers `probe_history_val1.csv` then falls back to `probe_history.csv`. `DEFAULT_METRIC_CSV_PREFERENCE = ['probe_history_val1.csv', 'probe_history.csv']` is the explicit constant. The check looks under `exp_dir/` first then under `training_logs/<type>/<name>/`. The behavioral implication: `ds_grid_v3.py:421`'s call `select_best_ssl_checkpoint(ssl_dir)` transparently picks the val1 winner as soon as `ft_eval reprobe` has written the CSV; pre-reprobe experiments keep using the historical probe history. CLI converted from `sys.argv` slicing to argparse.

- **`scripts/ds_grid_v3.py`** (augmentation, ~15 lines). Per-eval-block addition: tracks `best_val_acc`; when a new max val_accuracy is hit, saves `<combo_dir>/best_ckpt.pt` containing `model_state_dict`, `encoder_state_dict`, `config`, `arch_cfg`, `treatment`, `step`, `best_val_accuracy`, plus the canonical `**norm_fn.save_stats()`. The model is unwrapped from `torch.compile` via `_orig_mod` before saving so loading into a fresh uncompiled instance works without prefix surgery. Disk cost: one ckpt per combo (~10-200MB depending on d_model), bounded.

**Config swaps done in the same commit:**
- `scripts/experiments/supervised_53_finetune_revamp/{midlayer,lpft_lldr,decoder_init,recipe_match}/config.yaml`: `pos_data_val` and `neg_data_val` swapped from `…/val` to `…/val2` (four files, one-line each). `train` paths unchanged.

**End-to-end runbook (paste-and-modify):** orchestration is shell. The Python script does work; chaining is `sbatch --dependency=afterok` between bash commands. Save as a personal scratch file or run inline.

```bash
# Defaults for ssl_58 + supervised_53. Edit SSL_ROOT / FT_DIR / SIZES / RECIPES.
SSL_ROOT=scripts/experiments/ssl_58_autoencoder_grid
FT_DIR=scripts/experiments/supervised_53_finetune_revamp
INIT_NAME=ssl_58_best
SIZES="d128_L4_long d256_L8_long d512_L8_long d768_L8_long d1024_L8_long"
RECIPES="midlayer lpft_lldr decoder_init recipe_match"
SBATCH_BASE="--account=cu_0030 --gres=gpu:1 --cpus-per-task=8 --mem=64gb"

# [1/3] reprobe per SSL size (parallel)
REPROBE_JOBIDS=()
for size in $SIZES; do
  exp_dir="${SSL_ROOT}/size_${size}"
  jobid=$(sbatch --parsable $SBATCH_BASE --time=04:00:00 \
    --job-name="reprobe_${size}" \
    --output="${exp_dir}/reprobe_%j.out" \
    --wrap="source .venv/bin/activate && python -m scripts.ft_eval reprobe --exp_dir ${exp_dir}")
  echo "  reprobe ${size} -> ${jobid}"
  REPROBE_JOBIDS+=($jobid)
done
REPROBE_DEPS=$(IFS=:; echo "${REPROBE_JOBIDS[*]}")

# [2/3] FT recipes via run.sh (depends on reprobe; run.sh forwards --dependency through to sbatch)
FT_JOBIDS=()
for recipe in $RECIPES; do
  out=$(bash run.sh "${FT_DIR}/${recipe}" --dependency=afterok:${REPROBE_DEPS})
  jobid=$(echo "$out" | grep -oE 'Submitted batch job [0-9]+' | awk '{print $NF}')
  echo "  ft ${recipe} -> ${jobid}"
  FT_JOBIDS+=($jobid)
done
FT_DEPS=$(IFS=:; echo "${FT_JOBIDS[*]}")

# [3/3] evaluate (depends on FT)
sbatch $SBATCH_BASE --time=02:00:00 \
  --dependency=afterok:${FT_DEPS} \
  --job-name="ft_eval_${INIT_NAME}" \
  --output="${FT_DIR}/ft_eval_%j.out" \
  --wrap="source .venv/bin/activate && python -m scripts.ft_eval evaluate --ft_exp_dir ${FT_DIR} --init_name ${INIT_NAME}"
```

Smoke test: drop all but one entry from `SIZES` and `RECIPES`, otherwise same. SSL encoder weights are byte-identical throughout — no SSL re-training. Final output lands at `${FT_DIR}/inter_ssl_eval.csv`.

Promoting orchestration to gwf is reserved for when this becomes a recurrent evaluation harness across multiple SSL families. The dependency graph is currently just three sbatch dispatches; a paste-friendly bash snippet is sufficient.

**Out of scope, deferred:**
- Extracting the probe-fit code into `smrt_foundation/probe.py` so the in-training probe (`_shared_train.py`), `midlayer_probe_sweep.py`, and `ft_eval.reprobe` share a single implementation. Reasonable cleanup; not urgent.
- Aggregating `inter_ssl_eval.csv` rows into `docs/experiment_log.md` automatically. Manual paste for now.
- Reworking `tests/test_zarr_to_methyl_memmap_v2.py` for the four-way layout (still flagged from the prior plan).

## 2026-05-21: Per-Source Normalization + Balanced 50/50 Sampling for Multi-Sample SSL (ssl_61)

**Motivation:** ssl_61 pretrains on a mix of DA1 (Sequel II) and yoran (Revio). Two open questions: (a) how to z-normalize when the two sources may have meaningfully different IPD/PW distributions; (b) how to mix them when one source is much larger than the other.

**Method:**
- *Per-source norm.* Each source builds its own `KineticsNorm` from its own data (16K-sample chunked-random read), then is wrapped in its own `NormedDataset(inner, source_norm, crop_len=ctx)`. The two normed streams are composed into a single `ConcatDataset`. Each source therefore enters the encoder in *its own z-space*, with per-channel mean ~0 and std ~1.
- *Balanced 50/50 sampling.* New `BalancedChunkedSampler` (in `smrt_foundation/dataset.py`) round-robins chunks across sources at chunk granularity. The smaller source's chunk list is re-shuffled and cycled to meet its 1/N quota, so 50/50 holds over the sampler's full output regardless of size ratio.
- *Per-source norms persisted in checkpoints* under `ckpt['norms'] = {src: save_stats(), ...}` and on resume under `norm_stats_<src>.pt` so downstream tasks pick the source-matched normalizer.

**Justification:** A combined-stats norm averages the two sources, producing inputs that are slightly wrong-scaled for both — the encoder either learns to absorb the chemistry-specific scale offset internally or is biased toward whichever source dominates the sample. Per-source norm sidesteps this; the encoder sees consistently distributed inputs in both sources' own spaces, which also matches what a source-matched downstream classifier would do at inference time. The balanced sampler ensures the "does mixing help?" signal is not collapsed by size imbalance (a 10:1 ratio under proportional sampling makes it indistinguishable from running on the larger source alone). Both choices fall out cleanly from the existing `NormedDataset` abstraction; no new model code required.

**Downstream contract:** A Sequel II classifier (e.g. the existing CpG probe) should load `ckpt['norms']['da1']`; a Revio classifier should load `ckpt['norms']['yoran']`. In-training probe uses DA1's norm (CpG data is Sequel II-derived); in-training pair-val uses yoran's norm on both yoran and ob007 splits for trajectory comparability against ssl_58.

**Pre-launch EDA:** `report/eda/da1_vs_yoran_distributions/plot.py` (run via `bash plot.sh report/eda/da1_vs_yoran_distributions`) characterizes per-channel distributions between the two sources and prints a 2-sample KS statistic. Heavily-overlapping distributions are a signal the combined-stats norm would also work; a large KS confirms per-source is the right call.

## 2026-07-07: Clean Fine-Tune Trainer (scripts/finetune.py) + gwf Sweep Orchestration

**Motivation:** `ds_grid_v3.py` had accreted a 6-treatment registry (5 `DirectClassifier*` subclasses, 3 optimizer strategies, staged/frozen modes, decoder remap, deferred `auto_best`) plus its own `mp.spawn` fan-out and FLOPS load-balancer. The F-series analysis (`report/finetune_analysis/`) showed the treatments do not pay off (methods within noise; `lpft_lldr` was a `torch.compile` bug, see negative_results 2026-07-07), and work has moved to GenomeDK (gwf's native cluster). So the trainer was rewritten clean and the sweep dispatch was moved out of Python.

**Decisions:**
- *Collapse to one path.* `scripts/finetune.py` trains ONE (arch, init, train_size) combo on ONE GPU: resolve SSL checkpoint -> build model -> fine-tune -> save best-val checkpoint. One classifier (`DirectClassifierSmallRF`, matching ssl_58's small-RF encoder); `readout_layer`, `label_smoothing`, `freeze_encoder`, decoupled `head_lr`/`encoder_lr`, and `select_metric` are plain config knobs, not registry dispatch. Every editable component is its own function (`build_model`, `load_encoder`, `build_optimizer`, `finetune`).
- *Optimizer before compile.* The optimizer is built on the uncompiled model, then `torch.compile` is applied. This fixes the ds_grid_v3 bug where name-based param groups matched zero params under the `_orig_mod.` prefix (negative_results 2026-07-07). Consequence: the genuinely-decoupled LR recipe (fresh head at 3e-3, pretrained encoder at 3e-4) is now functional and is the example config's default; set `head_lr == encoder_lr == 3e-4` to reproduce v3's actually-run "uniform low LR" behaviour.
- *Best-val-checkpoint selection is mandatory.* At high capacity val-accuracy collapses toward 0.50 late in training while AUROC holds (threshold miscalibration). The trainer saves `best_ckpt.pt` on the best `select_metric` (default accuracy) -- the diagram's fine-tune ArgMax. Without it the last checkpoint is often a coin-flip.
- *Dispatch via gwf, not mp.spawn.* `scripts/finetune_workflow.py:build_finetune_targets` expands `architectures x inits x train_sizes` into one single-GPU gwf target per combo. Because gwf 2.1.1 has no `include()` (one Workflow object == one DAG), the top-level `workflow.py` registers each fine-tune experiment onto the SAME `gwf` object via a `FINETUNE_EXPERIMENTS` list -- gwf's recommended "build targets in a function, parameterise from external config" pattern (gwf.app guide/patterns; splitting into multiple workflow files is only advised past ~50k targets for `gwf status` speed). So finetuning shows up in the ordinary `gwf status` alongside the data pipeline; scope with groups rather than files: `gwf status -f grouped`, `gwf status -g finetune`, `gwf run -g finetune`. ft target names are experiment-prefixed and reprobe targets are dedup'd globally so multiple experiments coexist. Chosen over bash for `gwf status` tracking, rerun-only-what's-missing idempotency, per-combo fault isolation, and per-target heterogeneous resources -- all native to GenomeDK's shared scheduler. (This makes `workflow.py` no longer strictly data-pipeline-only, superseding that CLAUDE.md note.)
- *The SSL ArgMax (reprobe) is wired into the DAG.* Switching to the four-way split (train/val1/val2/val3) makes the in-training SSL probe history stale (old partition; would leak val2/val3 into SSL checkpoint selection). So each unique `auto_best` SSL dir gets a `reprobe` gwf target: `python -m scripts.ft_eval reprobe` re-runs the linear probe on every milestone against val1 and writes `probe_history_val1.csv` (the diagram's "Top1 Accuracies" regenerated cleanly). Each fine-tune target declares that CSV as an input (so gwf makes it depend on reprobe) and resolves the best milestone at RUN time via the `auto_best:<dir>` token in `finetune.py`, after the fresh curve exists. reprobe has no declared inputs, so gwf skips it whenever `probe_history_val1.csv` is already present (the ssl_58 `*_long` dirs are already reprobed -> reprobe is a no-op there); delete the CSV to force a refresh (reprobe is incremental and appends only new milestones). Net effect: the diagram's SSL-probe -> ArgMax box is part of the graph, not a manual prerequisite, and selection hygiene is enforced end to end -- SSL on val1, fine-tune on val2, final `ft_eval` on val3.

**GenomeDK GPU wiring (non-obvious):** gwf 2.1.1's slurm backend has no `--gpus` flag (only `--gres=`), but GenomeDK's `gpu-h200` partition requires `#SBATCH --gpus N`. `finetune_workflow.py` registers a `gpus` option on the backend in-process (`OPTION_FLAGS['gpus'] = '--gpus '`, `TARGET_DEFAULTS['gpus'] = None`) so a target can request `gpus=N`; `partition` maps to gwf's `queue` (`-p`). Verified the generated sbatch script emits `--gpus 1 -p gpu-h200`. Data staging to `$TMPDIR` was considered (cluster guidance) but left opt-in and off by default: `finetune.py` preloads train/val to the GPU once, so there is no per-step disk I/O for staging to accelerate.

**Not touched:** `ds_grid` v1/v2/v3 and the supervised_47-55 `train.py` wrappers remain as legacy; the inter-SSL eval half (`ft_eval.py` reprobe + Val3) is unchanged and stays compatible via the preserved `<init>/<arch>/n<size>/` output layout.

## 2026-07-07: SSL Pretraining as a Multi-GPU gwf Target (GenomeDK)

**Motivation:** Extend the one-workflow gwf orchestration to SSL pretraining reruns on GenomeDK. SSL is a different target shape than fine-tuning -- ONE multi-GPU `accelerate` job per experiment, vs one single-GPU target per fine-tune combo.

**Method:** `scripts/ssl_workflow.py:build_ssl_targets` registers one gwf target per SSL config, reproducing run.sh's GenomeDK launch inside the spec: `source .venv && cd root && bash stage_ssl_to_tmpdir.sh <ds> $TMPDIR/<ds> ... && export SMRT_SSL_MEMMAP_DIR=$TMPDIR/<ds> && accelerate launch --num_processes=N --mixed_precision=no train.py config.yaml`. Options `--gpus N -p gpu-h200 -N 1` (single node). Registered from `workflow.py` `SSL_EXPERIMENTS`, group 'ssl'; `gwf status -g ssl` / `gwf run -g ssl`. Single-node only -- multi-node accelerate needs an `srun` rendezvous the gwf single-sbatch model can't emit (see `size_d768_L8_h200_2node/submit.sh`).

**GenomeDK adaptation (1 node x 4 H200 vs Gefion 8 H100):** drop `gres`, add `partition: gpu-h200`, `num_processes: 8->4`, and double `batch_size` to preserve the global batch (4x128=512 == 8x64) so optimization dynamics are unchanged. The GenomeDK variant lives in a non-destructive sibling dir (`size_d768_L8_long_gdk`), leaving the Gefion `_long` config + its ~83 GB of checkpoints intact.

**Utilization / kill policy (important):** GenomeDK reclaims poorly-utilized GPU jobs, and SSL can go dataloader-bound (`report/profile_ssl51_*`). So **staging the memmap to local NVMe (`$TMPDIR`) is a hard requirement here, not an optimization** -- it keeps the GPUs fed. Other defenses: all N GPUs are actually used (`accelerate --num_processes=N`), d768 is compute-heavy (high compute/IO ratio), and the harness's `ChunkedRandomSampler` (chunk_size 2048) avoids random-seek thrash. Monitor `iters/sec` + `step_time_ms` in TB; if utilization drops, raise `batch_size` (more compute per step) or dataloader workers. Residual watch-item: the staging `cp` phase leaves GPUs idle at job start, which a naive idle-detector could flag before training begins -- confirm GenomeDK's grace period / measurement window.

## 2026-08-12: Workflow Consolidation — `workflow.py` + `templates.py`

**Motivation:** The orchestration had accreted across three files: a 752-line `workflow.py` interleaving environment detection, the dataset registry, ten target templates and the wiring; plus `scripts/finetune_workflow.py` and `scripts/ssl_workflow.py`, which are not runnable scripts and duplicated `_sanitize` and the slurm option registration between them. With the compute phase over and the remaining work being analysis plus a few careful training runs, the cost of that layout is now paid every time the DAG is read rather than every time it is extended.

**Decisions:**
- *Split by role, not by pipeline stage.* `templates.py` holds only `AnonymousTarget` factories -- no `Workflow` object, no `CONFIG`, no registration. `workflow.py` holds the registry and the wiring. The rule when editing: `workflow.py` changes *which* jobs exist, `templates.py` changes *how* a job runs. The two builders move here as `register_finetune` / `register_ssl`, unchanged in logic; `scripts/` is again only `python -m`-runnable scripts.
- *Gefion removed.* The grant expired 2026-05-14. `IS_GEFION`, `mock_file`, and the five "was it SFTP'd over?" branches are gone; `git log` has them. The workflow is single-cluster.
- *Root derived from `__file__`* rather than hardcoded to `/home/chcharlton/...`, matching gwf's own convention (`gwf.utils.load_workflow` inserts the workflow file's parent into `sys.path`, which is also why `import templates` needs no path manipulation).
- *Memmap variants became a table.* The `if 'memmap_x' in data:` chain collapsed to `SSL_VARIANTS` / `CPG_VARIANTS` dicts keyed by the CONFIG key, with the target name `f'{name}_to_{key}'`. Adding a variant is one row plus the key in a dataset entry. The three steps that consume a *previous* target's output (validation, the two pair-val sets) stay explicit, because that is the real structure of the graph.
- *Groups made explicit.* `AnonymousTarget.__attrs_post_init__` assigns `group` from `inspect.stack()[2].function` when none is given, so data targets had been grouped by whichever template built them (`zarr_conversion`, `memmap_conversion`, ...). They are now `data` / `ssl` / `finetune`, with `analysis` reserved. Groups affect `gwf status` display and `-g` filtering only, never scheduling or rerun decisions.

**Walltime guard (new behaviour, deliberately):** `templates.walltime()` coerces an int back to `HH:MM:SS`. PyYAML follows YAML 1.1, whose int resolver matches `[1-9][0-9_]*(:[0-5]?[0-9])+`, so an unquoted `walltime: 12:00:00` in an experiment config parses as sexagesimal 43200 and gwf would emit `-t 43200` -- 30 days, not 12 hours. `run.sh` has guarded this since the incident (see `docs/walltime_yaml_bug.md`); the gwf path did not. Note the failure is silent and load-bearing on the leading digit: `04:00:00` stays a string, `12:00:00` does not.

**Verification (the constraint was an unchanged DAG):** the rendered graph was dumped before and after -- per target, sorted inputs/outputs/options and whitespace-normalized spec, with the project root substituted out so the two path forms compare. All 47 targets: inputs/outputs/options byte-identical; specs differ only where the prelude now emits `cd <root>` instead of `cd <root>/`. `gwf status` output is byte-identical across both graphs, same states and same job ids, confirming no target was re-triggered. Compiled sbatch scripts still emit `--gpus 1 -p gpu-h200` (finetune/reprobe) and `-N 1 --gpus 4` (SSL). This was safe to do in one pass because spec hashes are off for this project (`gwf.core.get_spec_hashes` returns `NoopSpecHashes` without `use_spec_hashes` in a `.gwfconf.json`, and there is none), so rewriting spec text cannot itself trigger a rerun.

**Not touched:** `run.sh` remains the launch path for the ~50 pre-gwf experiment dirs (supervised_47-55, ssl_21-61); its duplication of the GenomeDK staging + `accelerate` launch is accepted as legacy. The `analysis` half of the DAG (`ft_eval evaluate` on val3, `report/finetune_analysis/analyze.py`) is left as a documented empty section in `templates.py` so that wiring is a separate, reviewable change.

**Slurm backend patch, re-examined (2026-08-12, same session):** the inherited justification for monkey-patching gwf's slurm backend was wrong and is now corrected in `templates.py`. Tested with `sbatch --test-only` on `gpu-h200`:

| request | result |
|---|---|
| `--gpus 1` / `--gpus 4` | accepted |
| `--gres=gpu:1` / `--gres=gpu:4` | accepted |
| `--gres=gpu:h200:1` (typed) | rejected -- "Requested node configuration is not available" |
| no GPU flag | rejected -- "use --gpus or --gres to specify number of GPUs" |

So the partition does **not** require `--gpus`; it requires *a* GPU flag, and gwf 2.1.1 ships `gres` natively. A stock gwf install can produce the identical allocation with `options={'gres': f'gpu:{n}'}`. We keep the `gpus` registration by choice -- it is the flag GenomeDK documents, and the two diverge on multi-node (`--gres=gpu:N` is per node, `--gpus=N` is the job total), which would silently double the request if the 2-node SSL config is revived. The patch is now one option, not two, and is documented as a preference with the `gres` fallback named.

The `ntasks` registration was **removed**: `-N 1` with no `-n` already yields one task (sbatch's default is one task per node), and `--test-only` returns an identical allocation with and without `--ntasks=1`. It was dead weight carried over from `run.sh`, whose `--nodes=1 --ntasks=1 --gpus-per-node=N` is equivalent to the emitted `--nodes=1 --gpus N` on a single node but is not flag-identical to it -- an inaccuracy in the old `ssl_workflow.py` comment that had propagated. Net DAG change: one line, `ntasks` gone from the SSL target's options; `gwf status` still byte-identical.

**Worth escalating to the gwf devs (feature request, not a bug):** gwf has no `gpus` target option, so every GenomeDK GPU workflow either monkey-patches the backend or falls back to the older `--gres=gpu:` idiom that the cluster's own documentation no longer leads with.

**Cluster policy to design against:** GenomeDK auto-cancels GPU jobs whose *average* utilization is below 75% after two hours (`jobinfo <id>` reports it as e.g. "3.68 GPUs (92%)"). This is a harder threshold than the "reclaims poorly-utilized jobs" wording used previously, and it is the quantitative reason SSL runs must stage to `$TMPDIR`. Note the staging `cp` phase counts toward the average.

## 2026-08-12: Fine-Tune Registration Simplified

**Motivation:** the fine-tune half of `workflow.py` (`resolve_checkpoint_arg` + `_val1_paths` + `register_finetune`) read as far more general than the work it does. The generality was inherited from `ds_grid_v3.py`, not required: `register_finetune` only ever reads configs listed in `FINETUNE_EXPERIMENTS`, which is one file. The other 23 `inits:`-shaped configs in the repo are legacy experiments launched by `run.sh` and never reach this code.

**Branches removed, each verified unreachable from a registered config:** `checkpoint_template` and `{arch}` templating (2 configs, both legacy `run.sh`), the `checkpoint: 'none'` string form (0 configs), `skip` (1 legacy config; the other 23 carry `skip: []`), and `reprobe_resources` (0 configs). Also dropped a duplicated `os.path.expandvars` -- it ran at graph build *and* again at run time in `scripts/finetune.py`. `resolve_checkpoint_arg` becomes `resolve_init`: three forms (`null` / `auto_best` / literal path), no fallbacks. Literal paths now resolve via `templates.abs_path` (relative to the project root) rather than `os.path.abspath` (relative to cwd), which is what a workflow wants. A missing `ssl_exp_dirs[arch]` is now a plain `KeyError` naming the arch instead of a hand-written `ValueError`.

**Structural change:** `register_finetune` was registering two unrelated kinds of target in one nested loop while mutating a `reprobe_seen` dict threaded in from module scope. It now registers only the fine-tune combos and *returns* `{ssl_dir: config}` for the encoders it wants reprobed; `register_reprobe` handles one encoder; the registration section unions the dicts with `setdefault` (first experiment wins, as before). The cross-experiment dedup is now three visible lines at the call site rather than a mutable accumulator passed into a function.

This registers reprobe *after* the fine-tune targets that declare its output as an input. That is safe because `gwf.core.Graph.from_targets` collects every target's outputs into `provides` before resolving any dependency, so edges come from declared paths, not registration order -- but it is the one thing the restructure could silently break, so it is asserted directly rather than inferred (below).

**Selection hygiene moved into the config.** `_val1_paths` derived reprobe's probe paths by rewriting the last component of the config's val2 path, and the four values it produced were byte-identical to `scripts/ft_eval.py`'s own argparse defaults -- string surgery reproducing a default. Replaced with explicit `pos_data_val1` / `neg_data_val1` keys, so a fine-tune config now names all three partitions and the SSL-on-val1 / FT-on-val2 / eval-on-val3 split is legible where it is chosen.

**Verification:** rendered DAG dumped before and after -- inputs/outputs/options, specs, and groups all byte-identical across 47 targets; `gwf status` unchanged (states and job ids). The dependency edge was asserted explicitly by building `Graph.from_targets` and checking that all six `auto_best` fine-tune targets depend on their `reprobe_size_*` target, with the `random`-init targets as a negative control (no dependencies). Size: the three functions went from ~103 lines to 82 (28 statements), and from 5 checkpoint branches plus a nested loop with a skip-set and a threaded mutation to 3 branches across two flat functions. The win is in branching and coupling more than in line count.

**Consequence, intended:** registering a legacy `ds_grid_v3` config in `FINETUNE_EXPERIMENTS` now fails loudly (`KeyError` on a `checkpoint_template`-style init) instead of half-working. Those configs target a treatment registry `finetune.py` does not implement, so a loud stop is the correct outcome.

## 2026-08-14: Archive Move of Dead Experiments

**Motivation:** 51 dead experiment dirs and Gefion-era scripts surrounded 5 live dirs; the informational content of the dead ends lives in docs/, not in the dirs.

**Method:** `git mv` of all `scripts/experiments/*` except ssl_58_autoencoder_grid, finetune_example, supervised_53_finetune_revamp, supervised_54_d768_lr_recipe to `archive/experiments/` (305 R100 renames, commit ad9380a); the untracked ~340 GB rode along as same-filesystem renames. Historical paths in docs/ research records were deliberately not rewritten. The Gefion-era grid wrappers (ft_grid.sh, reprobe_grid.sh, ds_grid_v2.py, train_ssl.py, train_supervised.py, configs/supervised.yaml) followed on 2026-08-25; ds_grid.py and ds_grid_v3.py stay because tests and the legacy checkpoint loader import them.

**Justification:** nothing is deleted and renames stay tracked, so reproducibility is intact while the working tree shows only live code. Research records keep original paths as historical statements.

## 2026-08-24: Early Stopping on Val Loss, Selection on select_metric

**Motivation:** large-n fine-tunes overfit late (accuracy collapses while AUROC holds); a fixed epoch budget burns GPU long after the best checkpoint has passed.

**Method:** patience on val loss counted in eval events (`early_stop_patience: 8`, `early_stop_min_evals: 10` in the scaling block; absent knobs disable; CSV header unchanged so analyze.py and ft_eval stay compatible). Best-checkpoint selection stays ArgMax on `select_metric` (accuracy on val2). The val loss driving the stop is sample-weighted, not mean-of-batch-means, so the last partial batch cannot skew it.

**Justification:** selection survives the late collapse because ArgMax keys the peak; stopping keys rising val loss, which precedes it. Patience in eval events on the geomspace eval grid is a multiplicative step tolerance (about r^k with r 1.23 at n=8M), scale free across train sizes; min_evals guards the jittery early evals.

## 2026-08-24: Inference and Analysis Wiring (predict.py, ft_eval seam, gwf analysis group)

**Method:** standalone `scripts/predict.py` writes parquet with row identity (label, shard, shard_file, row), logit/prob, the exact post-normalization model input, and run metadata. Row identity is deterministic: `LabeledMemmapDataset(balance=True)` truncates the sorted shard lists then splits the limit per class with no RNG, so `--split-name train --limit n_train` reproduces a run's training subset exactly (verified tensor-identical). `pred_*` and `fteval_*` targets (group analysis, gpu-short) consume the combos' declared outputs via the shared `combo_out_dir` join.

**Partition provenance, recorded here per the phased plan:**
- The four-way CpG memmaps were rebuilt 2026-08-14 (jobs 54906517/18, seed 42, permutation_v1). The 16 probe_history_val1.csv files predate the rebuild and are trusted rather than regenerated (re-probing ~1400 checkpoints is days of GPU). A single-milestone re-probe (partition_reprobe_test_1) matched its historical CSV row within probe noise (top1 0.713042 vs 0.713256); supporting statistical evidence, not proof. Residual assumption: the zarr read count and order on GenomeDK are identical to Gefion's.
- Legacy val3 comparability: supervised_53/54 trained on the FOUR-way split (their configs reference val2, which the two-way layout never had). The v2 builder assigns val1/val2/val3 from the front of the permutation, so val3 is disjoint from their training pool by construction, contingent on the rebuild reproducing the Gefion partition. fteval on s53/54 checkpoints and the s53 plot overlay stand.
- WARNING: the old TWO-way split used `RandomState.choice(N, 0.2N, replace=False)`, which equals a permutation prefix (verified empirically), so old-train contains val3 entirely. Never score two-way-trained models (e.g. the supervised_20 baseline) on val3.

## 2026-08-25: d768 Probe Tail Patch Before auto_best

**Motivation:** size_d768_L8_long's probe CSV stopped at step 3.93M of 5.70M (394 of 571 checkpoints), so the auto_best ArgMax saw only ~69% of training; the gwf reprobe target is existence gated and never repairs an incomplete CSV.

**Method:** patch, not accept the prefix (user decision): incremental tail reprobe via `sbatch scratch/reprobe_d768_tail.sh` (job 59392175, resubmitted until the startup line reports 0 to process) before the ssl_58_best d768 fine-tunes start; auto_best resolves at run time from the CSV.

**Justification:** the d768 probe curve was still improving at the truncation point, so a prefix ArgMax risks a systematically worse encoder for the largest architecture; the patch costs about 6h on gpu-short.

## 2026-08-25: Per-Train-Size Partition Routing for Fine-Tune Combos

**Motivation:** n=10k/100k combos are minutes of compute dominated by per-job overhead (H200 queue wait, startup, the eval loop); scheduling them on the 2-node gpu-h200 partition burns queue position and fairshare that the n=8M runs need.

**Method:** `resources_by_train_size` in the experiment config, shallow-merged over `resources` per combo by register_finetune; 10k/100k run on gpu-short (L40S, 2h partition cap), 8M keeps gpu-h200 / 12h. Reprobe targets keep base resources.

**Justification:** preserves the per-combo DAG (analysis targets key on per-combo outputs) while matching allocation to workload. The 2h L40S fit is checked by the first grid submission; fallback is flipping a size back to gpu-h200 or trimming val_limit, since eval volume dominates small-n wall time.

## 2026-08-25: Single-GPU Reshape of the gwf SSL Template (gdk run)

**Motivation:** the 4x H200 request existed for step throughput and to match Gefion's global batch, not memory: d768/L8 at ctx 512 is a few GB of activations even at batch 512, against 141 GB per card. A 4-GPU job also waits for four free cards on one of two shared nodes, and the 2026-08-11 attempt died in NCCL init on a faulted GPU (gn-1003) before training ever started.

**Method:** config-only reshape of size_d768_L8_long_gdk (the copy-me template for future gwf SSL jobs): num_processes 4 to 1, batch_size 128 to 512, cores 32 to 16, memory 256gb to 128gb, cadence 2000 to 1000 so one stage/train/checkpoint/probe/resume cycle fits the 4h test walltime at single-GPU throughput. templates.ssl_pretrain needed no changes: gpus and accelerate --num_processes derive from the config.

**Justification:** the invariant is global batch = num_processes x batch_size = 512. One rank averaging 512 samples is identical to DDP averaging 4x128 because the ssl_58 loss is per-sample reconstruction (masked autoencoder). This equivalence does NOT hold for contrastive InfoNCE variants, whose negatives are drawn per rank; re-derive before reusing the reasoning on a contrastive config. With num_processes=1 no NCCL/DDP initializes, so the gn-1003 failure class is out of the path entirely; the multi-GPU orchestration test is descoped and can be re-run on a healthy node if a real multi-GPU pretrain becomes necessary (the exclude-node contingency stands). Cost: roughly 4x wall clock per step, acceptable for a plumbing-validation run.

## 2026-08-25: Cached-Embedding Linear Probe in _shared_train.py

**Motivation:** live inspection of job 59496809 (single-H200 gdk run) showed training itself healthy at a steady 4.78 it/s (train_history.csv: 92 windows in [4.48, 4.81] it/s, no IO tails; NVMe staging works), but each 1000-step eval tick cost ~110-135s at near-zero GPU utilization, ~35-40% of wall clock at the test cadence. Accounting: the probe re-ran the frozen encoder, and re-read up to 500k probe samples from faststorage through a num_workers=2 loader, once per head epoch (3x), plus pair-val and ~1.2 GB of checkpoint writes (295 MB milestone + 880 MB latest/). Encoder compute for the probe is ~10s; the block was dataloader-bound. On a cluster that reclaims poorly utilized GPU jobs this is a kill risk, and both of the user's nvidia-smi samples happened to land in eval phases, reading 0% util.

**Method:** `linear_probe_eval` now extracts center latents in a single pass per split (num_workers=8, pin_memory) and trains the 3-epoch head on the cached embeddings (worst case 2 x 500k x d1024 fp32 = 4 GB on-GPU). The eval tick logs a `[eval] step N timings: probe | pair_val | milestone` line and `_save_latest` logs its duration, so future stdout shows the overhead split directly.

**Justification:** with a frozen encoder the per-epoch forwards are identical, so caching changes only the head-training batch order (index shuffle vs DataLoader shuffle); probe metrics are equivalent up to probe noise. Data is read once instead of three times and the encoder runs once instead of three times, cutting the eval block to roughly a third. Comparability within a run (auto_best ArgMax over milestones) is unaffected; cross-run probe comparisons against pre-change CSVs remain valid at probe-noise resolution. The change lands with the next job launch; the running 59496809 test imported the old module and is unaffected. At the real-run cadence (probe every 10000 steps) eval overhead drops to ~1-6% of wall clock with or without this change; the fix matters for test-cadence runs and for keeping time-averaged utilization high against the reclaim policy.

## 2026-08-27: Fiberseq m6A Benchmark: Conversion Contract and Floor-Anchored Evaluation (pre-registration)

**Motivation:** the report needs a second downstream benchmark besides CpG. The fibertools training data (train-m6A-calling, Zenodo 7809229) provides labeled 15bp kinetics windows, but with three traps: the shipped train/val splits leak fibers (100% of Revio val fibers appear in train), the labels are ipdSummary-GMM calls (noisy, partly circular with IPD), and the raw center-T IPD alone ranks to 0.9843 AUROC on PS00109_2, so AUROC is ~saturated before any model trains.

**Method - conversion contract:** windows convert as-is in their revcomp center-T frame, one row per site, tokens via argmax over the one-hot (identity onto our token_map), kinetics restored to the raw 0-255 codec domain, padded 15 -> 32 with the mask channel (center T at offset 15, the CpG-C slot). The split is by FIBER (`fiber_permutation_v1`, seed 42, 70/10/10/10), persisted to partition.csv; the shipped val files are never used. Every conversion is gated by a full reverse-translation audit (scripts/audit_m6a_memmap.py, all three roots passed with 0 mismatches over 107M rows). Label provenance is single-class: initial MM/ML GMM tags, nothing semi-supervised-refined (verified 2026-08-26).

**Method - evaluation pre-registration:** primary metric is AUPR at the natural 12.9% prevalence on FULL val3 (test for cell2), produced by natural-prevalence prediction dumps (predict.py --no-balance --limit 0 via the predict_combo natural_val3 param). AUROC is secondary, reported for cross-benchmark format consistency with the expectation ~0.98-0.99 everywhere. Commensurability rule: every number in one m6A table shares rows and prevalence - the center-IPD floor and the fibertools reference CNN (both exact per split) and the trained combos. ft_eval's balanced test_auprc is recorded but never enters that table (50% prevalence). Interpretation rule: a combo is meaningful only where it clears the per-split floor; the quantities of interest are the position in the floor -> reference window (val3: see report/m6a_reference_line/stats.json) and the SSL-random gap per n. In-training selection stays select_metric=accuracy on balanced val2 (CpG comparability; val_auprc is logged at every eval).

**Method - pilot scope and selection hygiene:** experiment m6a_pilot_2_2 = d768_L8 (n_head 12, matching pretraining) x {random, ssl_58_best} x {10k, 100k, 8M}; the CpG grid's largest SSL-vs-random delta was d768 at n=10k. SSL checkpoint selection stays frozen on the CpG val1 probe (auto_best): pretrain once, select once, evaluate on multiple tasks - no m6A information enters encoder selection. Extension is config-only (all four ssl_exp_dirs declared); submission is by name because group sweeps would also submit the unrun 8M tier; the multi-arch m6A grid waits on the pilot delta.

**Justification:** register_analysis derives the pred/fteval data roots from pos_data_train's dirname, so pointing the experiment config at the m6A memmap re-targets the whole analysis half without workflow surgery. The floor is computed from the shards themselves ([:, center_index, kin1]), which the audit proved byte-equivalent to source features[:, 4, 7] - exact, per split, and 30x less IO than rescanning the source. Pre-registered caveats: labels are model-derived (the floor is partly the label generator agreeing with itself; ~21% of positives sit below their own model's t95 on every 2.2 split, ~22.5% on cell2, suspect negatives ~0.5%, report/m6a_label_noise), and m6A windows are 17/32 padding - the first padding-heavy input the SSL encoder has seen, so weak transfer is a domain-shift finding, not a bug.

## 2026-08-28: AUPR Prevalence-Sensitivity: Conditional, Not Biased

**Motivation:** the m6A pre-registration (2026-08-27) makes AUPR at natural prevalence the primary metric because AUROC is ~saturated on this task. "AUPR is sensitive to class imbalance" invites the reviewer question of whether that makes it a biased metric. It does not, and the distinction is worth writing down once.

**The mechanics:** TPR and FPR are within-class rates, so the class ratio cancels out of them; AUROC integrates TPR against FPR and is therefore identical at any prevalence. Precision does not cancel: precision = pi*TPR / (pi*TPR + (1-pi)*FPR), so the (1-pi)*FPR term charges every false-positive rate at the actual number of negatives. Same ranking, different pi, different AUPR. Chance AUPR equals pi (0.129 on val3, 0.50 on a balanced set); chance AUROC is 0.5 everywhere.

**Conditional, not biased:** AUROC answers "does a random positive outrank a random negative", a property of the ranker alone. AUPR answers "calling positives off the top of this ranking at this class ratio, what precision results", a property of the (ranker, prevalence) pair. Neither is a distorted estimate of the other's question. The failure mode called "bias" in practice is comparing AUPRs computed at different prevalences and attributing the difference to the models: a category error, not a metric defect. The commensurability rule (one table = one row set and one prevalence, fteval's balanced test_auprc barred from m6A tables) exists to make that error impossible here. Within a fixed-prevalence table, AUPR differences are ranking differences.

**Direct demonstration, report/m6a_reference_trainsets:** the fibertools reference CNN, one fixed model with one fixed ranking function, reads 0.9654 AUPR on full val3 at natural prevalence and ~0.994 on the pilot's balanced train subsets: ~3pp of pure prevalence arithmetic, which is why that figure's AUPR panel is titled "AUPR (balanced subsets)" and carries no natural-prevalence rule. Its AUROC panel shows the complementary fact: the same model scores 0.9944-0.9947 on every representative subset, indistinguishable from the full-val3 line (0.9946), because AUROC is prevalence-invariant.

**Why the sensitivity is the right property for m6A:** (1) it evaluates at the operating condition; at ~13% prevalence, AUROC's prevalence-blindness is a form of optimism, since large absolute false-positive counts barely move an FPR whose denominator is the huge negative class, while precision pays for them at the deployed rate; (2) it has dynamic range where AUROC saturates, because AUROC credits the correct ranking of millions of easy negatives (the no-model floor already scores 0.9843) while all remaining competition happens at the contested top of the ranking, exactly where the PR curve lives: floor 0.864 -> reference 0.965 in AUPR vs 0.984 -> 0.995 in AUROC.

**Costs, handled by design rather than denied:** AUPR values do not transfer across datasets or prevalences (no universal "good" value); the estimate is noisier when positives are few (top-of-ranking rows dominate); and it is more exposed to label noise among positives, which is why the confirmed-subset bracket (report/m6a_confirmed_bracket) rides alongside every m6A table.

## 2026-08-31: Frozen-Anchor Attribution for Negative Transfer

**Motivation:** the 5mC low-n extension produced the grid's first negative-transfer case (d128_L4, ssl init below random at n {1k, 5k} on held-out val3). "SSL hurts at small capacity" and "the finetune recipe fails at small capacity" are different claims with different consequences for the report, and the raw grid cannot distinguish them: it only shows the composite of feature quality and adaptation dynamics.

**Method:** before attributing a transfer failure to the pretrained features, measure a frozen-encoder anchor on the identical training subsets: freeze the encoder, fit a linear head, evaluate on the same held-out split. Three-way comparison per (arch, n): random-init finetuned, ssl-init finetuned, ssl frozen + linear head. If frozen-ssl > random-finetuned, the features carry a positive lift at that label budget and any unfrozen deficit is an optimization failure; if frozen-ssl <= random-features frozen, the deficit is genuinely representational. Implemented twice on purpose: a local logistic probe (report/5mc_lown_frozen_probe, sklearn head, 20k-row val3 subsample, ft_eval's center-token embedding so the feature definition matches the reprobe convention) for fast attribution, and an in-pipeline confirmation experiment (finetune_lown_frozen, freeze_encoder: true through the unchanged finetune/fteval path) so the number that enters the docs shares every semantics with the grid it corrects.

**Justification:** the two failure modes lead to opposite actions - a representational deficit would gate SSL claims by capacity, an optimization failure gates the shared recipe (head_lr 3e-3 with ~14 effective steps under val-loss early stopping at n=1k) and leaves the SSL story intact with a recipe caveat. The d128 result was the latter: frozen-ssl 0.614 at n=1k beats random-finetuned 0.583 and the unfrozen-ssl 0.560 that the grid reported. Single-seed caveat stands (finetune.py pins seed 42; no CLI knob), so magnitudes carry more uncertainty than signs.

## 2026-08-31: Headline-Figure Endpoint Discipline (val3 fteval Only)

**Motivation:** report/5mc_model_size_scaling (the headline model-size cross-section) plotted the best val2 AUROC across eval points per combo - an oracle over the SELECTION split. Two problems surfaced by the low-n investigation: the max of an oscillating validation curve is upward-biased, and the instability is concentrated in exactly the ssl arms at low n, so the figure systematically flattered the runs the recipe destabilizes; and the number is not the checkpoint the pipeline actually selects (accuracy-selected, costing 1-3pp AUROC at n=1k).

**Method:** headline figures take endpoints exclusively from the fteval outputs (inter_ssl_eval.csv): the val2-accuracy-selected checkpoint evaluated on held-out val3 (balanced, limit 1M). No number in a headline figure comes from the selection split. The model-size figure draws three series: random and ssl under the shared joint-FT recipe (finetune_example) and the frozen-encoder anchor (finetune_lown_frozen) where rows exist at the requested size; the frozen arm was extended to all four archs so the anchor line is complete at n {1k, 5k}. Series absence degrades gracefully (discovery-driven).

**Justification:** this is the same discipline the m6A benchmark pre-registered (2026-08-27): selection on val2, endpoints on a held-out split, one figure = one row set and one eval semantics - so the two benchmarks' headline numbers are directly comparable in how they were produced. The val2-best oracle remains visible where it belongs: the trajectory probes (report/5mc_lown_trajectories, 5mc_lown_recipe_trajectories), which are about dynamics, not endpoints.

## 2026-09-01: Single-Position IPD Floors for Both Benchmarks (report/5mc_ipd_floor, report/m6a_ipd_floor)

**Motivation:** every m6A figure draws a no-model IPD floor, and the m6A story is framed by it; the 5mC figures had no such anchor, so the two benchmarks' absolute levels were not visually comparable. The comparison is informative precisely because the floors differ by an order of difficulty: m6A is nearly solved by one raw feature, CpG is not.

**Method:** one experiment run on both benchmarks' val3 memmaps: for every window position, rank all rows by the raw 0-255 codec IPD (kin1) at that position, no model, no fit; labels = which memmap root/leaf the row lives in; full split (CpG 10.7M pos / 32.2M neg; m6A 1.18M / 7.93M). The FLOOR is the best single position (argmax of the scan, by AUROC for CpG and by the pre-registered AUPR for m6A); the center value is reported alongside. Metrics are computed exactly from per-class codec histograms (Mann-Whitney with the tie term for AUROC, descending threshold sweep for AUPR), both verified against sklearn (1e-16 on 400k/class samples). CpG specifics: the CpG C is index 15 = (context - 2) // 2, not context // 2 = 16 (the G; the schema has no center_index and report/eda used 16); rows are interleaved fwd/rev views per site and the floor mixes both, matching the classifier's row population, with the per-parity split in stats.json. m6A specifics: center_index 15 from the schema; positions outside the 15bp source window (8-22) are padding, AUROC 0.5 by construction.

**Justification:** "best single position" is a well-defined no-model oracle over 32 one-feature rankers, and it removes an arbitrary geometry choice: for CpG the kinetic signal peaks at +3 from the C (idx 18, AUROC 0.5708 vs 0.5449 at the C), so anchoring on the center would understate what one raw feature can do; for m6A best IS the center T (AUPR 0.8643 / AUROC 0.9843, reproducing report/m6a_pilot_vs_floor's full-val3 numbers exactly), so the redefinition changes nothing there. The argmax is 32-way selection on millions of rows, so selection noise is negligible. AUROC is prevalence-invariant, making the full-split CpG floor commensurable with the balanced fteval endpoints. The m6A pilot figure (m6a_pilot_vs_floor) keeps its pre-registered center floor; the best-position floor is what the model-size cross-sections draw (numerically identical for m6A). Label provenance caveat unchanged: m6A labels are ipdSummary-derived (floor partly measures label circularity), CpG labels are read-level, so 0.5708 is an honest single-feature difficulty measure.

## 2026-09-01: Replicated Fine-Tune Combos: One Knob for Draw + Training Variance

**Motivation:** every grid number was a single run of a process the low-n investigation documented as unstable ("single runs of a still-unstable process disagree across batch-sequence draws", negative_results 2026-08-31), and the frozen-anchor entry's single-seed caveat applied to the whole ladder. The headline scarcity claim (SSL lift at n=1k) needs error bars, and at n=1k the uncontrolled variance is not only the batch sequence but WHICH 1k labels the draw contains: the first-N-per-class subsets are window-clustered (CpG) / ~10 fibers per class (m6A), so seed-only repeats on a fixed subset would understate the uncertainty the claim actually carries.

**Method:** one replicate index r drives both noise sources: the run trains on a disjoint deterministic chunk of the train pool (per-class offset r * train_size in sorted shard order; no RNG in selection, auditable from the offset alone) with seed 42 + r. r = 0 is byte-identical to the original runs, which therefore serve as rep 0. Both inits at rep r share the chunk, so the ssl-minus-random lift is paired per replicate; the gap figures pivot per (arch, size, rep) and report mean, min-max, and sign consistency (n_pos of n_reps) - no CIs at n <= 5. Rep counts are config data (`replicates_by_train_size`, mirroring the resources_by_train_size idiom: 5 at 1k/5k, 3 at 10k, explicit 1 at 100k, 8M unlisted). Each run additionally saves an auroc-selected sibling checkpoint (best_ckpt_auroc.pt) that fteval scores into *_aurocsel columns, so bars can be checked against the known 1-3pp accuracy-selection cost at n=1k; the sibling exists only for post-change runs (legacy rows carry nulls - the auroc-best checkpoint of an already-completed run was never saved and the run is not repeated). fteval emits one val3 row per (init, arch, size, rep) with seed/subset_offset read from checkpoint meta; `ft_collect` joins every experiment's fteval CSV into data/02_analysis/ft_metrics.parquet, the single by-hand analysis artifact.

**Justification:** the spread over r is total pipeline variance - what an independent replication with its own label draw would see - which upper-bounds both components and is the quantity the scarcity claim needs; decomposition stays possible later because finetune.py keeps explicit --seed/--subset-offset overrides (fixed chunk + varied seed isolates training noise). Chunks over a permutation because determinism is auditable and disjointness is guaranteed by construction; matched chunks across inits because the report's quantity is the paired lift. Caveats: variance is measured under the gpu-short/L40S device class (RNG and bf16 are device-bound, negative_results 2026-08-31); all reps share val2/val3, so bars contain training + draw + selection noise but no eval-set noise; chunk draws are fiber-blocked/window-clustered rather than iid rows, which is deliberate - that is the unit a real label budget arrives in. The m6A pre-registered endpoint (natural-prevalence AUPR from preds_val3 dumps) stays single-run: dumps exist for rep 0 only, and the replicate spread for m6A is reported from the fteval collection as a run-stability measure, not as the pre-registered endpoint.

## 2026-09-01: fwdrev CpG Memmap Inherits v2's Four-Way Partition Byte-Identically

**Motivation:** the dual-strand (fwdrev) 5mC arm must be comparable to the single-strand grid: val1 selects SSL checkpoints, val2 selects finetune checkpoints, val3 is the one-shot cross-experiment endpoint (2026-05-12 entry). The fwdrev CpG converter predated that discipline and wrote a two-way train/val split with an rng.choice mask - a different scheme, so even at the same seed a read could land in train on one pipeline and val3 on the other, silently contaminating any single-vs-dual-strand comparison.

**Method:** zarr_to_methyl_memmap_fwdrev now computes the split with v2's exact recipe (permutation_v1: RandomState(seed).permutation over reads, slice boundaries int(total * pct), assignment order val1/val2/val3, remainder train), factored as a module-level compute_split() and copied line-for-line rather than imported - v2 stays untouched and already-run. Defaults match v2 (0.10/0.10/0.10, seed 42). Split parameters are persisted in every split dir's schema.json under the same "splits" block. Identity is tested at two levels: compute_split against an inline re-derivation of v2's code, and end to end - full runs of both converters on the same subset zarr must give per-split window counts with v2 == 2 x fwdrev exactly (v2 writes a fwd and a rev 4-channel row per CpG, fwdrev one 6-channel row; both use the same find_cpg_positions predicate, so any count deviation means the read-to-split assignment diverged).

**Justification:** identical read-to-split assignment means the fwdrev val3 windows are exactly the windows of v2's val3 (same reads, same CpG sites), so a dual-strand-vs-single-strand endpoint difference cannot be a partition artifact. Copy-not-import keeps the validated v2 script byte-identical (its memmaps are already built) at the cost of a duplicated 15-line function, which the end-to-end count test keeps honest. The 2x count relation doubles as a regression tripwire for the samples_per_cpg contract on both sides.

## 2026-09-04: Full-Budget Frozen Arms and a Joint-Recipe Grid Instead of a Joint Rerun

**Motivation:** the replicate analysis (log 2026-09-01, report/5mc_val2_val3_tracking) showed the within-cell spread at low n is an early-stopping lottery: on the geomspace schedule `early_stop_patience: 8` eval points is ~18 steps at n=5k, and killed reps score 0.07-0.10 below same-cell survivors (pooled within-cell corr(log last_step, val3) = +0.86). The frozen anchor does not escape it (all 8 landed runs cut at steps 13-58). A follow-up trajectory analysis (log 2026-09-04) added the second half of the diagnosis: every landed 5mC joint run below 8M was cut at a median 12-14% of its budget with the LR still at 87-99% of peak, AND the joint recipe oscillates on its own account (mean eval-to-eval |dAUROC| 0.013-0.020, sign flips in 40-54% of intervals, single-interval drops up to 0.13, val loss 0.1-0.4 above its minimum by the stop), while the frozen readout is mostly monotone (flips 0.14-0.20). So the bars are honest for the recipe as run but overstate irreducible uncertainty, and a full-budget rerun of the joint recipe would remove the truncation without removing the zigzag.

**Method:** two config-only frozen arms, `finetune_frozen_full` / `m6a_frozen_full`, on the shared five-size ladder with the shared replicate block (5/5/3/1, 8M single run), both inits (random-frozen = the readout's feature-quality control), 120 runs each. The ONE change vs the landed frozen recipe is `early_stop_patience: 0`, which disables the stop in finetune.py (`patience > 0 and ...`); eval schedule, val2 accuracy selection, the aurocsel sibling, chunks and seeds are unchanged, so every cell pairs rep-for-rep with the landed grids. The m6A arm and the landed m6a_grid_2_2 set `analysis.replicate_preds: true` (register_analysis registers a natural-prevalence pred target per replicate, `pred_..._n<size>_r<rep>`, ~68 MB each, ~22 GB in total), so the pre-registered m6A endpoint gets per-rep values; 5mC arms keep rep-0 preds because their bars come from fteval's prevalence-invariant val3 AUROC. Rep-0 pred names, paths and specs are byte-identical to before the knob existed.

The joint recipe is searched, not rerun: `finetune_recipe_grid` at n=5k, head LR {3e-3, 1e-3, 3e-4, 1e-4, 3e-5} x encoder LR {same} x warmup pct_start {0.1, 0.3} x train_top_blocks {all, 1, 2, 3}, both inits, all four archs, patience 0, 60 epochs (600 steps), every cell on the landed 5k chunk (rep 0, seed 42), single run. `recipe_axes` is expanded by the torch-free scripts/utils/recipe_grid.py shared by the registry and the trainer; every axis value travels as an explicit `--override key=value` in the spec; runs land one directory level above init, the layout ft_eval already walks. `train_top_blocks: k` freezes the embedding, CNN and lower transformer blocks and trains the top k blocks with the head (the interpolation between the frozen anchor and joint FT); tied-LR cells run one AdamW group at head_lr. The grid registers no pred targets and no fteval (`analysis: {preds: false, fteval: false}`) and is excluded from ft_collect. val_limit is 200k instead of the ladder's 1M: val2 is the selection split, AUROC noise at 200k balanced rows is ~0.002 against the 0.01-0.02 eval-to-eval amplitudes the grid measures, and the 40-point eval schedule is ~5x cheaper across 1600 runs.

**Justification:** patience 0 changes nothing material above 10k (the landed 8M runs already executed all 312,500 steps; the stop fires at 30% of budget at 100k and at 12-14% below), so the frozen-full grid is the clean one-factor test of the stopping rule at low n and the single-recipe candidate for the manuscript. A recipe-identical joint rerun was dropped (user decision 2026-09-04) because the oscillation is a property of the recipe in the window where its peaks live: the 8M tails show the anneal calms the trajectory 3-4x, but at 1k/5k it would anneal an already-overfit model and the selected checkpoint would still be an early transient peak. Searching the recipe at one size keeps the joint arm's eventual grid honest: the recipe is chosen on val2 trajectories (flip fraction and max drop at or below the frozen-full 5k cells, then the highest mean paired val2 lift) and never on val3, so the endpoint split stays clean for the joint arm that adopts the winner on both benchmarks. Partial freezing is in the grid because the frozen-vs-joint question is really how much of the encoder should move, which LR alone may not resolve. The 60-epoch budget is held constant across cells rather than raised for gentle LRs only, so slowness is read off the curve (best point at the last eval) instead of confounded with budget.

## 2026-09-07: Endpoint Metrics Are Collected Once (pred_collect), Figures Never Glob Run Dirs

**Motivation:** the m6A endpoint (AUPR at natural prevalence on full val3) exists only inside the per-run prediction dumps, so five figure scripts each globbed `*/*/n*/preds_val3.parquet`, parsed the leaf with `int(leaf[1:])` and recomputed AUPR from 9.1M rows. All five broke the day replicate dirs (`n<size>_r<rep>`) appeared, and each carried its own copy of the balanced-dump guard.

**Method:** `scripts/pred_collect.py` (gwf target `pred_collect`, inputs = every pred target's val3 dump, 344 today) walks both run-tree layouts and writes `data/02_analysis/pred_metrics.parquet`: one row per dump with experiment, recipe, init, arch, size, rep, checkpoint step, row count, prevalence, `natural` (positive rate outside 0.35-0.65, the guard the figures used), AUPR and AUROC. The scalar consumers (`m6a_model_size_scaling`, `m6a_grid_gap`, `m6a_pilot_gap`, the model points of `m6a_pilot_vs_floor`) read that parquet at a fixed path, filter `natural`, and get replicates as a column (mean, min-max whiskers, per-rep points, as the 5mC twins). Row-level consumers (`m6a_confirmed_bracket`, the label-noise figures) keep reading dumps because they join individual windows against the reference-score sidecar. Same shape as `ft_collect` (fteval rows) and `grid_collect` (trajectory metrics).

**Justification:** one definition of the endpoint computation with provenance beats five, the replicate dimension becomes data instead of parsing, and a figure cannot silently change its row set when the run tree grows. The parquet is regenerated whole (minutes on CPU), so it never goes stale relative to the dumps it declares as inputs.

## 2026-09-08: Recipe-Grid Selection: the Pre-Registered Flip Gate Is Degenerate at a Plateau; Amplitude and Worst Drop Replace It

**Motivation.** The 2026-09-04 entry pre-registered the grid's selection rule on val2: flip fraction and worst single-interval drop at or below the frozen-full 5k cells, then the highest mean paired val2 lift. Applying it (analysis/5mc_recipe_grid_selection) exposed a flaw in the first criterion: the flip fraction of a converged curve is about 0.5 by construction (consecutive deltas are eval noise with random sign), so the frozen readout itself scores 0.24-0.51 at 5k and the gate passes only recipes that are still drifting slowly (two top-1 recipes with tiny learning rates), not the smoothest ones.

**Method.** The pre-registered rule is applied and reported verbatim, and the amplitude (mean |dAUROC| between consecutive eval points) is reported next to it as the stability measure that does not saturate at a plateau, together with the worst single-interval drop. No number from val3 enters the selection. Because the grid evaluated val2 on 200k rows and the frozen arm on 1M, grid amplitudes carry about twice the eval noise (~0.002 vs ~0.001 AUROC), so an amplitude gate at the frozen value is conservative; the ranking therefore reports amplitude and worst drop as numbers to read, not as a hard pass/fail, and ranks by level and paired lift.

**Outcome.** Full fine-tuning with head LR 3e-3 and encoder LR 3e-5 to 1e-4 (warmup 0.1 or 0.3) is the region that matches the frozen readout's amplitude (0.005-0.007) while beating its level by about 0.02 in every architecture; partial freezing (top 1-3 blocks) sits at the frozen level; encoder LR is the axis that controls instability and encoder LR >= 1e-3 with all blocks produces the collapse cells at d512 / d768. Candidate for the ladder: h3em3_e3em5_w0.3_topall (level 0.732 mean, +0.018 vs frozen, amp 0.0055, worst drop 0.021, lift +0.062).

**Justification.** Changing the stability instrument after seeing the data is a deviation from the pre-registration and is recorded as such; it does not touch the endpoint split (val3) and the original rule's output is kept in the report. The recipe is still selected at a single train size on the rep-0 chunk; it must be run on the full ladder with replicates before any endpoint number is quoted, and an encoder LR this small is expected to under-train from scratch at 100k and 8M, which the ladder run will show rather than assume.

## 2026-09-08: Stable End-to-End Arm: One Recipe Selected at n=5k, Run Ladder-Wide, With Two Budget Deviations

**Motivation.** The manuscript's end-to-end series was the landed recipe (head 3e-3 / encoder 3e-4, early stop patience 8), which the 2026-09-04 analyses showed to be an early-stopping lottery that oscillates at low n. The recipe grid (entry above) found a region that matches the frozen readout's amplitude and beats its level: full fine-tuning with the encoder LR 100x below the head LR. The frozen readout also lost to end-to-end fine-tuning in every m6A cell (log 2026-09-04 row, filled 09-07), so an end-to-end series without the early-stop caveat is needed on both benchmarks before the Fig 4 decision.

**Method.** Two config-only experiments, finetune_stable_joint and m6a_stable_joint, copy the landed grids and change exactly: encoder_lr 3e-4 -> 3e-5, pct_start 0.1 -> 0.3, early_stop_patience 8 -> 0, max_epochs 20 -> 60, max_steps 400,000 -> 312,500, and the 100k rung's partition (gpu-short 2h -> gpu-h200 4h). Same data, architectures, inits (auto_best), ladder, replicate block, chunks and seeds, so every cell pairs rep-for-rep with the landed and frozen arms. Own gwf group `stable_joint`; analysis knobs unchanged per benchmark (5mC rep-0 preds + fteval; m6A natural-prevalence dumps per replicate + fteval).

**Justification of the deviations.** (1) The budget is the grid's (60 epochs) rather than the ladder's (20), because the recipe was selected at 600 steps and an encoder LR of 3e-5 reaches its plateau at 5k only after ~150-200 steps in the grid trajectories; using the 200-step ladder budget would test a different recipe from the one selected. The frozen arms plateaued long before their budget, so the budget difference does not favour the frozen comparison; against the landed end-to-end recipe it is a confound that the manuscript states (the landed runs stopped at 12-14% of a 3x smaller budget). (2) max_steps caps the 8M rung at 312,500 steps, the landed and frozen arms' 8M step count, so the 8M cell stays inside the 12h H200 allocation and comparable in steps. (3) The 100k rung moves to gpu-h200 because 11,760 steps plus forty 1M-row evaluations at d768 do not fit the 2h L40S cap; the compute class of a run does not enter any metric. The recipe was chosen on 5mC val2 at one size and one chunk; running it unchanged on both ladders is the test of that choice, and an encoder LR this small is expected to under-train from scratch at 100k and 8M, which the arm will measure rather than assume. The "arms differ in exactly two fields" sentence of the frozen-vs-landed comparison does not extend to this arm; Methods must list its five changed fields.

## 2026-09-10: The Manuscript Layer Is a DAG: Collectors, Anchors, Renderers, One `report` Target

**Motivation.** The nine report/ scripts were run by hand and six of them read raw artifacts directly (ST2 walked SSL run dirs and loaded checkpoints; ST3 read BAM headers, shard headers and ST2's csv; ST4 and ST5 read ST2's csv; Fig 3b read probe histories; Fig 5a globbed results.csv). Freshness lived in the author's memory, and so did the order ST2 -> ST3/ST4/ST5. With the stable arms landing while the figure set was being frozen, a rebuild had to be a command, not a checklist.

**Method.** Four layers, each reading only the layer below. Collectors (gwf group `analysis`, CPU) turn raw artifacts into flat parquets with provenance under data/02_analysis/: ft_collect, pred_collect and collect_<exp> (now `analysis.collect: true` on the six manuscript arms) plus two new ones, `scripts/ssl_collect.py` (ssl_runs / ssl_probe_curves / ssl_attempts: per run, per milestone, per slurm job; `selected` marks the segment holding an arch's auto_best checkpoint, so one selection rule serves ST2, ST4, ST5 and Fig 3b) and `scripts/dataset_inventory.py` (datasets.parquet, long format with JSON values: BAM headers, schema files, shard-header row counts, zarr shapes, fiber partition). Anchors are the analysis/ stats.json files a table cites (targets in phase 3). Renderers (new group `report`, one target per figure or table, registry `scripts/utils/report_items.py`) read parquets, anchor stats, configs and schema files only and are leaves. The terminal `report` target writes MANIFEST.json (sha256 of every output and every input at render time, git commit); `--check` recomputes the input hashes so a checkout that leaves an output newer than a changed input is caught. `tests/test_report_registry.py` enforces the layer rule statically on every registered script. Acceptance at every step was byte identity: 18 of 26 report outputs unchanged through the migration, the rest differing only in source-path fields and md footers (and ST4's row that follows ft_metrics).

**Justification.** gwf's mtime freshness gives the rebuild for free once every read is a declared file input, and declaring the inputs is what makes a renderer honest about what it depends on: the registry test fails the day a figure script reaches into a run directory. Directories are not inputs (their mtime ignores content changes), so checkpoints, logs, schema files and shard directories are declared individually. The convention "the analysis group is never for plotting" becomes "renderers live in `report`; analysis/ diagnostics stay outside the DAG". Cost: renderers are Slurm jobs of seconds behind about thirty seconds of scheduler overhead, so a full rebuild is two minutes; the alternative, a Makefile beside gwf, would have duplicated the dependency graph that already ends at ft_collect and pred_collect.


## 2026-09-10: Fine-Tune Arms Are Named by Recipe, Not by Arrival Order ("landed" Retired as a Recipe Name)

**Motivation.** The original end-to-end grids (finetune_example, m6a_grid_2_2) had finished when the frozen and stable arms were planned, so the docs called them "the landed arms" and the word hardened into a recipe name: "landed SSL fine-tuned", "landed from scratch", "5mC end-to-end (landed)" in ST5. Once every arm had landed the label carried no information, and a reader could not tell from it what the recipe was.

**Method.** Three arm names per benchmark, each naming the property that distinguishes the recipe: early-stopped (finetune_example / m6a_grid_2_2: end-to-end, encoder LR 3e-4, early stop patience 8, 20 epochs), frozen (finetune_frozen_full / m6a_frozen_full: encoder fixed, MLP head, patience 0, full budget), stable (finetune_stable_joint / m6a_stable_joint: end-to-end, encoder LR 3e-5, warmup 0.3, patience 0, 60 epochs; the label the recipe grid gave the selected point and the gwf group). The manuscript series vocabulary (frozen SSL, frozen random, from scratch, SSL fine-tuned) is unchanged, with "(early-stopped)" or "(stable)" appended wherever both end-to-end recipes appear in one figure or table. "Landed" keeps only its plain meaning (an arm has finished). Renamed on 2026-09-10 in status.md, the manuscript plan, the two stable-arm eval scaffolds (series labels and stats.json keys), the ST5 column labels (report/recipes/make_table.py), the recipe-grid selection labels and the two model-size-scaling docstrings, plus the results and interpretation cells written that day in the 2026-09-08 log rows and the two 2026-09-10 negative-results entries.

**Justification.** The experiment log and negative-results log are append-only records, so rows written before 2026-09-10 keep the word "landed"; this entry and the glossary in status.md are the translation (landed = early-stopped). "Stable" is a measured property (trajectory amplitude at the frozen readout's level, log row 2026-09-08 filled 09-10) and is kept because renaming it "full-budget end-to-end" would hide the tenfold smaller encoder LR, which is the change that matters. "Early-stopped" is the property the manuscript must caveat for that arm, so the name carries the caveat.

## 2026-09-10: Main Figures Draw Only Full-Budget Arms; From Scratch Is the Stable Recipe's Random Init; the From-Scratch Rerun Is Parked

**Motivation.** The early-stopped grid is an early-stopping lottery (log 2026-09-01 probe row, 2026-09-04 oscillation row): its within-cell spread is stopping-rule variance, up to 0.091 AUROC at d128@10k, not draw variance. With the stable arm landed (log 2026-09-08 rows, filled 09-10) every series in Fig 2 and Fig 4 can come from an arm that ran to its full budget with no early stop, so the manuscript figures no longer carry a stopping-rule caveat in their whiskers. The one cost is known: the stable recipe's random init under-trains at 100k (negative_results 2026-09-10), and fixing it needs a from-scratch arm with its own encoder LR.

**Method.** Fig 2 and Fig 4 draw three series: frozen SSL (finetune_frozen_full / m6a_frozen_full, ssl init), SSL fine-tuned (finetune_stable_joint / m6a_stable_joint, ssl init) and from scratch (the same stable arms, random init). Panel b is frozen SSL minus from scratch and panel c SSL fine-tuned minus from scratch, each paired per replicate on the shared chunk and seed; panel c is a within-arm pair (only the init differs), panel b a cross-arm pair. The label-efficiency rows are computed per SSL series against the from-scratch mean curve. The frozen random control (frozen SSL minus frozen random, 59/60 and 60/60 positive) and the early-stopped arm move to the supplement. Decision (user, 09-10): no from-scratch rerun for this manuscript version. The rerun is parked in status.md as a from-scratch-only arm at rungs 1k to 100k with the early-stopped config minus the stop (encoder 3e-4, patience 0, 60 epochs), about 32 H200-hours for the 100k rung; the 8M from-scratch cells already exist at 3e-4 because the early-stopped arm's stop never fired at 8M (5mC 4 of 4, m6A 3 of 4 reached the 312,500-step cap, checkpoints selected before the one late collapse).

**Justification.** Against either from-scratch recipe the frozen readout beats from scratch in 51 of 52 paired cells at <= 10k, so the claim the figures support is unchanged; what moves is the rung at which from scratch overtakes the frozen readout, which the figure now places between 100k and 8M for the 8-layer models and which the text states as between 10k and 100k, citing the early-stopped 100k / 8M runs in the supplement (single runs, amplitude 0.005, well outside the zigzag regime). The random init is recipe-insensitive at 5k (0.665 to 0.680 across the 200-recipe grid), so at <= 10k the stable random init is as fair a baseline as any; it is a known 0.02 low at 100k, and the caption and Results say so. Frozen random leaves the main figures because it is a control, not a method a reader would use; its paired lift remains the feature-quality statement in the supplement. The early-stopped arm remains the source of the supplement's instability story and of the 100k / 8M from-scratch reference, so no landed run is discarded.

## 2026-09-10: Supplement Figures Live in report/supplement/ Under the report/ Rules

**Motivation.** Moving Fig 5 out of the main text needed a home for supplement figures that keeps them inside the report DAG: declared inputs, outputs beside the script, a registry entry, MANIFEST coverage and the static layer test. analysis/ is the wrong place (diagnostics, outside the DAG, free to read run dirs), and a top-level directory would have needed its own wiring.

**Method.** `report/supplement/<folder>/plot.py`, one level below the main figures, registered in scripts/utils/report_items.py like any item; outputs carry an S-number prefix (`s3_readout_stability.png`). The layer test and the manifest need no change because they operate on the registry, not on the directory tree. First occupant: S3 (the former Fig 5) with the stable trajectories added. Fig 5's feature-drift panel keeps the early-stopped arm's checkpoints (the drift anchor was computed on them) and the caption says so; recomputing it on the stable checkpoints is a checkpoint-reading analysis job, deferred with the other anchors (report-DAG phase 3).

**Justification.** The supplement is part of the manuscript and must be as reproducible as the main figures; the one-command rebuild and the byte-identity acceptance apply to it unchanged. Keeping the early-stopped arm's data in S3 is the point of the figure: it is the instability the stable recipe removed, shown next to the recipe that removed it, and it is the only place in the manuscript where that arm is drawn.

## 2026-09-11: Fig 3b Makes the Capacity Claim From the Endpoints; the Linear Probe Moves to S4; d1024 Is Not an Analysis Point

**Motivation.** Fig 3b showed the val1 linear probe at the selected checkpoint against the same probe on the random encoder. Under a label-rich linear readout the random encoder is a random-features model, so the pretrained encoder leads by only 0.06 to 0.08 AUROC, which reads as weak although the same features are worth 0.08 to 0.10 downstream at 1k. The panel also carried d1024, whose schedule (1M cosine plus a min-LR continuation after two scheduler-reset attempts) differs from every other size, and the plateau read off it does not survive that confound.

**Method.** Fig 3b is now the paired lift versus width at 1k, 5k and 10k for frozen SSL minus from scratch and SSL fine-tuned minus from scratch, from ft_metrics.parquet only (same pairs as Fig 2). The probe figure moves to the supplement as S4 (`report/supplement/pretraining_probe/`): probe AUROC along pretraining per size with the selected checkpoint marked, and the selected checkpoint versus width against the random encoder, for d128 to d768, with the IPD floor for scale. d1024 leaves every figure and claim; ST2 keeps its column labelled excluded with the reason. The claims ledger's C5 becomes a supplement statement without a plateau.

**Justification.** The capacity claim the manuscript makes is about label efficiency (the fewer the labels, the more capacity helps), and that is a statement about downstream endpoints under the paired design, not about a linear probe; putting the lift-versus-width panel in Fig 3 states it with the same numbers as Fig 2 and no new comparison. The probe remains useful as the pretraining-side check that features improve with width, which is what the supplement says. Excluding d1024 costs nothing the paper claims: no downstream run used it, and the only sentence that did ("d1024 no better") is withdrawn.

## 2026-09-11: The Aggregation Theory Leaves the Manuscript (Diagnostic in analysis/)

**Motivation.** The aggregation figure (supplement S7 for one day) was built as the reply to "is a per-read AUROC of 0.71 useful": under an equal-variance binormal model in which every read covering a site carries the same modification state, averaging k reads raises the site-level AUROC to Phi(Phi_inv(AUROC_1) / sqrt(rho + (1 - rho) / k)), where rho is the fraction of per-read variance the reads share. The 09-11 assumption check found the shape and the two-view step hold on the val3 dumps and the independence does not (ICC 0.10 by 8-mer context), and the figure was reworked the same morning to draw a band from rho = 0 to the measured rho over molecule coverage, with a ceiling panel. On review the user asked what regime the model describes, since reads overlapping a site need not share a state.

**Method.** The model describes homogeneous sites only: the benchmark libraries (one state per library by construction), bacterial motif methylation, and the clonal, bimodal majority of CpGs in a pure cell population. It does not describe allele-specific or cell-mixed CpGs, where the site-level quantity is a fraction, nor hemimethylated molecules, which break the two-view step, nor Fiber-seq m6A at all, where the per-molecule footprint is the product and averaging molecules at a site removes the signal. For the heterogeneous case the per-read score enters the fraction estimate as sqrt((f (1 - f) + 1 / d'^2) / k) under independence, so a per-read d' of 0.77 (AUROC 0.707, the d768 frozen 1k readout) needs 7.8 times the coverage of a perfect caller at f = 0.5, and the shared-context component leaves a floor of sqrt(rho) / d' = 0.4 in fraction units without per-context calibration; the 8M model (d' 1.76) needs 2.3 times and has a floor of 0.2. Decision (user, 09-11): the figure leaves the manuscript. The folder moved from report/supplement/aggregation_theory to analysis/5mc_aggregation_theory (diagnostic, outside the report DAG; registry item removed), keeping the band figure, the assumptions note and the fraction-estimation numbers in its stats.json. The Discussion answers the question in two sentences: the per-read score is the component the paper measures, the claim is the label efficiency of that component, and at 8M labels the same encoder reaches 0.89 per read, the regime callers operate in.

**Justification.** None of the paper's claims depend on the aggregation model; it was a digression with its own assumptions, in a manuscript whose second benchmark is the one assay the model cannot describe. Keeping it as a diagnostic preserves the calculation and the honest bounds (ceiling 0.955 for the frozen d768 1k readout at rho 0.10, 0.84 for d128; 0.99 unreachable below a per-read AUROC of 0.769) should the question return at the defense, without putting a scoped model in front of reviewers as if it were a result. The empirical site-level analysis (alignment plus full-val3 inference) stays parked; it is the only measurement that would place a site-level number.

## 2026-09-17: A Linear Baseline on the Raw Window, Matched to the Fine-Tune Arms (analysis/5mc_raw_logistic)

**Motivation.** The 5mC benchmark had a no-model floor (best single IPD value, 0.571) and the networks, with nothing between them: no statement of how far a linear model on the whole 32-base window gets at the label budgets the networks see. The only earlier attempt (analysis/linear, 2M rows, no ladder, no persisted output) points at a `val` leaf that does not exist and cannot run. The talk figures (report/slides) need the number at 1k and 10k, and the from-scratch series needs the same reference to be read correctly.

**Method.** sklearn logistic regression (lbfgs, max_iter 2000) on two feature sets: kinetics only (32 x IPD, PW = 64) and kinetics plus one-hot sequence (192, the networks' input; an N token is all zero). Every choice that could make the comparison unfair is tied to the fine-tune arms: the training rows are the arms' rows (first n // 2 per class after a per-class offset of rep x n, replicates 5 / 5 / 3 / 1 / 1; the script asserts its slices against LabeledMemmapDataset), the normalisation is KineticsNorm's fit on the training chunk (log1p, per-channel mean and unbiased sd over non-padded positions; full chunk at 8M where the arms subsample 1M), the endpoint is AUROC on the 1,000,000 balanced val3 rows ft_eval scores, and the one hyperparameter (L2 strength C in 0.01, 0.1, 1, 10) is selected on val2 AUROC (1M balanced rows), as the networks' checkpoints are. Every C is kept in stats.json with a `selected` flag. The slide draws the 192-feature series; the 64-feature series is kept for the question of what the sequence adds.

**Justification.** A baseline that shares chunks, split roles and endpoint with the arms can be read in the same figure and paired per replicate, which a separately sampled baseline cannot. Selecting C on val2 rather than fixing it removes the objection that a linear model at 1k with 192 features was handicapped by its regulariser; the selected C sits at the top of the grid (10) in most cells, but the endpoint is flat in C there: val3 AUROC moves by at most 0.001 between C = 1 and C = 10 in any cell up to 100k (mean at 1k 0.6064 vs 0.6061; identical to four decimals at 100k), and only C = 0.01 costs anything (0.007 at 1k), so a wider grid would not move the series. The PCA companion (analysis/5mc_window_pca) answers the unsupervised version of the same question on 200k seeded random rows per class, drawn at random because the first rows of a shard come from a handful of molecules.

## 2026-09-17: Correction to the 2026-05 Entry on Reverse-Kinetics Alignment

**Motivation.** The 2026-05 entry "Forward + Forward-Aligned-Reverse Kinetics in Each Window" cites `zarr_to_methyl_memmap_v2.py:136-139` as the matching pattern for reverse indexing. That citation is wrong in one respect that matters.

**Method.** Two self-consistent frames exist. Forward frame: forward sequence S[a:b] with `ri[L-b : L-a][::-1]` (the fwdrev writers, `bam_to_labeled_memmap.py`). Reverse frame: `comp(S[a:b])[::-1]` with `ri[L-b : L-a]` as stored, no flip. v2 mixes them: the sequence in the reverse frame, the kinetics flipped into the forward frame, which mirrors the kinetics inside the window. Both frames also assume the zarr holds the read in native orientation, which `bam_to_zarr.py` does not guarantee for aligned BAMs.

**Justification.** Measured in analysis/strand_view_alignment; derivation, code locations and required changes in docs/indexing_bug_v3.md. Any future writer states which frame it uses and passes the physical acceptance test of that document (section 10) instead of a test that restates its own slicing.

## 2026-09-19: Physical Acceptance Statistic for the Strand Views (tests/test_strand_views.py)

**Motivation.** The tests that guarded the reverse view restated the writer's own slicing (`ri[rev_start:rev_end][::-1]`), so they certified defect A twice (docs/indexing_bug_v3.md section 4). The fix plan (`~/.claude/plans/pasted-content-id-7305-make-a-graceful-shore.md`, five gated phases) starts with tests that assert a physical property and fail on the writers of today, so that the same test fails on the old output and passes on a fixed one. The property: IPD depends on the local sequence, with the same offset profile on both strands, so in an aligned row the IPD at t is explained by the bases at t-4 .. t+1 and not by those at t+2 .. t+4.

**Method.** Two statistics, both pooled eta2 (share of the variance of log IPD explained by the four bases). CpG windows (defect A): E[k, k'] = eta2 of IPD[k] by base[k'] over all windows of one parity, k not in {15, 16}; the mean of E on the local band k' - k in [-4, 1] must exceed twice the mean on the mirror band k + k' in [27, 32] (overlap cells excluded), in both views. Pretraining segments (defects B and C): eta2 of IPD[t] by base[t + d] pooled over full 4096-base segments per (view, mapping strand) cell, mapping strand from a positional replay of the BAM under the writer's keep rule; the mean at d = -4 .. -2 must exceed three times the mean at d = +2 .. +4 in all four cells. Plus a zarr test (every read equals `get_forward_sequence()`, primary records only) and a layout test (odd row = reverse complement of the even row, same padding). Fixtures: the 995-read unmethylated subset (88,050 windows per view, no modification signal) and the first 1,000 records of `da1_subset_10k.bam` (about half reverse-mapped, one supplementary record). Each fixture is parametrized over the writer module and built through the writer's command line, the contract the gwf templates use. Lifecycle: fail today; after the fix the old-writer parametrizations are marked `xfail(strict=True)` so the etiology stays executable; deleted at fold-in with the old scripts. Run time 36 s on node-local /tmp.

**Justification.** The argmax rule of the bug document ("IPD[k] is best explained by the base at k + 1") is a majority rule: the profile has two strong offsets, d = -4 and d = +1, and the argmax hits k + 1 at 19 of 26 positions even on 88k windows, so a per-position assertion would be flaky. The mirror of defect A is k-dependent (position k carries the kinetics of 31 - k), so a fixed-offset profile cannot see it on 32-base windows (the mirrored view keeps a local/mirror mass ratio of 2.8 on the pooled fixed-offset profile); the E-matrix band statistic sees it directly: forward view 7.1, mirrored reverse view 0.17, the section 2 reverse view 6.0 on the fixture, 2.1 / 0.41 / 2.4 already at 2,000 windows. For segments the arrangements are fixed-offset (aligned: upstream; the third arrangement of reverse-mapped reads under C: downstream; unrelated kinetics: flat), so the fixed-offset ratio separates them by two orders of magnitude (measured 8.7 to 12.3 against 0.1 to 1.2). Per-segment R2 above 0.03 (check.py) would need a fraction threshold (3.7 percent of aligned segments miss it) and is kept for the cross-tab on the real stores, not as the test. The thresholds (2 and 3) sit 3x to 40x inside the measured margins.

**Addendum 2026-09-22.** The pooled statistics settle alignment to the resolution of the IPD dependency (a few bases) and cannot see two column-level errors: a swap of the IPD and PW columns (PW is sequence dependent too) and an exactness slip at segment boundaries. Once the v3 construction had passed the physical tests on the real stores, an element-exact test was added beside them (`test_ssl_rows_equal_the_construction`; the CpG store has the equivalent in the v2 / v3 pairing test): every row must equal the construction derived from the zarr, for first, middle and partial last segments, pad channel included. It restates the slicing, which is why it was not the acceptance test; as a regression guard for a slicing that has been physically validated it is the right tool. On the real yoran_raw_v3.memmap, 1,225 segments of the first 300 reads matched with zero mismatches.

## 2026-09-19: The v3 Writers Beside the Old Ones, and How Their Stores Are Registered

**Motivation.** The three defects of docs/indexing_bug_v3.md live in three writers (`bam_to_zarr.py`, `zarr_to_memmap_instanceNorm.py`, `zarr_to_methyl_memmap_v2.py`) whose outputs underlie every checkpoint and result on record. The fix must leave those scripts, stores and results untouched, produce the corrected stores under new roots, and keep the etiology executable: the same physical test fails on the old output and passes on the new.

**Method.** Shape (2) of the fix plan: three self-contained sibling scripts, `scripts/bam_to_zarr_v3.py`, `scripts/zarr_to_memmap_v3.py` and `scripts/zarr_to_methyl_memmap_v3.py`, each a drop-in for its predecessor (the flags its gwf template passes, the same output layout, dtype, row order, split and schema fields) with the change and nothing else. The zarr and CpG writers were derived from the old files by exact-anchor replacement (every untouched line byte-identical; the profiler boilerplate dropped from the zarr writer); the SSL writer is the raw path of the old one, without the normalize and filter_qual options nobody uses. Conventions the new stores carry: the zarr attr `orientation: native`; `schema.json` gains one field, `rev_kinetics_indexing` (`ri[L-end:L-start]`, `ri[L-win_end:L-win_start]`), and the CpG schema's `source` names the v3 module. The reverse row is always the reverse-complemented sequence with the reverse-strand kinetics of the same base pairs, so `zarr_to_memmap_v3` accepts `--reverse_complement` (the memmap_raw command line) and refuses to run without it. Registry: `memmap_v3` (CPG_VARIANTS, `templates.memmap_cpg_conversion_v3`) and `memmap_raw_v3` (SSL_VARIANTS, `templates.memmap_conversion_v3`) are one row plus one key each, the mechanism `memmap_raw` and `memmap_fwdrev` already use. The zarr step is hard-wired to `templates.zarr_conversion` and an entry has one `zarr` key, so the native rebuild is a new entry `yoran_v3` in `CONFIG['datasets_v3']` registered through the same `register_dataset` with one added keyword, `zarr_template=templates.zarr_conversion_v3` (route alpha of the plan; the alternative was explicit hand-wiring on the pair-val precedent). The pair-val map gains the tuple `('ssl_pair_val_v3', 'memmap_raw_v3')`. Templates and command lines carry no flag; spec hashing is off, so no existing target's state depends on the specs.

**Justification.** A flag threaded through templates and command lines (shape 1) would live in every command line forever and put a behaviour switch into the variant table, which today selects only the writer; the shared machinery a flag would save is small (`ShardWriter` 30 lines, the split 12, the loop 25). Separate scripts make the fold-in a file move plus a template rename, as v1 to v2 was, and nothing in the new code depends on the old module, which can move to archive/. The keyword on `register_dataset` is the smallest faithful extension for the zarr step: target names, dependency edges and the pair-val wiring for `yoran_v3` come from the same code as for every other dataset, and the keyword disappears at fold-in. Registering the new arm in FINETUNE_EXPERIMENTS moves the collectors and the report renderers downstream of them (`ft_collect`, `pred_collect`, `collect_all`, `fig1c_5mc_ladder`, `fig2_5mc_lift`, `fig3_m6a_label_efficiency`, `st1_endpoints`, `st4_evaluation_contract`) to shouldrun until the arm lands, as every earlier arm did; the shared reprobe targets keep the v2 paths because the first config naming an SSL dir wins (`setdefault`), so the ssl_58 checkpoint selection is unchanged for old and new arms alike.

## 2026-09-22: Pretraining Again on the Corrected Store (ssl_64): One H200 Node per Width, ssl_58's Step Budget, a Seeded Shard Subset

**Motivation.** Phase 3 of the strand-view fix reruns the ssl_58 recipe on `yoran_raw_v3.memmap`, where both views of every read pair the sequence with its own kinetics. The comparison the manuscript needs is ssl_64 against ssl_58 width by width, so every choice other than the store should be the same or an explicitly stated equivalent. Three could not be the same: the hardware (GenomeDK's two 4 x H200 nodes instead of Gefion's 8 x H100 nodes), the stop rule (ssl_58 ran to a 96 h walltime), and the corpus (the complete v3 store, 11,768 shards or 6.32 TB, exceeds a node's NVMe, and the old store turned out to be a truncated build).

**Method.** (1) Hardware: one node per width, 4 ranks, per-rank batch = ssl_58's global batch / 4 (the invariance stated 2026-08-25: the per-sample reconstruction loss makes the global batch the quantity that matters), two widths at a time, one per node. The Phase 3a pilots (log rows 2026-09-21) measured 14.7 it/s at d768 and 16.5 at d128 on 4 ranks, staging at 4.9 GB/s with 48 streams, and that the copy does not count against the 75 percent utilisation rule. (2) Stop rule: `total_steps` = ssl_58's last milestone per width (2.40M / 4.39M / 5.23M / 5.70M at d128 .. d768), so each run ends at the step its counterpart reached, with `schedule_steps` 1M unchanged (the LR is at its 1.5e-5 floor from step 1M on in both grids). The walltime (60 / 120 / 144 / 168 h) is a cap at 1.3 to 1.5 times the expected duration (41 / 83 / 100 / 114 h: steps over the measured or interpolated it/s, plus one probe eval of 8.3 to 36 s per 10k steps, plus 15 min of staging), not a budget; `resume_from` is the fallback. Selection stays the val1 probe argmax over milestones. (3) Corpus: a seeded random subset of 8,197 shards (`stage: shuffle, seed 42`), 134.3M rows or 4.40 TB, staged once per allocation and recorded in `<exp_dir>/staged_shards.txt` by the template (`templates.staged_manifest_cmd`), which aborts a resume whose list differs. Found while sizing it: `yoran_raw.memmap` has 8,197 shards because its writer was killed on 2026-05-08, and the four ssl_58 `_long` runs, launched on 2026-05-07 while that writer was still running, globbed 108,216,320 rows = 6,605 shards (the `SSL dataset` line of their stdout; their `Steps per epoch` 211,360 at d768 is 108,216,320 / 512), about 56 percent of the reads and all from the start of the coordinate-sorted BAM. The v3 subset is drawn from the whole genome.

**Justification.** Ending at a fixed step rather than a walltime removes the hardware from the comparison: ssl_58's trajectories are on record at every milestone, so the two grids compare step for step and at each grid's own selected checkpoint. A step budget also makes the epoch count explicit: over 134.3M rows (8,197 x 16,384) the runs see 21.7 / 39.9 / 67.0 / 73.2 epochs at d768 .. d128 (steps over rows / global batch: 5.70M / 262,304, 5.23M / 131,152, 4.39M / 65,576, 2.40M / 32,788) against ssl_58's 27.0 / 49.5 / 83.1 / 90.8 over 108.2M rows; the number of samples drawn is identical, the number of distinct segments 24 percent larger. 8,197 rather than 6,605 keeps the plan's approved number and the NVMe fits it; at a fixed sample budget more distinct segments means fewer repeats and nothing else, and matching ssl_58's 6,605 exactly is one number in four configs if the exact volume is preferred. The subset changes data exposure in one stated way, genome-wide instead of the first chromosomes, which was a property of the old store's truncation rather than a design of ssl_58. The manifest makes the corpus an artifact on disk rather than a consequence of directory order and a seed, as the validation splits are.

## 2026-09-28: The Early-Stopped Arm Is Superseded and Not Reported; the Hand-In Is the Lower-Bound Manuscript

**Decision (09-23).** The early-stopped fine-tune arm (finetune_example / m6a_grid_2_2: encoder 3e-4, patience 8 on val loss, accuracy selection) is superseded by the stable recipe and does not appear in the manuscript, the supplement or the tables: not as a series, not as a comparison, not as the motivation for the frozen readout. It is not a data point: the recorded problems are early stops in the first quarter of the budget at or below 10k, non-monotone val AUROC in about half the evaluations, the d128 oscillation and the accuracy-selection cost, and the stable arm answers every question the early-stopped arm was used for. Consequences: S3, ST1, ST4, ST5 and the Methods "Frozen Readout" paragraph are rebuilt from the frozen and stable arms only; the crossover between the frozen readout and from scratch is quoted on the stable baseline (between 100k and 8M), with the stable recipe's under-training of a random encoder at 100k stated as a limitation rather than compared against the old arm.

**Decision (09-23/28, hand-in scope).** The 10-09 hand-in is the lower-bound manuscript: main figures on the old stores, the strand-view defects disclosed, plus one Results subsection on the fixed CpG store with the same ssl_58 encoders (analysis/5mc_cpgv3_by_view; the stable arm on cpg_v3 to be added at 1k to 10k). Numbers from ssl_64 enter only if the encoder and its frozen arm at 1k to 10k have landed by 10-05; otherwise they are defense material (10-22). The publication version waits for ssl_64 and Phase 4. Justification: the queue put the d512 / d768 encoders at 10-01 / 10-02 and d256 at 10-07 (a maintenance reservation on all GPU nodes 10-01 12:00 to 16:00 blocks the 6 d d512 job until after it), the arms need the same two nodes, and the by-view gate already shows the published lift is conservative (d768 frozen at 1k 0.703 to 0.802 with the same encoders). Writing rule so the later swap is cheap: every number in the Results from a stats key or ST cell, claims stated at the ledger level rather than per cell, the fold-in list in the plan kept current; the frozen-versus-fine-tuned tie at 1k, the d128 exceptions and the exact width ordering are the statements most likely to change shape.

**Reporting conventions settled in the same sessions.** Two to three numbers per claim in the Results prose (one anchor level or lift at d768, the paired sign count, the crossover), per-width lists in the figures and ST1; sign counts rather than intervals at n = 5; one endpoint name (val3); one sign convention for paired differences stated once; wall times from slurm accounting (analysis/ft_walltime), not from memory.

## 2026-09-28: The Logistic Ladder as the Proxy for the Frozen Arm; Readout Layer and Position Measured, the Default Kept

**Motivation.** Each new encoder raises the same two questions before its Phase 4 arm exists: how its frozen readout compares with the previous encoder at the manuscript's label rungs, and whether the centre latent of the top block is the right thing to read. So far they were answered by the fine-tune arm (120 GPU runs) or by inference from the PCA figure, whose best-single-component score turned out not to track readout quality (negative_results 2026-09-28).

**Method.** analysis/5mc_readout_ladder: sklearn logistic regression on the 768-d centre readout, the arms' replicate chunks at 1k / 5k / 10k / 100k, C from {1e-4, 1e-3, 1e-2, 1e-1, 1} selected on val2, endpoint val3 AUROC, features z-scored on the training pool, every encoder on the same rows in one script; CPU, about 50 min for three encoders. analysis/5mc_readout_layer_sweep: the same head at 10k labels on every (layer, latent position), the stem plus eight blocks by eight positions, activations captured in one pass through the encoder's public methods, C from the three values the ladder ever selected.

**Justification.** On the ssl_58 encoder the ladder reproduces the frozen MLP arm on v3 (0.802 / 0.826 / 0.834 / 0.858) to within 0.004 at every rung, so it is a faithful stand-in at a thousandth of the cost, and it pairs encoders on identical rows, which the arms do only across submissions. The sweep answers the head-design question with numbers rather than by adopting the MAE literature's remedies: the centre position is best at every depth for every encoder, and the best layer (blocks 5 and 6) is 0.008 to 0.009 above the top block for both pretrained encoders. The default readout stays: a 0.01 gain from a mid-layer probe would change no claim and would make the frozen arm's readout differ from the fine-tuned arm's; the measured gap is recorded for the Discussion. C values above 1e-2 were never selected for any representation and are dropped from the sweep's grid on cost grounds.

## 2026-09-28: The Report Layer Draws From the Corrected CpG Store; the v2 Render Is Frozen as report_v2/; Anchors Are gwf Targets

**Decision (user, 09-28).** A Results subsection on the fixed store beside main figures on the defective store would give the reader two headline numbers for one quantity, so the manuscript's 5mC figures and tables are rendered from the corrected store cpg_{pos,neg}_v3.memmap with the existing ssl_58 encoders: Fig 1c and Fig 2 from finetune_frozen_full_cpgv3 and finetune_stable_joint_cpgv3, ST1 and ST5 from the same arms, S3 from their curves, ST3 from the v3 inventory, ST4 from the v3 schema and the stable cpgv3 config. The v2 render is kept byte for byte as report_v2/ (the user's copy); reverting is one commit of name edits, and the re-render from the old names reproduces the frozen figures because the collectors are deterministic over unchanged CSVs. The m6A items are unchanged (their windows do not pass through the affected writer; a mirror check on that store is still open). The corpus defect (B and C) remains in the encoders and is disclosed as a limitation; ssl_64 is the publication encoder. The hand-in scope of 09-23 (old store plus a subsection) is superseded.

**Consequences.** (1) The corrected-store ladder is completed rather than staged: the stable arm at every rung including 100k and 8M, and the frozen arm at 8M, run inside the report chain (one `gwf run report`: 176 fine-tune and dump targets, two ftevals, ft_collect, pred_collect, dataset_inventory, the floor anchor, ten items, the manifest; no SSL target). The 8M rung's walltime is 3 h in both cpgv3 configs (measured 15 to 32 min frozen, 27 to 84 min stable on one H200) so the jobs can backfill ahead of the 10-01 maintenance reservation; configs are not inputs of fine-tune targets, so the edit re-triggers nothing. (2) The 5mC IPD floor is recomputed on the v3 store by analysis/5mc_ipd_floor_v3, registered as the gwf target anchor_5mc_ipd_floor_v3 (group analysis, templates.report_script with an options override, inputs = the val3 shard and schema files): the first anchor produced by the DAG. The per-parity split changes because the odd rows are no longer mirrored. S4 keeps the v2 floor, since its probe ran on v2 val1. (3) The early-stopped arm leaves S3 (trajectories and endpoint spread only; the feature-drift panel computed on its checkpoints is dropped), ST1, ST4 (the selection-cost row reads the four manuscript arms) and ST5 (the * marks are relative to the stable arm). (4) ST4's label caveat no longer claims a re-check on the confirmed subset: WP5 is cut for the hand-in. (5) Rule (CLAUDE.md 8, added 09-28): every persistent result, anchors included, comes from committed code run as a gwf target. A by-hand floor run started in the session was killed and its outputs discarded; the renderers were checked only on throwaway renamed copies of the v2 parquets in the scratchpad, which reproduced the v2 numbers and were deleted.
