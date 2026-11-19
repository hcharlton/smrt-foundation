# archive/smrt_foundation/model_retired.py
"""Model classes retired from smrt_foundation/model.py on 2026-11-02, and three read-out variants
retired on 2026-11-19 (the last section of this file).

Nothing live constructs these. Each belongs to a pretraining or classification lineage whose
experiments were archived on 2026-08-14 (tracking/ssl_lineage.md; archive/README.md):

  CNNTissue, SmrtEncoderTissue, TissueClassifier      supervised_52_tissue (six-channel tissue reads)
  Smrt2Vec                                            latent-masked predictor of the first SSL trainer
                                                      (archive/train_ssl.py, train_run_0.py, train_run_1.py)
  Smrt2VecInputMask                                   ssl_21, ssl_23, ssl_26 (kinetics masked at the input, AgInfoNCE)
  Smrt2VecInputMaskToken                              mask-token variant, never run as an experiment
  Smrt2VecInputMaskLN, Smrt2VecInputMaskLNSmallRF     ssl_57 (LN projection head); imported by ssl_59, ssl_60, ssl_62
  MLPProjectionHead, _masked_mean_pool, SimCLRSmrt    ssl_50 to ssl_54 (SimCLR, NTXent in loss.py)
  MLPProjectionHeadLN, SimCLRSmrtLN                   ssl_55, ssl_56
  DirectClassifierNoTransformer                       supervised_32_no_transformer (CNN-only ablation)
  SmrtAutoencoderMAE                                  ssl_59_mae; its test is archive/tests/test_autoencoder_mae.py
  DirectClassifierMidLayer, DirectClassifierWithDecoder, DirectClassifierBigHead (and _encoder_cls)
                                                      read-out variants of supervised_53 (archive/scripts/ds_grid_v3.py);
                                                      no builder since the 2026-11 compute-layer redesign

The classes are copied verbatim, section comments included, except that the two TransformerBlock
constructions lost their unused max_len argument when the live block dropped it (2026-11-02). The building blocks they compose
(SmrtEncoder, SmrtEncoderSmallRF, SmrtEmbedding, PositionalEncoding, TransformerBlock, ResBlock,
CNN, SmrtDecoder) are imported from the live module as it stands on the day of the move; this
file is not maintained with it. The archived experiments' train.py files still import these
names from smrt_foundation.model and run only from a checkout of the retiring commit (archive/README.md).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from smrt_foundation.model import (
    CNN, PositionalEncoding, ResBlock, SmrtDecoder, SmrtEmbedding, SmrtEncoder,
    SmrtEncoderSmallRF, TransformerBlock, centre_latent, classifier_head,
)

class CNNTissue(nn.Module):
  """Deeper CNN for the tissue classifier.

  Adds three more stride-2 stages on top of `CNN` so total downsampling
  is 32x instead of 4x. With ctx=2048 the encoder output is T_latent=64
  rather than 512. This is the lever that makes mean-pool over the
  transformer output learnable: each position now carries 8x more
  gradient than the shallow CNN, and 8x more receptive-field-per-latent
  (so each latent summarises a meaningful chunk of the read).

  Not used by SmrtEncoder / Smrt2Vec / DirectClassifier / SmrtAutoencoder
  by design - those models keep the original 4x CNN. Tissue checkpoints
  are not encoder-compatible with SSL/CpG checkpoints.
  """
  def __init__(self, d_model, max_len, dropout_p):
    super().__init__()
    self.max_len = max_len
    self.in_channels = d_model
    self.extractor = nn.ModuleList([
          ResBlock(self.in_channels, self.in_channels, kernel_size=7),            # T
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T

          ResBlock(self.in_channels, self.in_channels, kernel_size=3, stride=2),  # T/2
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/2
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/2

          ResBlock(self.in_channels, self.in_channels, kernel_size=3, stride=2),  # T/4
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/4
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/4
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/4

          ResBlock(self.in_channels, self.in_channels, kernel_size=3, stride=2),  # T/8
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/8

          ResBlock(self.in_channels, self.in_channels, kernel_size=3, stride=2),  # T/16
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/16

          ResBlock(self.in_channels, self.in_channels, kernel_size=3, stride=2),  # T/32
          ResBlock(self.in_channels, self.in_channels, kernel_size=3),            # T/32
          ])
    self.dropout = nn.Dropout(p=dropout_p)
    self.output_shapes = self._get_output_shape()
    self.r0 = self._compute_r0()

  def _compute_r0(self):
    cum_rf = 1
    cum_stride = 1
    for block in self.extractor:
      cum_rf += (block.kernel_size - 1) * cum_stride
      cum_stride *= block.stride
      cum_rf += (block.kernel_size - 1) * cum_stride
    return cum_rf

  def forward(self, x, mask):
    for block in self.extractor:
      x, mask = block(x, mask)
    x = self.dropout(x)
    return x, mask

  def _get_output_shape(self):
    dummy_x = torch.randn(1, self.in_channels, self.max_len)
    dummy_mask = torch.randn(1, self.max_len)
    output, mask = self.forward(dummy_x, dummy_mask)
    return output.shape, mask.shape


### Main Model
class Smrt2Vec(nn.Module):
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096, p_mask=0.05, mask_size=6):
    super().__init__()
    self.d_model = d_model
    self.p_mask = p_mask
    self.mask_size = mask_size
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)

    # components specific to pretraining
    self.mask_vec = nn.Parameter(torch.randn(d_model))
    self.project =  nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(), # avoid negative values being ignored with ReLU
        nn.Linear(d_model, d_model)
        )
  def apply_mask(self, x_emb, pad, p_mask, mask_size):
    B, T, C = x_emb.shape
    mask_idx_centers = (torch.rand(B, T, device=x_emb.device) < p_mask) & ~(pad.bool())
    mask_idx_full = F.max_pool1d(
        mask_idx_centers.float(),
        kernel_size=mask_size, stride=1, # hyperparameter here...
        padding=mask_size//2
      ).bool()[:, :T] & (~pad.bool())
    x_masked = x_emb.clone()
    x_masked[mask_idx_full] = self.mask_vec.to(dtype=x_emb.dtype, device=x_emb.device)
    return x_masked, mask_idx_full
  def forward(self, x):
    # dowsampled latents with pe (no transormer block yet)
    z, z_pad, targets = self.encoder.get_latents(x)
    # mask indices for loss
    z_masked, z_masked_bool = self.apply_mask(z, z_pad, self.p_mask, self.mask_size)
    z_masked_pe = self.encoder.add_pe(z_masked)
    # run through transformer
    c = self.encoder.forward_transformer(z_masked_pe, z_pad)
    # project
    c_proj = self.project(c)
    return c_proj, targets.detach(), z_masked_bool # projected transformer output, detached unmasked downsampled latents (not transfomer applied), boolean matrix of where the targets are



class Smrt2VecInputMask(nn.Module):
  """
  SSL model with input-level masking (wav2vec 2.0 style).

  Masks raw input kinetics BEFORE the CNN, forcing the encoder to learn
  representations without information at masked positions. The CNN's
  107-base receptive field means latent masking (Smrt2Vec) leaks information
  through overlapping receptive fields — this class fixes that.

  Same return signature as Smrt2Vec: (c_proj, targets, mask_idx)
  Uses the same SmrtEncoder, so pretrained weights transfer to DirectClassifier.
  """
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096, p_mask=0.15, mask_size=10):
    super().__init__()
    self.d_model = d_model
    self.p_mask = p_mask
    self.mask_size = mask_size
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)

    self.project = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model)
    )

  def apply_input_mask(self, x, p_mask, mask_size):
    """Mask kinetics channels at the input level (before CNN).

    Zeros out kinetics (channels 1, 2) at random contiguous spans.
    Keeps sequence tokens (channel 0) and padding mask (channel 3) intact.

    Returns:
      x_masked: input with kinetics zeroed at masked positions
      mask_bool: boolean mask at input resolution [B, T]
    """
    B, T, C = x.shape
    pad = x[..., 3]

    # Sample mask centers, exclude padding
    mask_centers = (torch.rand(B, T, device=x.device) < p_mask) & ~(pad.bool())

    # Expand centers into contiguous spans
    mask_full = F.max_pool1d(
        mask_centers.float().unsqueeze(1),
        kernel_size=mask_size, stride=1,
        padding=mask_size // 2
    ).squeeze(1)[:, :T].bool() & ~(pad.bool())

    # Zero out kinetics at masked positions, keep seq and pad intact
    x_masked = x.clone()
    x_masked[mask_full, 1] = 0.0  # fi / IPD
    x_masked[mask_full, 2] = 0.0  # fp / pulse width

    return x_masked, mask_full

  def _downsample_mask(self, mask, target_len):
    """Downsample input-resolution mask to CNN output resolution.

    A downsampled position is masked if ANY of its corresponding
    input positions were masked (conservative — ensures we predict
    at every position that lost information).
    """
    m = mask.float().unsqueeze(1)  # [B, 1, T]
    # Match the CNN's two stride-2 downsampling blocks
    m = F.max_pool1d(m, kernel_size=2, stride=2)  # T → T/2
    m = F.max_pool1d(m, kernel_size=2, stride=2)  # T/2 → T/4
    return m.squeeze(1).bool()[:, :target_len]

  def forward(self, x):
    # Targets: unmasked CNN features (no grad needed for targets)
    with torch.no_grad():
      _, _, targets = self.encoder.get_latents(x)

    # Masked path: mask input kinetics, then run through full encoder
    x_masked, input_mask = self.apply_input_mask(x, self.p_mask, self.mask_size)
    z, z_pad, _ = self.encoder.get_latents(x_masked)
    z = self.encoder.add_pe(z)
    c = self.encoder.forward_transformer(z, z_pad)
    c_proj = self.project(c)

    # Downsample mask to match CNN output resolution
    ds_mask = self._downsample_mask(input_mask, z.shape[1])

    return c_proj, targets.detach(), ds_mask


class Smrt2VecInputMaskToken(nn.Module):
  """
  SSL model with input-level mask-token injection (wav2vec 2.0 style, mask-token variant).

  Variant of Smrt2VecInputMask. Instead of zeroing kinetics channels at the
  raw input, this class lets the embedding run normally, then overwrites the
  embedding output at masked positions with a learnable d_model mask token
  before the CNN. Compared to:

  - Smrt2Vec (latent-level masking after the CNN): the original kinetics
    never reach the CNN through the masked path, so the CNN's 107-base
    receptive field cannot leak the masked values through neighboring latents.

  - Smrt2VecInputMask (zeroing channels 1, 2 at the raw input): zeros are
    indistinguishable from "real value at the mean of the normalized
    distribution" because KineticsNorm mean-centers the kinetics, so the
    encoder gets no signal that a position is masked. The learnable token
    here gives the encoder an explicit, distinct mask signal at the same
    representational level as the embedding output.

  Architectural differences from Smrt2VecInputMask:
    - Adds self.mask_vec: nn.Parameter(d_model), same shape as Smrt2Vec.mask_vec.
    - apply_input_mask returns only the boolean mask, not a masked input tensor.
    - forward() runs encoder.embed -> inject mask_vec -> encoder.cnn -> add_pe ->
      forward_transformer manually (cannot use encoder.get_latents on the
      masked path because it has no mid-call hook).

  Same return signature as Smrt2VecInputMask: (c_proj, targets, mask_idx).
  Uses the same SmrtEncoder, so pretrained encoder weights remain
  interchangeable with DirectClassifier for fine-tuning.
  """
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096, p_mask=0.15, mask_size=10):
    super().__init__()
    self.d_model = d_model
    self.p_mask = p_mask
    self.mask_size = mask_size
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)

    # Learnable mask token, injected at the embedding output before the CNN.
    # Same shape as Smrt2Vec.mask_vec so the parameter has equivalent capacity.
    self.mask_vec = nn.Parameter(torch.randn(d_model))

    self.project = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model)
    )

  def apply_input_mask(self, x, p_mask, mask_size):
    """Sample a contiguous-span boolean mask at input resolution.

    Returns:
      mask_full: boolean mask at input resolution [B, T]. Padded positions
                 are excluded from the mask.

    The actual mask token injection is performed at the embedding output
    in forward(); this method only samples which positions to mask.
    """
    B, T, _ = x.shape
    pad = x[..., 3]

    # Sample mask centers, exclude padding
    mask_centers = (torch.rand(B, T, device=x.device) < p_mask) & ~(pad.bool())

    # Expand centers into contiguous spans
    mask_full = F.max_pool1d(
        mask_centers.float().unsqueeze(1),
        kernel_size=mask_size, stride=1,
        padding=mask_size // 2
    ).squeeze(1)[:, :T].bool() & ~(pad.bool())

    return mask_full

  def _downsample_mask(self, mask, target_len):
    """Downsample input-resolution mask to CNN output resolution.

    A downsampled position is masked if ANY of its corresponding
    input positions were masked (conservative -- ensures we predict
    at every position that lost information).
    """
    m = mask.float().unsqueeze(1)  # [B, 1, T]
    # Match the CNN's two stride-2 downsampling blocks
    m = F.max_pool1d(m, kernel_size=2, stride=2)  # T -> T/2
    m = F.max_pool1d(m, kernel_size=2, stride=2)  # T/2 -> T/4
    return m.squeeze(1).bool()[:, :target_len]

  def forward(self, x):
    # Targets: unmasked CNN features (no grad needed for targets)
    with torch.no_grad():
      _, _, targets = self.encoder.get_latents(x)

    # Sample the input-resolution mask
    input_mask = self.apply_input_mask(x, self.p_mask, self.mask_size)

    # Run the embedding manually so the learnable mask token can be injected
    # between embed and CNN. encoder.get_latents() is not used here because
    # it has no mid-call hook for swapping in the mask token.
    x_nuc = x[..., 0]
    x_kin = x[..., 1:3]
    x_pad = x[..., 3]
    x_emb = self.encoder.embed(x_nuc, x_kin, x_pad)  # [B, T, d_model]

    # Replace the embedding at masked positions with the learnable mask token
    x_emb = x_emb.clone()
    x_emb[input_mask] = self.mask_vec.to(dtype=x_emb.dtype, device=x_emb.device)

    # Continue through CNN, PE, transformer
    z, z_pad = self.encoder.cnn(x_emb.permute(0, 2, 1), x_pad)
    z = z.permute(0, 2, 1)
    z = self.encoder.add_pe(z)
    c = self.encoder.forward_transformer(z, z_pad)
    c_proj = self.project(c)

    # Downsample mask to match CNN output resolution
    ds_mask = self._downsample_mask(input_mask, z.shape[1])

    return c_proj, targets.detach(), ds_mask


class DirectClassifierNoTransformer(nn.Module):
  """CNN-only ablation of DirectClassifier.

  Same SmrtEmbedding and CNN as the default encoder, but no PositionalEncoding
  and no TransformerBlocks. The classification head (center latent -> d/2 ->
  GELU -> 1) is identical to DirectClassifier.

  Intended as a capacity ablation of the supervised baseline at ctx=32, where
  the default CNN's receptive field (107) already covers the full 32-base
  input. Under that condition every CNN output latent is a function of the
  entire input, so the transformer's bidirectional attention has less to
  contribute than it would at longer contexts — its job is just to re-mix
  latents that each already see everything. This class tests how much of the
  supervised baseline's accuracy actually depends on that re-mixing.

  State dict keys are NOT interchangeable with DirectClassifier: the
  submodules (embed, cnn, head) sit directly on self instead of underneath
  self.encoder, so weights cannot be transferred between the two classes.
  This is fresh-training only.
  """
  def __init__(self, d_model, max_len, dropout_p=0.01):
    super().__init__()
    self.d_model = d_model
    self.embed = SmrtEmbedding(d_model)
    self.cnn = CNN(d_model, max_len=max_len, dropout_p=dropout_p)
    self.head = nn.Sequential(
      nn.Linear(d_model, d_model // 2),
      nn.GELU(),
      nn.Linear(d_model // 2, 1),
    )

  def forward(self, x):
    x_nuc = x[..., 0]
    x_kin = x[..., 1:3]
    x_pad = x[..., 3]
    z = self.embed(x_nuc, x_kin, x_pad)          # [B, T, d]
    z, _ = self.cnn(z.permute(0, 2, 1), x_pad)   # [B, d, T/4]
    z = z.permute(0, 2, 1)                        # [B, T/4, d]
    return self.head(z[:, z.shape[1] // 2, :])    # [B, 1]


class SmrtAutoencoderMAE(nn.Module):
  """True MAE: encoder transformer sees only unmasked latents, decoder
  reconstructs kinetics at all masked positions.

  Differs from SmrtAutoencoder (BERT-style in-place input masking) in two
  structural ways:
    - Mask is applied AFTER the CNN, on the T/4 latents — not at the input.
      Stride-2 CNN convs assume contiguous inputs, so dropping pre-CNN
      tokens would break locality. Post-CNN, the latents are already at
      T/4 resolution and dropping is safe.
    - The encoder transformer processes only the kept (~25%) latents. A
      learnable [mask] token is scattered into the dropped slots before the
      decoder runs, mirroring He et al. 2022's asymmetric encoder/decoder.
      A small decoder transformer (default 2 layers) attends across the
      full T/4 sequence to fill in the masked latents, then a transposed-
      conv stack upsamples back to T and predicts kinetics.

  Loss target: kinetics MSE at input positions covered by *masked latents*
  (4 input positions per latent, given the 4x downsample). Returns the
  same (kin_recon, kin_target, mask) tuple as SmrtAutoencoder so
  MaskedReconstructionLoss can be reused without modification.
  """

  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=512,
               mask_ratio=0.75, decoder_n_layers=2):
    super().__init__()
    self.encoder = SmrtEncoderSmallRF(d_model, n_layers, n_head, max_len)
    self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
    nn.init.normal_(self.mask_token, std=0.02)
    self.decoder_blocks = nn.ModuleList([
        TransformerBlock(d_model=d_model, n_head=n_head)
        for _ in range(decoder_n_layers)
    ])
    self.decoder_pe = PositionalEncoding(d_model, max_len=max_len // 4)
    self.decoder_upsample = SmrtDecoder(d_model)
    self.mask_ratio = mask_ratio

  def random_mask(self, z, z_pad):
    """Per-sample random shuffle; keep the first (1 - mask_ratio) fraction
    of non-pad latents. Returns indices for gather/scatter and a per-position
    boolean mask (True = dropped from encoder input)."""
    B, L, _ = z.shape
    keep_count = max(1, int(L * (1 - self.mask_ratio)))
    noise = torch.rand(B, L, device=z.device)
    # Push padding to the back of the shuffle so kept latents are real data.
    noise = noise + z_pad.float() * 2.0
    ids_shuffle = noise.argsort(dim=1)
    ids_keep = ids_shuffle[:, :keep_count]
    ids_restore = ids_shuffle.argsort(dim=1)
    mask_latent = torch.ones(B, L, device=z.device)
    mask_latent.scatter_(1, ids_keep, 0.0)
    return ids_keep, ids_restore, mask_latent.bool(), keep_count

  def forward(self, x):
    # 1. CNN-encode the full input to T/4 latents.
    z, z_pad, _ = self.encoder.get_latents(x)
    B, L, d = z.shape

    # 2. Add full-sequence positional encoding then gather kept latents.
    z = self.encoder.add_pe(z)
    ids_keep, ids_restore, mask_latent, keep_count = self.random_mask(z, z_pad)
    z_kept = torch.gather(z, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
    pad_kept = torch.gather(z_pad, 1, ids_keep)

    # 3. Encoder transformer on kept latents only. ~4x speedup vs full-seq.
    for block in self.encoder.blocks:
      z_kept = block(z_kept, pad_kept)

    # 4. Scatter the kept latents back into a full sequence with mask tokens
    #    at the dropped positions, then add decoder PE.
    n_masked = L - keep_count
    mask_tokens = self.mask_token.expand(B, n_masked, d)
    z_full = torch.cat([z_kept, mask_tokens], dim=1)
    z_full = torch.gather(z_full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, d))
    z_full = self.decoder_pe(z_full)

    # 5. Decoder transformer attends across full T/4 sequence to fill in masks.
    for block in self.decoder_blocks:
      z_full = block(z_full, z_pad)

    # 6. Upsample T/4 -> T and predict kinetics.
    kin_recon = self.decoder_upsample(z_full)

    # 7. Build the input-resolution loss mask: each masked latent covers
    #    4 input positions (4x CNN downsample). Padding positions are excluded
    #    explicitly via x[..., 3] (1.0 = padding).
    T_in = x.shape[1]
    mask_input = mask_latent.repeat_interleave(4, dim=1)[:, :T_in]
    mask_input = mask_input & ~(x[..., 3].bool())

    return kin_recon, x[..., 1:3], mask_input


### SimCLR v1 wrapper
#
# SimCLRSmrt composes the existing SmrtEncoder with a small nonlinear
# projection head and exposes a two-view forward that pairs with NTXent
# from loss.py. The encoder sub-module is shared with DirectClassifier so
# a pretrained SimCLR checkpoint's `.encoder.state_dict()` transfers
# directly into a supervised fine-tune with no key remapping.
#
# Design choices (traceable to the SimCLR v1 paper):
#   - 2-layer MLP projection head with GELU (SimCLR v1 §4.2): Linear
#     → GELU → Linear. Output dim default 128.
#   - Global masked-mean pooling over non-pad latent positions, giving a
#     single [d_model] representation per view. SimCLR pools to a single
#     vector before projection; the encoder's per-position latents go
#     through mean-pool.
#   - forward(view1, view2) runs both views in a single concat'd forward
#     pass to share GPU work and BN-like statistics, then splits the
#     projections back to [B, proj_dim] tensors. Matches SimCLR §2.2 (no
#     memory bank; positives are simply the other branch).
#
# Not yet implemented (explicit v2 deferrals per the plan): deeper
# projection head with fine-tune-from-middle, MoCo momentum encoder +
# memory buffer, distillation.


class MLPProjectionHead(nn.Module):
  """Configurable MLP projection head.

  Sequence: Linear(d_in, d_hidden) → GELU → ... → Linear(d_hidden, d_proj).
  `n_layers` counts fully-connected layers total; n_layers=2 is the SimCLR v1
  default (one hidden layer). `d_hidden` defaults to `d_in` for a standard
  expand-and-project shape.
  """
  def __init__(self, d_in: int, d_proj: int = 128, n_layers: int = 2, d_hidden: Optional[int] = None):
    super().__init__()
    assert n_layers >= 1, f"n_layers must be >= 1, got {n_layers}"
    d_hidden = d_hidden if d_hidden is not None else d_in
    layers = []
    in_dim = d_in
    for _ in range(n_layers - 1):
      layers.append(nn.Linear(in_dim, d_hidden))
      layers.append(nn.GELU())
      in_dim = d_hidden
    layers.append(nn.Linear(in_dim, d_proj))
    self.net = nn.Sequential(*layers)

  def forward(self, x):
    return self.net(x)


def _masked_mean_pool(c: torch.Tensor, z_pad: torch.Tensor) -> torch.Tensor:
  """Mean-pool transformer latents c over non-pad positions.

  c: [B, T, d], z_pad: [B, T] with 1.0 = pad, 0.0 = real (downsampled
  mask from CNN). Returns [B, d]. If a sample has zero non-pad positions
  (should not happen in practice), falls back to a plain mean to avoid
  division by zero.
  """
  active = (z_pad == 0.0).to(c.dtype)            # [B, T]
  denom = active.sum(dim=1, keepdim=True)        # [B, 1]
  denom = torch.clamp(denom, min=1.0)
  pooled = (c * active.unsqueeze(-1)).sum(dim=1) / denom
  return pooled


class SimCLRSmrt(nn.Module):
  """SimCLR v1 contrastive pretraining wrapper over SmrtEncoder.

  Args:
    d_model, n_layers, n_head, max_len: forwarded to SmrtEncoder.
    projection_dim: output dimensionality of the projection head (default 128).
    projection_layers: number of Linear layers in the head (default 2).
    projection_hidden: hidden dim in the head (default d_model).

  The encoder is trained but the projection head is discarded for
  downstream use (per SimCLR §4.2 — the representation h before projection
  transfers better than the projection z). `self.encoder.state_dict()` is
  key-compatible with `DirectClassifier.encoder.state_dict()`, so a
  fine-tune loads without remapping.
  """
  def __init__(
      self,
      d_model: int = 128,
      n_layers: int = 4,
      n_head: int = 4,
      max_len: int = 32,
      projection_dim: int = 128,
      projection_layers: int = 2,
      projection_hidden: Optional[int] = None,
  ):
    super().__init__()
    self.d_model = d_model
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)
    self.projection = MLPProjectionHead(
        d_in=d_model,
        d_proj=projection_dim,
        n_layers=projection_layers,
        d_hidden=projection_hidden,
    )

  def _encode_pool_project(self, x: torch.Tensor) -> torch.Tensor:
    """x: [B, T, C] → z: [B, projection_dim]."""
    z, z_pad, _ = self.encoder.get_latents(x)
    z = self.encoder.add_pe(z)
    c = self.encoder.forward_transformer(z, z_pad)
    h = _masked_mean_pool(c, z_pad)
    return self.projection(h)

  def forward(self, view1: torch.Tensor, view2: torch.Tensor):
    """Returns (z1, z2), each [B, projection_dim].

    Runs both views through the encoder in a single concatenated batch
    so attention/CNN/BN-like ops see a larger effective batch and GPU
    work is amortised. Splits the projections back before returning.
    """
    x = torch.cat([view1, view2], dim=0)
    z = self._encode_pool_project(x)
    B = view1.shape[0]
    return z[:B], z[B:]


### EXPERIMENTAL (ssl_55) — projection head with internal LayerNorm
#
# Sibling of MLPProjectionHead / SimCLRSmrt above. Addresses the
# magnitude-runaway failure observed in ssl_54 at d_model=768, where the
# unbounded MLPProjectionHead output drove F.normalize gradients into
# 1/||z|| damping over ~150k steps and then exploded to non-finite values
# in a single optimiser step, dropping probe accuracy from 0.65 (epoch 1)
# to 0.50 (random) for the rest of training. LN placement mirrors SimCLR
# v1 §4.2's BN placement (Chen et al. 2020). LN rather than BN to avoid
# DDP sync semantics. State-dict-compatible with DirectClassifier on the
# encoder side (only the projection head differs from SimCLRSmrt).


class MLPProjectionHeadLN(nn.Module):
  """Projection head with LayerNorm between Linear and GELU on hidden
  layers, plus a final LayerNorm after the last Linear.

  Sequence for n_layers=2:
    Linear(d_in, d_hidden) → LayerNorm(d_hidden) → GELU
    → Linear(d_hidden, d_proj) → LayerNorm(d_proj)

  The final LN is the load-bearing one for the ssl_54 failure mode. It
  bounds the per-channel scale of the output going into NTXent's
  F.normalize, eliminating the unbounded magnitude drift that drove the
  gradient damping. The hidden-layer LN matches the BN-on-hidden pattern
  in SimCLR v1's projection head.
  """
  def __init__(self, d_in: int, d_proj: int = 128, n_layers: int = 2, d_hidden: Optional[int] = None):
    super().__init__()
    assert n_layers >= 1, f"n_layers must be >= 1, got {n_layers}"
    d_hidden = d_hidden if d_hidden is not None else d_in
    layers = []
    in_dim = d_in
    for _ in range(n_layers - 1):
      layers.append(nn.Linear(in_dim, d_hidden))
      layers.append(nn.LayerNorm(d_hidden))
      layers.append(nn.GELU())
      in_dim = d_hidden
    layers.append(nn.Linear(in_dim, d_proj))
    layers.append(nn.LayerNorm(d_proj))
    self.net = nn.Sequential(*layers)

  def forward(self, x):
    return self.net(x)


class SimCLRSmrtLN(nn.Module):
  """SimCLRSmrt sibling using MLPProjectionHeadLN instead of
  MLPProjectionHead. Constructor signature, forward signature, and the
  SmrtEncoder under the hood are identical to SimCLRSmrt, so a checkpoint
  produced here is encoder-state-dict-compatible with both
  DirectClassifier and SimCLRSmrt for downstream fine-tuning.
  """
  def __init__(
      self,
      d_model: int = 128,
      n_layers: int = 4,
      n_head: int = 4,
      max_len: int = 32,
      projection_dim: int = 128,
      projection_layers: int = 2,
      projection_hidden: Optional[int] = None,
  ):
    super().__init__()
    self.d_model = d_model
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)
    self.projection = MLPProjectionHeadLN(
        d_in=d_model,
        d_proj=projection_dim,
        n_layers=projection_layers,
        d_hidden=projection_hidden,
    )

  def _encode_pool_project(self, x: torch.Tensor) -> torch.Tensor:
    z, z_pad, _ = self.encoder.get_latents(x)
    z = self.encoder.add_pe(z)
    c = self.encoder.forward_transformer(z, z_pad)
    h = _masked_mean_pool(c, z_pad)
    return self.projection(h)

  def forward(self, view1: torch.Tensor, view2: torch.Tensor):
    x = torch.cat([view1, view2], dim=0)
    z = self._encode_pool_project(x)
    B = view1.shape[0]
    return z[:B], z[B:]


### EXPERIMENTAL (ssl_57) — input-masked predictor with LN projection head
#
# Sibling of Smrt2VecInputMask above. Adds the same LN-bounded projection
# head pattern that ssl_55 used to fix the d=768 magnitude-runaway in the
# SimCLR head, applied to the per-position projection that feeds AgInfoNCE.
# The encoder is unchanged, so encoder-only checkpoints stay drop-in
# compatible with DirectClassifier and the existing Smrt2VecInputMask for
# downstream fine-tuning. The original Smrt2VecInputMask is preserved
# unchanged for ssl_21 reproducibility.


class Smrt2VecInputMaskLN(nn.Module):
  """Smrt2VecInputMask sibling whose `project` MLP has LayerNorm both
  between hidden Linear/GELU and immediately before the AgInfoNCE
  `F.normalize`. Bounds the per-channel scale of the projected
  per-position output, eliminating the same unbounded-magnitude pathway
  that ssl_55 fixed for the SimCLR head.

  Forward signature matches Smrt2VecInputMask: returns
  `(c_proj, targets, mask_idx)` for AgInfoNCE consumption.
  """
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096, p_mask=0.05, mask_size=10):
    super().__init__()
    self.d_model = d_model
    self.p_mask = p_mask
    self.mask_size = mask_size
    self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)

    self.project = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
    )

  def apply_input_mask(self, x, p_mask, mask_size):
    """Mask kinetics channels at the input level (before CNN).

    Identical to Smrt2VecInputMask.apply_input_mask: zeros kinetics
    (channels 1, 2) at random contiguous spans, preserves sequence and
    pad channels.
    """
    B, T, C = x.shape
    pad = x[..., 3]

    mask_centers = (torch.rand(B, T, device=x.device) < p_mask) & ~(pad.bool())

    mask_full = F.max_pool1d(
        mask_centers.float().unsqueeze(1),
        kernel_size=mask_size, stride=1,
        padding=mask_size // 2
    ).squeeze(1)[:, :T].bool() & ~(pad.bool())

    x_masked = x.clone()
    x_masked[mask_full, 1] = 0.0
    x_masked[mask_full, 2] = 0.0

    return x_masked, mask_full

  def _downsample_mask(self, mask, target_len):
    """Downsample input-resolution mask to CNN output resolution.
    Conservative: a downsampled position is masked if any of its
    corresponding input positions were masked.
    """
    m = mask.float().unsqueeze(1)
    m = F.max_pool1d(m, kernel_size=2, stride=2)
    m = F.max_pool1d(m, kernel_size=2, stride=2)
    return m.squeeze(1).bool()[:, :target_len]

  def forward(self, x):
    with torch.no_grad():
      _, _, targets = self.encoder.get_latents(x)

    x_masked, input_mask = self.apply_input_mask(x, self.p_mask, self.mask_size)
    z, z_pad, _ = self.encoder.get_latents(x_masked)
    z = self.encoder.add_pe(z)
    c = self.encoder.forward_transformer(z, z_pad)
    c_proj = self.project(c)

    ds_mask = self._downsample_mask(input_mask, z.shape[1])

    return c_proj, targets.detach(), ds_mask


class Smrt2VecInputMaskLNSmallRF(Smrt2VecInputMaskLN):
  """Smrt2VecInputMaskLN sibling using SmrtEncoderSmallRF (CNN r0=27)
  instead of SmrtEncoder (r0=107). Same 4x CNN downsampling and same
  forward signature, so _downsample_mask, the project MLP, AgInfoNCE
  consumption, and the SSL pair-val adapter are all unchanged.

  Motivation: at mask_size=10 in input space, the default RF=107 leaves
  ~97 unmasked context bases per latent's RF, which makes the
  masked-prediction objective largely interpolatable. Reducing RF to 27
  bases makes mask spans cover ~37% of each latent's RF (BERT-style
  ratio), restoring genuine contrastive signal at every masked position.

  Fresh-training-only: state-dict keys are NOT interchangeable with the
  default-RF Smrt2VecInputMaskLN (ResBlock counts differ).
  """
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096,
               p_mask=0.05, mask_size=10):
    nn.Module.__init__(self)
    self.d_model = d_model
    self.p_mask = p_mask
    self.mask_size = mask_size
    self.encoder = SmrtEncoderSmallRF(d_model, n_layers, n_head, max_len)

    self.project = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model),
        nn.LayerNorm(d_model),
    )


### Tissue classification (supervised_52) — 6-channel input layout
#
# Tissue reads are stored with 4 kinetics channels (forward fi/fp + reverse
# ri/rp) plus a sequence channel and a padding mask, for a total of 6
# channels: [seq, fi, fp, ri, rp, mask]. The existing SmrtEncoder is hard-
# wired to the SSL/CpG 4-channel layout [seq, fi, fp, mask] via
# SmrtEmbedding(n_continuous=2) and a get_latents that slices x[..., 1:3].
#
# SmrtEncoderTissue is a fresh-training subclass parameterised on
# n_continuous (default 4 for tissue). It also drops layer_norm_target
# and the SSL-only `targets` return value from get_latents, since the
# supervised path never uses them. State-dict keys are NOT interchangeable
# with SmrtEncoder by design.
#
# TissueClassifier wraps SmrtEncoderTissue with a center-latent
# multiclass head (matches DirectClassifier's pooling convention).


class SmrtEncoderTissue(SmrtEncoder):
  """SmrtEncoder variant for the 6-channel tissue layout.

  Channel layout: [seq, fi, fp, ri, rp, mask] (n_continuous=4 by default).
  Same PE and transformer stack as SmrtEncoder. Differences:
    - SmrtEmbedding constructed with n_continuous=4
    - CNN replaced by CNNTissue (32x downsampling instead of 4x). With
      ctx=2048 the transformer sees T_latent=64 tokens, so mean-pool
      over the output is learnable rather than gradient-starved.
    - get_latents slices x[..., 1:1+n_continuous] for kinetics and
      x[..., -1] for the pad mask
    - layer_norm_target and the SSL-only `targets` return value are
      dropped; this class is streamlined for the supervised tissue task

  State-dict keys are NOT interchangeable with SmrtEncoder (the
  embed.kin_embed Linear has different in_features, the cnn submodule
  has more ResBlocks, and there is no layer_norm_target submodule).
  Tissue checkpoints are not encoder-compatible with SSL/CpG checkpoints
  by design.
  """
  def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=2048,
               dropout_p=0.01, n_continuous=4):
    nn.Module.__init__(self)
    self.d_model = d_model
    self.n_continuous = n_continuous
    self.embed = SmrtEmbedding(d_model, n_continuous=n_continuous)
    self.pe = PositionalEncoding(d_model, max_len=max_len)
    self.cnn = CNNTissue(d_model, max_len=max_len, dropout_p=dropout_p)
    self.blocks = nn.ModuleList([
        TransformerBlock(d_model=d_model, n_head=n_head)
        for _ in range(n_layers)
    ])

  def get_latents(self, x):  # pyright: ignore[reportIncompatibleMethodOverride]
    x_nuc = x[..., 0]
    x_kin = x[..., 1:1 + self.n_continuous]
    x_pad = x[..., -1]
    x = self.embed(x_nuc, x_kin, x_pad)
    z, z_pad = self.cnn(x.permute(0, 2, 1), x_pad)
    z = z.permute(0, 2, 1)
    return z, z_pad

  def forward(self, x):
    z, z_pad = self.get_latents(x)
    z = self.add_pe(z)
    return self.forward_transformer(z, z_pad)


class TissueClassifier(nn.Module):
  """Multiclass tissue classifier over 4-kinetics-channel SMRT reads.

  Encoder output (B, T_latent, d_model) is reduced by a small CNN head
  (two stride-2 Conv1d stages with channel reduction) to (B, 16, T/4),
  then flattened and fed to a small MLP. At ctx=2048 (T_latent=64) the
  flattened head input is 16 * 16 = 256, giving a head an order of
  magnitude smaller than a Linear-from-flattened-transformer-output.

  Pipeline:
    encoder -> (B, T_latent, d_model)
    -> permute to (B, d_model, T_latent) for Conv1d
    -> Conv1d(d_model -> intermediate, k=3, s=2) + GroupNorm + GELU
    -> Conv1d(intermediate -> 16,      k=3, s=2) + GroupNorm + GELU
    -> Flatten -> (B, 16 * T_latent//4)
    -> Linear(flat, 64) + GELU
    -> Linear(64, n_classes)

  Forward returns raw logits; pair with nn.CrossEntropyLoss and long
  targets.
  """
  def __init__(self, d_model, n_layers, n_head, max_len, n_classes=8, n_continuous=4):
    super().__init__()
    self.encoder = SmrtEncoderTissue(d_model, n_layers, n_head, max_len, n_continuous=n_continuous)
    t_latent = int(self.encoder.cnn.output_shapes[0][-1])

    intermediate_c = max(32, d_model // 4)
    target_c = 16
    self.cnn_head = nn.Sequential(
      nn.Conv1d(d_model, intermediate_c, kernel_size=3, stride=2, padding=1),
      nn.GroupNorm(min(intermediate_c // 4, 8), intermediate_c),
      nn.GELU(),
      nn.Conv1d(intermediate_c, target_c, kernel_size=3, stride=2, padding=1),
      nn.GroupNorm(min(target_c // 4, 4), target_c),
      nn.GELU(),
    )

    with torch.no_grad():
      dummy = torch.zeros(1, d_model, t_latent)
      flat_dim = int(self.cnn_head(dummy).flatten(1).shape[-1])

    self.head = nn.Sequential(
      nn.Flatten(),
      nn.Linear(flat_dim, 64),
      nn.GELU(),
      nn.Linear(64, n_classes),
    )

  def forward(self, x):
    c = self.encoder(x)
    c = c.permute(0, 2, 1)
    c = self.cnn_head(c)
    return self.head(c)


# ---- retired 2026-11-19, copied verbatim from the end of smrt_foundation/model.py

# Read-out variants of the supervised_53 fine-tune revamp (scripts/ds_grid_v3.py treatments midlayer,
# decoder_init and recipe_match). Same encoders as above; they differ in where the encoder is read,
# what sits between encoder and head, and head width.


def _encoder_cls(cnn_variant):
    return SmrtEncoderSmallRF if cnn_variant == 'small_rf' else SmrtEncoder


class DirectClassifierMidLayer(nn.Module):
    """Reads the centre latent after transformer block `layer_idx` instead of the last one, through a
    fresh LayerNorm (the stack has no post-block norm, so this keeps the head input on the scale the
    shared head expects). scripts/finetune.py builds this when an arch sets readout_layer; the
    manuscript arms do not."""

    def __init__(self, d_model, n_layers, n_head, max_len, layer_idx, cnn_variant='default'):
        super().__init__()
        self.encoder = _encoder_cls(cnn_variant)(d_model, n_layers, n_head, max_len)
        self.layer_idx = int(layer_idx)
        self.head_ln = nn.LayerNorm(d_model)
        self.head = classifier_head(d_model)

    def forward(self, x):
        c = self.encoder.forward_to_layer(x, self.layer_idx)
        return self.head(self.head_ln(centre_latent(c)))


class DirectClassifierWithDecoder(nn.Module):
    """Keeps the SSL decoder's upsample stack between encoder and head, so the head reads the centre
    position at input resolution. The stack mirrors SmrtDecoder.upsample exactly; the checkpoint's
    decoder.upsample.* weights load after the harness renames the prefix to decoder_upsample.*."""

    def __init__(self, d_model, n_layers, n_head, max_len, cnn_variant='small_rf'):
        super().__init__()
        self.encoder = _encoder_cls(cnn_variant)(d_model, n_layers, n_head, max_len)
        self.decoder_upsample = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
        )
        self.head = classifier_head(d_model)

    def forward(self, x):
        c = self.decoder_upsample(self.encoder(x).permute(0, 2, 1))    # [B, d, T]
        return self.head(centre_latent(c.permute(0, 2, 1)))


class DirectClassifierBigHead(nn.Module):
    """Three-layer head, Linear(d, d) -> GELU -> Linear(d, d/2) -> GELU -> Linear(d/2, 1), paired with the
    supervised_20 recipe (max_lr 3e-3, pct_start 0.1, weight_decay 0.02, 20 epochs, batch 512): the
    control that asks whether head width, not the read-out layer, closes the probe-to-fine-tune gap."""

    def __init__(self, d_model, n_layers, n_head, max_len, cnn_variant='default'):
        super().__init__()
        self.encoder = _encoder_cls(cnn_variant)(d_model, n_layers, n_head, max_len)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        return self.head(centre_latent(self.encoder(x)))
