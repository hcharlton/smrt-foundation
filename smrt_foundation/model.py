"""Encoder, pretraining and classification models for SMRT kinetics windows.

Input layout per position: [nucleotide token, IPD, pulse width, padding flag], flag 1.0 = padding.
Stack: SmrtEmbedding -> CNN stem (4x downsampling, the padding mask carried along) -> sinusoidal
positions -> pre-LN bidirectional transformer blocks. Three families share it:

    SmrtAutoencoder, SmrtAutoencoderSmallRF     masked kinetics reconstruction (pretraining; ssl_58 is SmallRF)
    DirectClassifier, DirectClassifierSmallRF   one logit from the centre latent (fine-tuning and from scratch;
                                                scripts/finetune.py builds the SmallRF class, or
                                                DirectClassifierMidLayer when an arch sets readout_layer)
    DirectClassifierMidLayer, DirectClassifierWithDecoder, DirectClassifierBigHead
                                                read-out variants of supervised_53 (scripts/ds_grid_v3.py)

State-dict keys are the attribute names below; an ssl_58 encoder checkpoint loads into any class whose
encoder is a SmrtEncoderSmallRF. Retired families: archive/smrt_foundation/model_retired.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encodings (Vaswani et al. 2017), added to the stem latents."""

    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MLP(nn.Module):
    """Feed-forward half of a transformer block: expand by 4, GELU, project back."""

    def __init__(self, d_model, expansion=4):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_model * expansion)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(d_model * expansion, d_model)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class SmrtEmbedding(nn.Module):
    """Hybrid embedding: a token table for the nucleotide (A, C, G, T, N = 0 to 4, stored as floats
    and cast back to int) and a linear map for the kinetics, concatenated and LayerNormed.

    `is_padding` is accepted and not used. A padded position is stored as token 0 with zero
    kinetics, so it embeds like an A with mean kinetics and is hidden only as an attention key
    (the defect "padding invisible as an input" in the audit record).
    """

    def __init__(self, d_model, n_nucleotides=5, n_continuous=2):
        super().__init__()
        self.nuc_embed = nn.Embedding(n_nucleotides, d_model // 2)
        self.kin_embed = nn.Linear(n_continuous, d_model // 2)
        self.layernorm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, x_nuc, x_kin, is_padding):
        # The sqrt(d) scale is cancelled by the LayerNorm below up to its eps. It stays because
        # removing it would move every output of the trained encoders at the eps level.
        scale = math.sqrt(self.d_model)
        seq_emb = self.nuc_embed(x_nuc.int()) * scale
        kin_emb = self.kin_embed(x_kin) * scale
        return self.layernorm(torch.cat((seq_emb, kin_emb), dim=-1))


class BidirectionalSelfAttention(nn.Module):
    """Multi-head self-attention with one fused QKV projection and no causal mask.

    The padding mask arrives in the data convention (1 = pad, 0 = real), downsampled by the stem,
    and is inverted into the boolean "may attend" mask that scaled_dot_product_attention expects,
    broadcast over heads and queries. Attention dropout is 0.05 in training mode.
    """

    def __init__(self, d_model, n_head=4):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, x_pad):
        B, T, C = x.size()
        qkv = self.c_attn(x).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)              # each [B, n_head, T, head_dim]
        attn_mask = ~x_pad.bool().view(B, 1, 1, T)         # True = may attend
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.05 if self.training else 0.0, is_causal=False)
        output = output.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(output)


class TransformerBlock(nn.Module):
    """Pre-LN block: x + Attn(LN(x)), then x + MLP(LN(x)), unscaled residuals. LayerNorm takes no
    padding mask, so padded positions are normalised like real ones."""

    def __init__(self, d_model, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x, x_pad):
        x = x + self.attn(self.ln1(x), x_pad)
        x = x + self.mlp(self.ln2(x))
        return x


class ResBlock(nn.Module):
    """Pre-activation residual 1-D convolution block: GN -> ReLU -> conv -> GN -> ReLU -> conv, plus an
    identity shortcut, or a strided 1x1 projection when the shape changes. The padding mask is
    pooled alongside the data: a downsampled position is real if any position under the kernel was.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.padding = (kernel_size - 1) // 2
        self.kernel_size = kernel_size
        self.gn1 = nn.GroupNorm(num_groups=min(in_channels // 4, 32), num_channels=in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                               padding=self.padding, bias=False)
        self.gn2 = nn.GroupNorm(num_groups=min(out_channels // 4, 32), num_channels=out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1,
                               padding=self.padding, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False))
        else:
            self.residual = nn.Sequential()

    def _resize_mask(self, mask):
        # 1 = pad. Pool the real-data indicator with the block's kernel, stride and padding.
        return 1 - F.max_pool1d(1 - mask.float(), kernel_size=self.kernel_size,
                                stride=self.stride, padding=self.padding)

    def forward(self, x, mask):
        out = self.relu(self.gn1(x))
        out = self.conv1(out)
        out = self.relu(self.gn2(out))
        out = self.conv2(out)
        out += self.residual(x)
        return out, self._resize_mask(mask)


class CNN(nn.Module):
    """Default stem: eleven ResBlocks, two of them stride 2, so 4x downsampling and a receptive field
    of 107 bases (`r0`). The padding mask is downsampled alongside the data."""

    def __init__(self, d_model, max_len, dropout_p):
        super().__init__()
        self.max_len = max_len
        self.in_channels = d_model
        self.extractor = nn.ModuleList([
            ResBlock(d_model, d_model, kernel_size=7),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3, stride=2),    # T -> T/2
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3, stride=2),    # T/2 -> T/4
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
        ])
        self.dropout = nn.Dropout(p=dropout_p)
        # Dummy forward at construction. Nothing live reads output_shapes, but its torch.randn draw
        # precedes the transformer blocks' initialisation, so removing it would change every seeded
        # from-scratch initialisation recorded so far.
        self.output_shapes = self._get_output_shape()
        self.r0 = self._compute_r0()

    def _compute_r0(self):
        """Receptive field of one output position, in input positions."""
        cum_rf, cum_stride = 1, 1
        for block in self.extractor:
            cum_rf += (block.kernel_size - 1) * cum_stride
            cum_stride *= block.stride                    # only conv1 of a block can stride
            cum_rf += (block.kernel_size - 1) * cum_stride
        return cum_rf

    def forward(self, x, mask):
        for block in self.extractor:
            x, mask = block(x, mask)
        return self.dropout(x), mask

    def _get_output_shape(self):
        """Shapes of the data and mask outputs for an input of max_len positions."""
        dummy_x = torch.randn(1, self.in_channels, self.max_len)
        dummy_mask = torch.randn(1, self.max_len)
        output, mask = self.forward(dummy_x, dummy_mask)
        return output.shape, mask.shape


class SmrtEncoder(nn.Module):
    """Embedding -> CNN stem -> positions -> transformer blocks. Input x is [B, T, 4] (token, IPD, PW,
    padding flag); output is [B, T/4, d_model]."""

    def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=4096, dropout_p=0.01):
        super().__init__()
        self.d_model = d_model
        self.embed = SmrtEmbedding(d_model)
        self.pe = PositionalEncoding(d_model, max_len=max_len)
        self.cnn = CNN(d_model, max_len=max_len, dropout_p=dropout_p)
        self.layer_norm_target = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layers)])

    def get_latents(self, x):
        """Embedding and stem only. Returns the stem latents z [B, T/4, d] (no positions yet), the
        downsampled padding mask z_pad [B, T/4] and LayerNorm(z). The third output was the prediction
        target of the retired contrastive family; nothing live reads it, and the LayerNorm stays
        because its weights are keys in every ssl_58 checkpoint (the ssl_58 trainer sets
        find_unused_parameters=True for it)."""
        x_nuc, x_kin, x_pad = x[..., 0], x[..., 1:3], x[..., 3]
        x = self.embed(x_nuc, x_kin, x_pad)
        z, z_pad = self.cnn(x.permute(0, 2, 1), x_pad)    # the stem works in [B, C, T]
        z = z.permute(0, 2, 1)
        targets = self.layer_norm_target(z.clone())
        return z, z_pad, targets

    def add_pe(self, z):
        return self.pe(z)

    def forward_transformer(self, z, z_pad, layer_idx=-1):
        """Transformer blocks up to and including `layer_idx` (0-indexed; -1, or any index past the
        last block, runs them all)."""
        last = layer_idx if layer_idx >= 0 else len(self.blocks) - 1
        for block in self.blocks[:last + 1]:
            z = block(z, z_pad)
        return z

    def forward_to_layer(self, x, layer_idx):
        """Encoder output after transformer block `layer_idx`: the mid-layer read-out."""
        z, z_pad, _ = self.get_latents(x)
        return self.forward_transformer(self.add_pe(z), z_pad, layer_idx)

    def forward(self, x):
        return self.forward_to_layer(x, -1)


class SmrtDecoder(nn.Module):
    """Two transposed convolutions take the T/4 latents back to T positions; a linear layer predicts
    the two kinetics channels there."""

    def __init__(self, d_model):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
        )
        self.head = nn.Linear(d_model, 2)

    def forward(self, z):
        z = self.upsample(z.permute(0, 2, 1))              # [B, d_model, T]
        return self.head(z.permute(0, 2, 1))               # [B, T, 2]


class SmrtAutoencoder(nn.Module):
    """Masked autoencoder: zero the kinetics on random spans of the input, encode, upsample back to
    input resolution and predict the kinetics. Returns (prediction [B, T, 2], target kinetics
    [B, T, 2], span mask [B, T]) for MaskedReconstructionLoss."""

    def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=128, p_mask=0.15, mask_size=10):
        super().__init__()
        self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)
        self.decoder = SmrtDecoder(d_model)
        self.p_mask = p_mask
        self.mask_size = mask_size

    def apply_input_mask(self, x, p_mask, mask_size):
        """Draw span centres with probability p_mask per real position, dilate each to mask_size
        positions and zero channels 1 and 2 (IPD, PW) there. Tokens, the padding flag and padded
        positions are untouched. Returns the masked copy and the boolean span mask [B, T]."""
        B, T, _ = x.shape
        pad = x[..., 3].bool()
        mask_centers = (torch.rand(B, T, device=x.device) < p_mask) & ~pad
        mask_full = F.max_pool1d(mask_centers.float().unsqueeze(1), kernel_size=mask_size, stride=1,
                                 padding=mask_size // 2).squeeze(1)[:, :T].bool() & ~pad
        x_masked = x.clone()
        x_masked[mask_full, 1] = 0.0
        x_masked[mask_full, 2] = 0.0
        return x_masked, mask_full

    def forward(self, x):
        x_masked, mask = self.apply_input_mask(x, self.p_mask, self.mask_size)
        c = self.encoder(x_masked)                         # [B, T/4, d_model]
        return self.decoder(c), x[..., 1:3], mask


def classifier_head(d_model):
    """The shallow readout shared by the classifiers: Linear(d, d/2) -> GELU -> Linear(d/2, 1). It is
    the same nn.Sequential as before, so the state-dict keys stay head.0.* and head.2.*."""
    return nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))


def centre_latent(c):
    """The one latent the classifiers read: the modified base sits at the window centre, and this is
    the latent whose receptive field is centred on it."""
    return c[:, c.shape[1] // 2, :]


class DirectClassifier(nn.Module):
    """One logit from the centre latent of the default-stem encoder."""

    def __init__(self, d_model, n_layers, n_head, max_len):
        super().__init__()
        self.encoder = SmrtEncoder(d_model, n_layers, n_head, max_len)
        self.head = classifier_head(d_model)

    def forward(self, x):
        return self.head(centre_latent(self.encoder(x)))


# Small-receptive-field variants. The default stem's receptive field (107 bases) exceeds the 32-base
# CpG window, so every latent is a function of the whole input and a masked position is always inside
# the context that predicts it. CNNSmallRF rebuilds the stem with four ResBlocks (receptive field 27)
# and the same 4x downsampling, so latent counts, the decoder and the heads are unchanged. Each
# variant skips its parent's __init__ (nn.Module.__init__) and rebuilds the same attributes around the
# small stem; state dicts are not interchangeable with the default-stem classes because the ResBlock
# counts differ.


class CNNSmallRF(CNN):
    """Four ResBlocks (k=3, k=3, k=3 stride 2, k=3 stride 2), receptive field 27, 4x downsampling.
    forward, _compute_r0 and _get_output_shape are inherited."""

    def __init__(self, d_model, max_len, dropout_p):
        nn.Module.__init__(self)
        self.max_len = max_len
        self.in_channels = d_model
        self.extractor = nn.ModuleList([
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3),
            ResBlock(d_model, d_model, kernel_size=3, stride=2),    # T -> T/2
            ResBlock(d_model, d_model, kernel_size=3, stride=2),    # T/2 -> T/4
        ])
        self.dropout = nn.Dropout(p=dropout_p)
        self.output_shapes = self._get_output_shape()     # see CNN on why this stays
        self.r0 = self._compute_r0()


class SmrtEncoderSmallRF(SmrtEncoder):
    """SmrtEncoder with CNNSmallRF as the stem; everything else is inherited."""

    def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=32, dropout_p=0.01):
        nn.Module.__init__(self)
        self.d_model = d_model
        self.embed = SmrtEmbedding(d_model)
        self.pe = PositionalEncoding(d_model, max_len=max_len)
        self.cnn = CNNSmallRF(d_model, max_len=max_len, dropout_p=dropout_p)
        self.layer_norm_target = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layers)])


class SmrtAutoencoderSmallRF(SmrtAutoencoder):
    """SmrtAutoencoder over SmrtEncoderSmallRF: the ssl_58 pretraining model. Masking, decoder and
    forward are inherited."""

    def __init__(self, d_model=128, n_layers=4, n_head=4, max_len=32, p_mask=0.15, mask_size=10):
        nn.Module.__init__(self)
        self.encoder = SmrtEncoderSmallRF(d_model, n_layers, n_head, max_len)
        self.decoder = SmrtDecoder(d_model)
        self.p_mask = p_mask
        self.mask_size = mask_size


class DirectClassifierSmallRF(nn.Module):
    """The manuscript's classifier: SmrtEncoderSmallRF under the shared head. Every encoder key except
    encoder.cnn.* matches DirectClassifier at equal d_model, n_layers and n_head, and an ssl_58
    encoder checkpoint loads directly (scripts/finetune.py load_encoder)."""

    def __init__(self, d_model, n_layers, n_head, max_len):
        super().__init__()
        self.encoder = SmrtEncoderSmallRF(d_model, n_layers, n_head, max_len)
        self.head = classifier_head(d_model)

    def forward(self, x):
        return self.head(centre_latent(self.encoder(x)))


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
