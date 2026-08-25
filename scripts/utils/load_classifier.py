"""Load a fine-tuned CpG classifier checkpoint, either generation.

Two checkpoint formats exist:

    'arch' key       scripts/finetune.py (current). The arch dict feeds
                     finetune.build_model directly.
    'arch_cfg' key   scripts/ds_grid_v3.py (legacy supervised_53/54). The
                     builder lives in ds_grid_v3, imported lazily so current
                     callers never pay for the 900-line legacy trainer.

Both formats bundle the training KineticsNorm stats via norm_fn.save_stats(),
so inference reproduces the exact normalisation the model was trained with.
`load_norm` also tolerates the pre-2026-04 unprefixed 'means'/'stds' layout
found in old ssl_58 milestones (moved here from ft_eval).
"""

from __future__ import annotations

import torch

from smrt_foundation.normalization import KineticsNorm


def load_norm(ckpt: dict) -> KineticsNorm:
    """Restore KineticsNorm; tolerate older unprefixed key formats."""
    try:
        return KineticsNorm.load_stats(ckpt)
    except AssertionError:
        # Pre-2026-04 ssl_58 format used unprefixed 'means' / 'stds'.
        return KineticsNorm.from_stats(ckpt['means'], ckpt['stds'])


def load_classifier_ckpt(path) -> tuple[torch.nn.Module, KineticsNorm, dict]:
    """Rebuild (model, norm, meta) from a best_ckpt.pt of either generation.

    `meta` is the checkpoint dict minus the two state dicts: config, arch or
    arch_cfg, step, and (finetune.py only) arch_name / init_name / train_size /
    select_metric. Callers should .get() the finetune-only keys; legacy
    checkpoints do not carry them.
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if 'arch' in ckpt:
        from scripts.finetune import build_model
        model = build_model(ckpt['arch'])
    elif 'arch_cfg' in ckpt:
        from scripts.ds_grid_v3 import _build_model
        model = _build_model(ckpt['arch_cfg'])
    else:
        raise KeyError(
            f"{path}: neither 'arch' (finetune.py) nor 'arch_cfg' (ds_grid_v3) "
            f"in checkpoint keys {sorted(ckpt)}"
        )
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    norm = load_norm(ckpt)
    meta = {k: v for k, v in ckpt.items()
            if k not in ('model_state_dict', 'encoder_state_dict')}
    return model, norm, meta
