"""Scoring a classifier: logits, exact ranking metrics, and the one checkpoint format.

Ranking metrics are computed on float64 logits. A float32 sigmoid is exactly 1.0 from logit 16.64, so
ranking by probability ties the most confident rows.
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from smrt_foundation.config import Arch
from smrt_foundation.model import build_classifier, load_encoder
from smrt_foundation.normalization import KineticsNorm

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')    # where a run trains and a checkpoint is scored


def rank_metrics(labels, logits):
    """AUROC and AUPRC of float64 logits; not a number where a logit is not finite."""
    if not np.isfinite(logits).all():
        return {'auroc': float('nan'), 'auprc': float('nan')}
    return {'auroc': float(roc_auc_score(labels, logits)), 'auprc': float(average_precision_score(labels, logits))}


def threshold_metrics(labels, logits):
    """Accuracy at logit 0 and the mean binary cross-entropy."""
    loss = np.maximum(logits, 0) - logits * labels + np.log1p(np.exp(-np.abs(logits)))
    return {'accuracy': float(((logits > 0) == (labels > 0.5)).mean()), 'loss': float(loss.mean())}


@torch.no_grad()
def predict(model, norm, x_raw, batch_size=8192):
    """Float64 logits of `model` on `x_raw`, computed in float32 (bf16 autocast on a GPU). Raw windows
    are normalised by `norm` batch by batch; with norm None the rows are read as they are (windows
    already normalised, or cached features under a head)."""
    model.eval()
    device = next(model.parameters()).device
    logits = []
    for start in range(0, len(x_raw), batch_size):
        x = x_raw[start:start + batch_size]
        if norm is not None:
            x = norm(torch.tensor(np.asarray(x), dtype=torch.float32))    # a copy: the norm works in place
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits.append(model(torch.as_tensor(x).to(device)).squeeze(1).float())
    return torch.cat(logits).double().cpu().numpy()


def score_model(model, norm, x_raw, labels, split_name):
    """The scored row of a model in memory on one set of rows."""
    labels = np.asarray(labels, dtype=np.float64)
    logits = predict(model, norm, x_raw)
    return {'split': split_name, 'n_rows': len(labels), 'n_pos': int(labels.sum()), 'prevalence': float(labels.mean()),
            **rank_metrics(labels, logits), **threshold_metrics(labels, logits)}


def load_checkpoint(path):
    """(model, norm, meta) from a ckpt_<rule>.pt. `state` is the whole classifier, or, where `milestone`
    names a pretraining checkpoint, the head trained on that frozen encoder."""
    meta = torch.load(path, map_location='cpu', weights_only=False)
    state = meta.pop('state')
    model = build_classifier(Arch(**meta['arch']))
    if meta['milestone']:
        load_encoder(model, meta['milestone'])
        model.head.load_state_dict(state)
    else:
        model.load_state_dict(state)
    return model.to(DEVICE).eval(), KineticsNorm.load_stats(meta['norm']), meta


def score(checkpoint_path, x_raw, labels, split_name):
    """The scored row of a saved checkpoint: the rule and step it was saved under, then score_model."""
    model, norm, meta = load_checkpoint(checkpoint_path)
    return {'rule': meta['rule'], 'step': meta['step'], **score_model(model, norm, x_raw, labels, split_name)}
