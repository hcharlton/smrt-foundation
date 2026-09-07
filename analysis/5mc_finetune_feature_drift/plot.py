"""Does finetuning improve or damage the SSL features? Pre vs post probe.

One hypothesis: the d128 low-n failure is feature DAMAGE during the few
effective steps of joint training - the finetuned encoder's frozen-feature
probe should land below the pretrained encoder's on the same rows, while
larger archs and larger n should improve. For every ssl combo at
n {1000, 10000}: fit a logistic head on the exact finetune subset using
(a) the pretrained auto_best encoder and (b) the encoder inside the combo's
best_ckpt.pt, identical norm (the ckpt's) and rows; score the first 20k
balanced val3 rows. stats.json also records the encoder's relative weight
drift (Frobenius, pe buffer excluded) - the scramble is functional, not
bulk weight motion. Repo imports by necessity (torch encoders); center-token
embedding matches ft_eval._train_probe. CPU, ~20 min.

Outputs (5mc_finetune_feature_drift.svg / .png, stats.json) land beside
this script.

  python analysis/5mc_finetune_feature_drift/plot.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.utils.load_classifier import load_classifier_ckpt  # noqa: E402
from smrt_foundation.dataset import LabeledMemmapDataset  # noqa: E402

POS = ROOT / 'data/01_processed/val_sets/cpg_pos_v2.memmap'
NEG = ROOT / 'data/01_processed/val_sets/cpg_neg_v2.memmap'
EXP = ROOT / 'scripts/experiments/finetune_example'
SSL = ROOT / 'scripts/experiments/ssl_58_autoencoder_grid'
# auto_best milestones as resolved for the grid (probe_history argmax, 2026-08-31)
SSL_CKPT = {
    'd128_L4': SSL / 'size_d128_L4_long/checkpoints/step_2280000.pt',
    'd256_L8': SSL / 'size_d256_L8_long/checkpoints/step_140000.pt',
    'd512_L8': SSL / 'size_d512_L8_long/checkpoints/step_3360000.pt',
    'd768_L8': SSL / 'size_d768_L8_long/checkpoints/step_3520000.pt',
}
SIZES = (1000, 10000)
VAL_LIMIT = 20000


def embed(encoder, ds):
    dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)
    zs, ys = [], []
    encoder.eval()
    with torch.no_grad():
        for x, y in dl:
            c = encoder(x)
            zs.append(c[:, c.shape[1] // 2, :].float().numpy())
            ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def probe_auroc(encoder, norm, n_train):
    tr = LabeledMemmapDataset(POS / 'train', NEG / 'train', limit=n_train,
                              norm_fn=norm, balance=True)
    va = LabeledMemmapDataset(POS / 'val3', NEG / 'val3', limit=VAL_LIMIT,
                              norm_fn=norm, balance=True)
    ztr, ytr = embed(encoder, tr)
    zva, yva = embed(encoder, va)
    clf = LogisticRegression(max_iter=2000).fit(ztr, ytr)
    return roc_auc_score(yva, clf.decision_function(zva))


def rel_drift(ssl_sd, ft_sd):
    num = den = 0.0
    for k, w0 in ssl_sd.items():
        if k not in ft_sd or k == 'pe.pe' or not torch.is_floating_point(w0):
            continue
        num += (ft_sd[k].float() - w0.float()).norm().item() ** 2
        den += w0.float().norm().item() ** 2
    return (num / max(den, 1e-12)) ** 0.5


rows = []
for arch, ssl_path in SSL_CKPT.items():
    ssl_sd = torch.load(ssl_path, map_location='cpu',
                        weights_only=False)['encoder_state_dict']
    for n in SIZES:
        ckpt_path = EXP / f'ssl_58_best/{arch}/n{n}/best_ckpt.pt'
        model, norm, meta = load_classifier_ckpt(ckpt_path)
        post = probe_auroc(model.encoder, norm, n)
        pre_model, _, _ = load_classifier_ckpt(ckpt_path)
        sd = {k: v for k, v in ssl_sd.items()
              if not (k == 'pe.pe' and v.shape != pre_model.encoder.pe.pe.shape)}
        pre_model.encoder.load_state_dict(sd, strict=False)
        pre = probe_auroc(pre_model.encoder, norm, n)
        drift = rel_drift(ssl_sd, model.encoder.state_dict())
        rows.append({'arch': arch, 'n': n, 'pre': pre, 'post': post,
                     'drift': drift, 'best_step': meta['step']})
        print(f'{arch} n={n}: pre {pre:.4f} -> post {post:.4f} '
              f'(drift {drift:.4f}, best step {meta["step"]})', flush=True)

df = pl.DataFrame(rows)
long = df.unpivot(index=['arch', 'n'], on=['pre', 'post'],
                  variable_name='encoder', value_name='auroc')
order = sorted(SSL_CKPT, key=lambda a: int(a.split('_')[0].lstrip('d')))
base = alt.Chart(long).encode(
    alt.X('auroc:Q').scale(zero=False).title('frozen-probe val3 AUROC'),
    alt.Y('arch:N', sort=order).title(None),
)
bells = base.mark_line(color='#9c9c9c').encode(detail='arch:N')
points = base.mark_point(filled=True, size=110).encode(
    alt.Color('encoder:N', sort=['pre', 'post'])
       .scale(domain=['pre', 'post'], range=['#9c9c9c', '#e45756'])
       .title('encoder'),
    tooltip=['arch', 'n', 'encoder', 'auroc:Q'],
)
chart = (
    alt.layer(bells, points)
    .properties(width=280, height=120)
    .facet(column=alt.Column('n:N').title('train size'))
    .properties(title='SSL features before vs after finetuning, identical subsets')
)
for ext in ('svg', 'png'):
    chart.save(OUT_DIR / f'5mc_finetune_feature_drift.{ext}')
    print(f'saved 5mc_finetune_feature_drift.{ext}')
stats = {'val_limit': VAL_LIMIT,
         'ssl_ckpts': {k: str(v.relative_to(ROOT)) for k, v in SSL_CKPT.items()},
         'rows': df.sort(['n', 'arch']).to_dicts()}
(OUT_DIR / 'stats.json').write_text(json.dumps(stats, indent=2))
print('saved stats.json')
