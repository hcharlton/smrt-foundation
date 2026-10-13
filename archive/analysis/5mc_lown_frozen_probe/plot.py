"""Frozen-feature probe at the low-n 5mC finetune subsets.

One hypothesis: the d128_L4 negative transfer at n {1k, 5k} (fteval
2026-08-31: val3 AUROC 0.560/0.643 for the SSL init vs 0.583/0.664 random)
is an optimization failure of the shared finetune recipe, not absent feature
signal. Test: freeze each encoder, fit a logistic head on the EXACT finetune
subsets (LabeledMemmapDataset limit=N, balance=True -> first N/2 per class,
identical rows to the grid runs), score the first VAL_LIMIT balanced val3
rows. If frozen d128-SSL beats both its own unfrozen result and the random
baseline, finetuning destroyed usable features. d768_L8 is the contrast arm
(unfrozen finetuning is expected to help there). In-pipeline confirmation:
scripts/experiments/finetune_lown_frozen (freeze_encoder: true).

Unlike the parquet-only probes this one needs repo imports (torch encoders,
checkpoint IO); it reuses ft_eval's encoder builders so the embedding
(center token, as _train_probe) cannot drift from the reprobe convention.
Outputs (5mc_lown_frozen_probe.svg / .png, stats.json) land beside this
script. CPU, ~10 min.

  python analysis/5mc_lown_frozen_probe/plot.py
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

from scripts.ft_eval import _build_encoder, _load_encoder_from_ckpt, _resolve_cnn_variant  # noqa: E402
from smrt_foundation.dataset import LabeledMemmapDataset  # noqa: E402
from smrt_foundation.normalization import KineticsNorm  # noqa: E402

POS = ROOT / 'data/01_processed/val_sets/cpg_pos_v2.memmap'
NEG = ROOT / 'data/01_processed/val_sets/cpg_neg_v2.memmap'
FTEVAL = ROOT / 'scripts/experiments/finetune_example/inter_ssl_eval.csv'
# auto_best milestones as resolved for the finetune grid (probe_history_val1
# argmax, 2026-08-31); hardcoded so this probe stays pinned to the encoders
# the grid actually used even if a later reprobe moves the argmax.
CKPTS = {
    'd128_L4': ROOT / 'scripts/experiments/ssl_58_autoencoder_grid/size_d128_L4_long/checkpoints/step_2280000.pt',
    'd768_L8': ROOT / 'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt',
}
SIZES = (1000, 5000)
VAL_LIMIT = 20000
SEED = 42


def embed(encoder, ds):
    """Center-token embeddings, mirroring ft_eval._train_probe."""
    dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)
    zs, ys = [], []
    encoder.eval()
    with torch.no_grad():
        for x, y in dl:
            c = encoder(x)
            zs.append(c[:, c.shape[1] // 2, :].float().numpy())
            ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def frozen_probe(arch, init, n_train):
    if init == 'ssl_58_best':
        encoder, norm = _load_encoder_from_ckpt(CKPTS[arch])
    else:
        ckpt = torch.load(CKPTS[arch], map_location='cpu', weights_only=False)
        torch.manual_seed(SEED)
        encoder = _build_encoder(ckpt['config']['smrt2vec'],
                                 _resolve_cnn_variant(ckpt['config']))
        # random init has no stored norm; fit on the train subset as finetune.py does
        fit_ds = LabeledMemmapDataset(POS / 'train', NEG / 'train',
                                      limit=n_train, balance=True)
        norm = KineticsNorm(fit_ds, log_transform=True)
    tr = LabeledMemmapDataset(POS / 'train', NEG / 'train', limit=n_train,
                              norm_fn=norm, balance=True)
    va = LabeledMemmapDataset(POS / 'val3', NEG / 'val3', limit=VAL_LIMIT,
                              norm_fn=norm, balance=True)
    ztr, ytr = embed(encoder, tr)
    zva, yva = embed(encoder, va)
    clf = LogisticRegression(max_iter=2000).fit(ztr, ytr)
    auroc = roc_auc_score(yva, clf.decision_function(zva))
    print(f'{arch} {init:12s} n={n_train:5d}  frozen val3 AUROC {auroc:.4f}', flush=True)
    return auroc


def main():
    rows = []
    for arch in CKPTS:
        for init in ('ssl_58_best', 'random'):
            for n in SIZES:
                rows.append({'arch': arch, 'init_name': init, 'size': n,
                             'encoder': 'frozen', 'auroc': frozen_probe(arch, init, n)})
    ft = (
        pl.read_csv(FTEVAL)
        .filter(pl.col('size').is_in(SIZES) & pl.col('arch').is_in(list(CKPTS)))
        .select('arch', 'init_name', 'size',
                pl.lit('finetuned').alias('encoder'),
                pl.col('test_auroc').alias('auroc'))
    )
    df = pl.concat([pl.DataFrame(rows).select(ft.columns), ft])

    base = alt.Chart(df).encode(
        alt.X('auroc:Q').scale(zero=False).title('val3 AUROC'),
        alt.Y('init_name:N').title(None),
        alt.Color('init_name:N').legend(None),
    )
    dumbbells = base.mark_line(color='gray').encode(
        detail='init_name:N', color=alt.value('#9c9c9c'))
    points = base.mark_point(filled=True, size=90).encode(
        alt.Shape('encoder:N').title('encoder'),
        tooltip=['arch', 'init_name', 'size', 'encoder', 'auroc:Q'],
    )
    chart = (
        alt.layer(dumbbells, points)
        .properties(width=260, height=70)
        .facet(row=alt.Row('size:N').title('train size'),
               column=alt.Column('arch:N').title('architecture'))
        .properties(title=['5mC low-n: frozen-feature probe vs finetuned, on identical subsets',
                           f'probe eval = first {VAL_LIMIT//1000}k balanced val3 rows; finetuned = fteval (1M rows)'])
    )
    for ext in ('svg', 'png'):
        chart.save(OUT_DIR / f'5mc_lown_frozen_probe.{ext}')
        print(f'saved 5mc_lown_frozen_probe.{ext}')
    stats = {'val_limit': VAL_LIMIT, 'seed': SEED,
             'ckpts': {k: str(v.relative_to(ROOT)) for k, v in CKPTS.items()},
             'rows': df.sort(['arch', 'size', 'init_name', 'encoder']).to_dicts()}
    (OUT_DIR / 'stats.json').write_text(json.dumps(stats, indent=2))
    print('saved stats.json')


if __name__ == '__main__':
    main()
