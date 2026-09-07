"""Model-confidence histograms: pre-sigmoid logit distributions by class.

Reads the preds_train.parquet / preds_val3.parquet dumps that the gwf pred_*
targets (scripts/predict.py) leave in each finetune_example run dir. One
output file per train size; per architecture a facet grid of init x split,
binned step-area of logits colored by true class. A well-calibrated confident
model separates the two classes into distinct lobes; the train vs val3 pair
shows how much of that separation is memorization.

Self-contained: plain python + polars + altair, no repo imports. Feature list
columns are never read (scan + select keeps IO to the small columns). Facet
cells are downsampled to at most MAX_ROWS_PER_FACET rows, seeded.

  python analysis/5mc_confidence_histogram/plot.py [--exp-dir DIR] [--out-dir DIR]
"""

import argparse
import sys
from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

PATHS = {
    'finetune_example': ROOT / 'scripts/experiments/finetune_example',
}

MAX_ROWS_PER_FACET = 100_000
SEED = 42
COLS = ['split', 'label', 'logit', 'arch_name', 'init_name', 'train_size']
CLASS_COLORS = {'methylated': '#e45756', 'unmethylated': '#4c78a8'}


def load_preds(exp_dir):
    """Lazy-scan every preds_*.parquet under the run dirs, small columns only."""
    files = sorted(exp_dir.glob('*/*/n*/preds_*.parquet'))
    if not files:
        sys.exit(f'no preds_*.parquet under {exp_dir}; run the pred_* gwf targets '
                 f'(or point --exp-dir at a directory with run dumps)')
    print(f'{len(files)} parquet files under {exp_dir}')
    df = pl.concat([pl.scan_parquet(f).select(COLS) for f in files]).collect()
    facet = ['arch_name', 'init_name', 'train_size', 'split']
    df = df.filter(
        pl.int_range(pl.len()).shuffle(seed=SEED).over(facet) < MAX_ROWS_PER_FACET
    )
    return df.with_columns(
        pl.when(pl.col('label') == 1)
        .then(pl.lit('methylated'))
        .otherwise(pl.lit('unmethylated'))
        .alias('class')
    )


def arch_chart(sub, arch):
    """One architecture's init x split facet grid of logit histograms."""
    return (
        alt.Chart(sub)
        .mark_area(opacity=0.5, interpolate='step')
        .encode(
            alt.X('logit:Q').bin(maxbins=60).title('logit (pre-sigmoid)'),
            alt.Y('count():Q').stack(None).title('windows'),
            alt.Color('class:N', scale=alt.Scale(
                domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))),
        )
        .properties(width=260, height=150)
        .facet(
            row=alt.Row('init_name:N', title='init'),
            column=alt.Column('split:N', sort=['train', 'val3'], title='split'),
        )
        .resolve_scale(y='independent')
        .properties(title=arch)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--exp-dir', type=Path, default=PATHS['finetune_example'])
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    df = load_preds(args.exp_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    archs = sorted(df['arch_name'].unique(),
                   key=lambda a: int(a.split('_')[0].lstrip('d')))
    for size in sorted(df['train_size'].unique()):
        sub = df.filter(pl.col('train_size') == size)
        blocks = [arch_chart(sub.filter(pl.col('arch_name') == a), a)
                  for a in archs if not sub.filter(pl.col('arch_name') == a).is_empty()]
        chart = alt.vconcat(*blocks).properties(
            title=f'logit distributions by class, n_train = {size:,}')
        for ext in ('html', 'png'):
            out = args.out_dir / f'logits_n{size}.{ext}'
            chart.save(out)
            print(f'saved {out}')


if __name__ == '__main__':
    main()
