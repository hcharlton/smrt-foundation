"""AUROC vs model size at a fixed train size.

One chart: x = model size (d_model, log scale), y = best val2 AUROC, one line
per init (random vs ssl_58_best), at --train-size (default 10000, the regime
where the SSL lift is largest). Reads the finetune_example 4-level layout
(init/arch/n<size>/results.csv) by default; --exp-dir also accepts a legacy
5-level grid (recipe/init/arch/n<size>, best recipe per combo). Note that
d128_L4 is 4 layers deep while the other archs are 8, so d_model is a size
proxy, not a parameter count.

Self-contained: plain python + polars + altair, no repo imports. Outputs
(5mc_auroc_vs_model_size_n<train-size>.svg / .png) are written beside this
script; the size suffix keeps cross-sections at different train sizes from
overwriting each other.

  python report/5mc_model_size_scaling/plot.py [--train-size 10000] [--exp-dir DIR]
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

METRIC = 'val_auroc'


def collect_best(exp_dir):
    """Best METRIC row per (init, arch, size) across eval points, and across
    recipes when the 5-level legacy layout nests them."""
    frames = []
    for csv_path in sorted(exp_dir.rglob('results.csv')):
        rel = csv_path.relative_to(exp_dir)
        if len(rel.parts) == 4:            # init/arch/n<size>/results.csv
            init_name, arch, n_size = rel.parts[:3]
        elif len(rel.parts) == 5:          # recipe/init/arch/n<size>/results.csv
            init_name, arch, n_size = rel.parts[1:4]
        else:
            continue
        if not n_size.startswith('n'):
            continue
        try:
            size = int(n_size[1:])
        except ValueError:
            continue
        # Strict=False casts: a run that is still writing may expose a
        # header-only or half-written CSV, which polars would otherwise
        # type as String; unparsable cells become null and are dropped.
        frames.append(
            pl.read_csv(csv_path)
            .select(pl.col(METRIC).cast(pl.Float64, strict=False))
            .filter(pl.col(METRIC).is_not_null())
            .with_columns(
                pl.lit(init_name).alias('init_name'),
                pl.lit(arch).alias('arch'),
                pl.lit(size).alias('size'),
            )
        )
    if not frames:
        sys.exit(f'no per-combo results.csv under {exp_dir}')
    return (
        pl.concat(frames)
        .sort(METRIC, descending=True, nulls_last=True)
        .group_by(['init_name', 'arch', 'size'], maintain_order=True)
        .first()
        .rename({METRIC: 'auroc'})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train-size', type=int, default=10000)
    parser.add_argument('--exp-dir', type=Path, default=PATHS['finetune_example'])
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    df = (
        collect_best(args.exp_dir)
        .filter(pl.col('size') == args.train_size)
        .with_columns(
            pl.col('arch').str.extract(r'^d(\d+)').cast(pl.Int64).alias('d_model')
        )
        .sort('d_model')
    )
    if df.is_empty():
        sys.exit(f'no combos at train_size={args.train_size} under {args.exp_dir}')
    for init, sub in sorted(df.group_by('init_name'), key=lambda kv: kv[0]):
        print(f'{init[0]}: {len(sub)} archs ({", ".join(sub["arch"])})')

    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            alt.X('d_model:Q')
               .scale(type='log')
               .axis(values=sorted(df['d_model'].unique()), labelAngle=-35)
               .title('model size (d_model)'),
            alt.Y('auroc:Q').scale(zero=False).title('AUROC (best val2)'),
            alt.Color('init_name:N').title('init'),
            tooltip=['arch', 'init_name', 'auroc:Q'],
        )
        .properties(
            width=340, height=280,
            title=f'CpG methylation AUROC vs model size, n_train = {args.train_size:,}',
        )
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        out = args.out_dir / f'5mc_auroc_vs_model_size_n{args.train_size}.{ext}'
        chart.save(out)
        print(f'saved {out}')


if __name__ == '__main__':
    main()
