"""AUROC scaling across train sizes: the headline figure.

Best val2 AUROC per (init, arch, train_size) combo, x = train size (log),
y = AUROC, color = init, one facet per architecture. Sources:

  finetune_example     4-level layout init/arch/n<size>/results.csv
                       (scripts/finetune.py runs, drawn as solid lines)
  --s53-overlay        supervised_53 grid, 5-level layout
                       recipe/init/arch/n<size>/results.csv; best recipe per
                       combo, mirroring ft_eval's selection (dashed lines)
  inter_ssl_eval.csv   held-out val3 points (scripts.ft_eval evaluate output),
                       drawn as open diamonds when the file exists

Self-contained: plain python + polars + altair, no repo imports. Outputs
(5mc_auroc_scaling.svg / .png) are written beside this script.

  python analysis/5mc_auroc_scaling/plot.py [--s53-overlay]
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
    's53': ROOT / 'scripts/experiments/supervised_53_finetune_revamp',
    'inter_ssl_eval': ROOT / 'scripts/experiments/finetune_example/inter_ssl_eval.csv',
}

METRIC = 'val_auroc'


def collect_best(exp_dir, source):
    """Best METRIC row per (init, arch, size) across eval points, and across
    recipes when the 5-level legacy layout nests them. Returns None when the
    directory holds no per-combo results.csv."""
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
            .select(
                pl.col('step').cast(pl.Int64, strict=False),
                pl.col(METRIC).cast(pl.Float64, strict=False),
            )
            .filter(pl.col(METRIC).is_not_null())
            .with_columns(
                pl.lit(init_name).alias('init_name'),
                pl.lit(arch).alias('arch'),
                pl.lit(size, dtype=pl.Int64).alias('size'),  # match the csv's Int64 for the val3 concat
            )
        )
    if not frames:
        return None
    return (
        pl.concat(frames)
        .sort(METRIC, descending=True, nulls_last=True)
        .group_by(['init_name', 'arch', 'size'], maintain_order=True)
        .first()
        .rename({METRIC: 'auroc'})
        .with_columns(pl.lit(source).alias('source'))
        .select('init_name', 'arch', 'size', 'auroc', 'source')
    )


def collect_val3(csv_path):
    """inter_ssl_eval.csv rows as val3 points; None when the file is absent."""
    if not csv_path.exists():
        return None
    return (
        pl.read_csv(csv_path)
        .rename({'test_auroc': 'auroc'})
        .with_columns(pl.lit('val3 (fteval)').alias('source'))
        .select('init_name', 'arch', 'size', 'auroc', 'source')
    )


def arch_order(archs):
    """d<dim>_L<layers> names sorted by embedding dim."""
    return sorted(archs, key=lambda a: int(a.split('_')[0].lstrip('d')))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--s53-overlay', action='store_true',
                        help='include the supervised_53 grid (best recipe per combo)')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()

    parts = []
    ft = collect_best(PATHS['finetune_example'], 'finetune_example (val2 best)')
    if ft is not None:
        parts.append(ft)
    else:
        print(f'note: no per-combo results.csv under {PATHS["finetune_example"]}')
    if args.s53_overlay:
        s53 = collect_best(PATHS['s53'], 's53 (val2 best)')
        if s53 is not None:
            parts.append(s53)
        else:
            print(f'note: no per-combo results.csv under {PATHS["s53"]}')
    val3 = collect_val3(PATHS['inter_ssl_eval'])
    if val3 is not None:
        parts.append(val3)
    else:
        print(f'note: {PATHS["inter_ssl_eval"]} absent, no val3 points')

    if not parts:
        sys.exit('nothing to plot: no results found in any source')
    df = pl.concat(parts)
    for src, sub in sorted(df.group_by('source'), key=lambda kv: kv[0]):
        print(f'{src[0]}: {len(sub)} combos')

    line_sources = [s for s in df['source'].unique() if 'val2' in s]
    # Explicit ticks at the observed sizes: the five-size ladder crowds the
    # auto log ticks at facet width 210 (idiom from analysis/m6a_pilot_vs_floor).
    sizes = sorted(df['size'].unique())
    base = alt.Chart(df).encode(
        alt.X('size:Q').scale(type='log')
           .axis(values=sizes, format='~s', labelAngle=-35)
           .title('labelled training examples'),
        alt.Y('auroc:Q').scale(zero=False).title('AUROC'),
        alt.Color('init_name:N').title('init'),
    )
    lines = base.transform_filter(
        alt.FieldOneOfPredicate(field='source', oneOf=line_sources)
    ).mark_line().encode(alt.StrokeDash('source:N').legend(None))
    points = base.mark_point(filled=True, size=60).encode(
        alt.Shape('source:N').title('source'),
        tooltip=['init_name', 'arch', 'size', 'auroc:Q', 'source'],
    )
    chart = (
        alt.layer(lines, points)
        .properties(width=210, height=230)
        .facet(column=alt.Column('arch:N', sort=arch_order(df['arch'].unique()),
                                 title='architecture'))
        .properties(title='CpG methylation AUROC vs labelled data size')
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        out = args.out_dir / f'5mc_auroc_scaling.{ext}'
        chart.save(out)
        print(f'saved {out}')


if __name__ == '__main__':
    main()
