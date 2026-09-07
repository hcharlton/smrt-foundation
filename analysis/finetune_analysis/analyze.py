"""
Fine-tune sweep analysis (supervised_53 + supervised_54).

Reads the per-treatment merged results.csv files and reproduces the tables the
experiment log / negative results cite: best-val per combo (the fine-tune
ArgMax), SSL-init lift over random, the late-training overfit gap, and the
lpft_lldr collapse. The experiment log was `[pending]` for all of these; this
script is the source of the numbers written back into it.

Run:
    .venv/bin/python analysis/finetune_analysis/analyze.py

Writes results/*.csv (and figures/*.html if altair is available). Everything is
computed from the CSVs already on disk -- no GPU, no model loading.

Reading caveat baked into the interpretation (see docs/negative_results.md): v3
built its optimizer AFTER torch.compile, whose named_parameters() prefixes
`_orig_mod.`. So name-based param grouping matched nothing. Consequences visible
below: lpft_lldr trained zero parameters (0.50 everywhere), and the s54
'decoupled LR' never split head from encoder (it ran at a single uniform LR).
"""
import os

import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')

# (label -> merged results.csv). Each s53 file is one treatment; each s54 file is
# one LR/recipe cell (all treatment=midlayer, layer_idx=3, d768 only).
SOURCES = {
    's53/midlayer':     'scripts/experiments/supervised_53_finetune_revamp/midlayer/results.csv',
    's53/lpft_lldr':    'scripts/experiments/supervised_53_finetune_revamp/lpft_lldr/results.csv',
    's53/decoder_init': 'scripts/experiments/supervised_53_finetune_revamp/decoder_init/results.csv',
    's53/recipe_match': 'scripts/experiments/supervised_53_finetune_revamp/recipe_match/results.csv',
    's54a/current_lr':  'scripts/experiments/supervised_54_d768_lr_recipe/phase_a_lr_ablation/current_lr/results.csv',
    's54a/sane_lr':     'scripts/experiments/supervised_54_d768_lr_recipe/phase_a_lr_ablation/sane_lr/results.csv',
    's54b/current_lr':  'scripts/experiments/supervised_54_d768_lr_recipe/phase_b_recipe_ablation/current_lr/results.csv',
    's54b/sane_lr':     'scripts/experiments/supervised_54_d768_lr_recipe/phase_b_recipe_ablation/sane_lr/results.csv',
}

KEEP = ['arch_name', 'init_name', 'train_size', 'val_loss', 'val_auroc', 'val_accuracy']


def load_all():
    frames = []
    for label, rel in SOURCES.items():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print(f"  WARN missing {rel}")
            continue
        df = pl.read_csv(path).select(KEEP).with_columns(pl.lit(label).alias('exp'))
        frames.append(df)
    return pl.concat(frames, how='diagonal')


def best_per_combo(d):
    """Fine-tune ArgMax: best val across the eval schedule per (exp, arch, init, size),
    plus the final-eval accuracy and the best-minus-final overfit gap."""
    return (
        d.group_by(['exp', 'arch_name', 'init_name', 'train_size'])
        .agg([
            pl.col('val_accuracy').max().alias('best_acc'),
            pl.col('val_auroc').max().alias('best_auroc'),
            pl.col('val_accuracy').last().alias('final_acc'),
        ])
        .with_columns((pl.col('best_acc') - pl.col('final_acc')).alias('overfit_gap'))
        .sort(['exp', 'arch_name', 'init_name', 'train_size'])
    )


def ssl_lift(best, exp='s53/midlayer'):
    """ssl_58_best minus random, best AUROC, for one treatment's full grid."""
    return (
        best.filter(pl.col('exp') == exp)
        .pivot(values='best_auroc', index=['arch_name', 'train_size'], on='init_name')
        .with_columns((pl.col('ssl_58_best') - pl.col('random')).alias('ssl_lift_auroc'))
        .sort(['arch_name', 'train_size'])
    )


def d768_across_treatments(best):
    """Every treatment/recipe at d768 / ssl_58_best, sorted by best_acc within size.
    LP anchor for d768 ~ 0.71 (ssl_58 probe)."""
    return (
        best.filter((pl.col('arch_name') == 'd768_L8') & (pl.col('init_name') == 'ssl_58_best'))
        .select(['train_size', 'exp', 'best_acc', 'best_auroc', 'final_acc', 'overfit_gap'])
        .sort(['train_size', 'best_acc'], descending=[False, True])
    )


def lpft_collapse(best):
    """lpft_lldr best_acc across the whole grid -- the ~0.50 signature."""
    return (
        best.filter(pl.col('exp') == 's53/lpft_lldr')
        .select(['arch_name', 'init_name', 'train_size', 'best_acc'])
        .sort(['arch_name', 'init_name', 'train_size'])
    )


def maybe_charts(best):
    """Optional altair charts. Best-effort and pandas-free (altair 5 consumes a
    polars frame directly); if the env lacks altair/pyarrow the CSVs above are
    the deliverable and we just skip."""
    try:
        import altair as alt
        df = best.filter(pl.col('exp') == 's53/midlayer')  # polars, no .to_pandas()
        os.makedirs(FIGURES, exist_ok=True)
        charts = {
            'best_acc_vs_size.html': alt.Chart(df).mark_line(point=True).encode(
                x=alt.X('train_size:Q', scale=alt.Scale(type='log'), title='train size'),
                y=alt.Y('best_acc:Q', scale=alt.Scale(zero=False), title='best val accuracy'),
                color='init_name:N', column='arch_name:N',
            ).properties(width=160, height=160, title='s53 midlayer: best val acc vs train size'),
            'overfit_gap.html': alt.Chart(df).mark_bar().encode(
                x='init_name:N', y='overfit_gap:Q',
                color='init_name:N', column='arch_name:N', xOffset='train_size:N',
            ).properties(width=160, height=160, title='s53 midlayer: overfit gap (best - final acc)'),
        }
        for fname, chart in charts.items():
            chart.save(os.path.join(FIGURES, fname))
        print(f"  figures -> {FIGURES}")
    except Exception as e:
        print(f"  (figures skipped: {type(e).__name__}: {e}; CSVs in results/ are the deliverable)")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    d = load_all()
    print(f"loaded {d.height} eval-point rows across {d['exp'].n_unique()} experiments")

    best = best_per_combo(d)
    tables = {
        'best_per_combo': best,
        'ssl_lift_midlayer': ssl_lift(best),
        'd768_across_treatments': d768_across_treatments(best),
        'lpft_lldr_collapse': lpft_collapse(best),
    }
    for name, tbl in tables.items():
        out = os.path.join(RESULTS, f'{name}.csv')
        tbl.write_csv(out)
        print(f"\n=== {name} -> {out} ===")
        with pl.Config(tbl_rows=30, tbl_cols=12, fmt_str_lengths=24):
            print(tbl)

    maybe_charts(best)


if __name__ == '__main__':
    main()
