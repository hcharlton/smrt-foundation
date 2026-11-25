"""The manuscript report registry: one entry per figure or table under report/,
naming the script, the files it reads and the files it writes (repo-relative).

    '<item>': {'script': 'report/<folder>/plot.py', 'inputs': [...], 'outputs': [...]},

workflow.py registers one gwf target per entry plus the `report` manifest
target, so `gwf run report` rebuilds whatever is stale and rewrites
report/MANIFEST.json. An item may carry `options` (cores, memory, walltime)
for its target: only the figures that compute from shards ask for more than
templates.REPORT_OPTIONS.

A renderer reads collected parquets under data/02_analysis/, anchor stats under
analysis/, the registry module smrt_foundation/config.py, and, where it
computes in memory, memmap shards and one pretraining checkpoint; never a run
folder, a fine-tune checkpoint or another renderer's output. A figure's own
intermediate is a parquet beside its script, written by a collect.py in the
same folder, which workflow.py registers as its own target (S15).

Torch-free and gwf-free so three consumers share one definition: workflow.py,
scripts/report_manifest.py (MANIFEST.json and --check) and
tests/test_report_registry.py.
"""

A = 'data/02_analysis'
V = 'data/01_processed/val_sets'
RESULTS, RUNS, RECORDS, PROBE = (f'{A}/ft_{name}.parquet' for name in ('results', 'runs', 'records', 'probe'))
FLOOR_5MC = 'analysis/5mc_ipd_floor_v3/stats.json'
FLOOR_M6A = 'analysis/m6a_ipd_floor/stats.json'
REFERENCE_M6A = 'analysis/m6a_reference_cnn/stats.json'
ORACLE = f'{A}/encoder_oracle.json'
CKPT_D768 = 'scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/checkpoints/step_3850000.pt'  # the d768 oracle milestone
REGISTRY = 'smrt_foundation/config.py'
S = 'report/supplement'


def _figure(folder, name):
    return [f'{folder}/{name}.svg', f'{folder}/{name}.png']


REPORT_ITEMS = {
    # ---- main figures
    'fig1c_5mc_ladder': {
        'script': 'report/5mc_ladder/plot.py',
        'inputs': [RESULTS, FLOOR_5MC],
        'outputs': _figure('report/5mc_ladder', 'fig1c_5mc_ladder'),
    },
    'fig2_5mc_lift': {
        'script': 'report/5mc_lift/plot.py',
        'inputs': [RESULTS, FLOOR_5MC],
        'outputs': _figure('report/5mc_lift', 'fig2_5mc_lift'),
    },
    'fig3_m6a_label_efficiency': {
        'script': 'report/m6a_label_efficiency/plot.py',
        'inputs': [RESULTS, FLOOR_M6A, REFERENCE_M6A],
        'outputs': _figure('report/m6a_label_efficiency', 'fig3_m6a_label_efficiency'),
    },
    # ---- supplement figures
    's1_ipd_floors': {
        'script': f'{S}/ipd_floors/plot.py',
        'inputs': [FLOOR_5MC, FLOOR_M6A],
        'outputs': _figure(f'{S}/ipd_floors', 's1_ipd_floors'),
    },
    's2_frozen_random': {
        'script': f'{S}/frozen_random/plot.py',
        'inputs': [RESULTS],
        'outputs': _figure(f'{S}/frozen_random', 's2_frozen_random'),
    },
    's4_pretraining_probe': {
        'script': f'{S}/pretraining_probe/plot.py',
        'inputs': [f'{A}/ssl_runs.parquet', f'{A}/ssl_probe_curves.parquet', FLOOR_5MC],
        'outputs': _figure(f'{S}/pretraining_probe', 's4_pretraining_probe'),
    },
    's5_strand_views': {
        'script': f'{S}/strand_views/plot.py',
        'inputs': ['analysis/5mc_strand_views/stats.json', 'analysis/m6a_strand_views/stats.json'],
        'outputs': _figure(f'{S}/strand_views', 's5_strand_views'),
    },
    's6_kinetics_distributions': {
        'script': f'{S}/kinetics_distributions/plot.py',
        # the eight shards the script reads, by the script's own rule
        'inputs': [f'data/01_processed/ssl_sets/yoran_raw_v3.memmap/shard_{i:05d}.npy' for i in range(0, 11768, 1471)] + [CKPT_D768, ORACLE],
        'outputs': _figure(f'{S}/kinetics_distributions', 's6_kinetics_distributions'),
        'options': {'cores': 2, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's7_readout_pca': {
        'script': f'{S}/readout_pca/plot.py',
        # the first train shards that hold 200,000 rows per class: one on 5mC, 13 on m6A (16,384 rows each), by the script's own rule
        'inputs': ([f'{V}/cpg_pos_v3.memmap/train/shard_00000.npy', f'{V}/cpg_neg_v3.memmap/train/shard_00000.npy']
                   + [f'{V}/m6a_2_2.memmap/{label}/train/shard_{i:05d}.npy' for label in ('pos', 'neg') for i in range(13)]
                   + [CKPT_D768, ORACLE]),
        'outputs': _figure(f'{S}/readout_pca', 's7_readout_pca'),
        'options': {'cores': 8, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's8_mean_windows': {
        'script': f'{S}/mean_windows/plot.py',
        # every val3 shard of both benchmarks: the counts are pinned in the script, which fails on a store of another shape
        'inputs': ([f'{V}/cpg_pos_v3.memmap/val3/shard_{i:05d}.npy' for i in range(3)]
                   + [f'{V}/cpg_neg_v3.memmap/val3/shard_{i:05d}.npy' for i in range(8)]
                   + [f'{V}/m6a_2_2.memmap/pos/val3/shard_{i:05d}.npy' for i in range(72)]
                   + [f'{V}/m6a_2_2.memmap/neg/val3/shard_{i:05d}.npy' for i in range(485)]
                   + [f'{V}/m6a_2_2.memmap/pos/val3/schema.json']),
        'outputs': _figure(f'{S}/mean_windows', 's8_mean_windows'),
        'options': {'cores': 2, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's9_selection_cost': {
        'script': f'{S}/selection_cost/plot.py',
        'inputs': [RESULTS, RUNS, RECORDS],
        'outputs': _figure(f'{S}/selection_cost', 's9_selection_cost'),
    },
    's10_loss_vs_probe': {
        'script': f'{S}/loss_vs_probe/plot.py',
        'inputs': [f'{A}/ssl_loss_milestones.parquet', f'{A}/ssl64_probe_curves.parquet', f'{A}/ssl_runs.parquet'],
        'outputs': _figure(f'{S}/loss_vs_probe', 's10_loss_vs_probe'),
    },
    's11_checkpoint_rule': {
        'script': f'{S}/checkpoint_rule/plot.py',
        'inputs': [RESULTS, PROBE],
        'outputs': _figure(f'{S}/checkpoint_rule', 's11_checkpoint_rule'),
    },
    's13_scratch_search': {
        'script': f'{S}/scratch_search/plot.py',
        'inputs': [RESULTS],
        'outputs': _figure(f'{S}/scratch_search', 's13_scratch_search'),
    },
    's14_scratch_search_landscape': {
        'script': f'{S}/scratch_search/plot_landscape.py',
        'inputs': [f'{A}/scratch_winners.parquet', RUNS],
        'outputs': _figure(f'{S}/scratch_search', 's14_scratch_search_landscape'),
    },
    's15_raw_logistic': {
        'script': f'{S}/raw_logistic/plot.py',
        'inputs': [f'{S}/raw_logistic/raw_logistic.parquet', RESULTS, FLOOR_5MC, FLOOR_M6A],  # the first: collect.py in the same folder
        'outputs': _figure(f'{S}/raw_logistic', 's15_raw_logistic'),
    },
    's16_consecutive_arm': {
        'script': f'{S}/consecutive_arm/plot.py',
        'inputs': [RESULTS],
        'outputs': _figure(f'{S}/consecutive_arm', 's16_consecutive_arm'),
    },
    # ---- tables
    'st1_endpoints': {
        'script': 'report/endpoints/make_tables.py',
        'inputs': [RESULTS],
        'outputs': ['report/endpoints/st1_endpoints.csv', 'report/endpoints/st1_endpoints.md'],
    },
    'st2_pretraining_runs': {
        'script': 'report/pretraining_runs/make_table.py',
        'inputs': [f'{A}/ssl_runs.parquet', f'{A}/ssl_probe_curves.parquet', f'{A}/ssl_attempts.parquet'],
        'outputs': [f'report/pretraining_runs/{f}' for f in ('st2_pretraining_runs.csv', 'st2_pretraining_runs.md', 'provenance.json')],
    },
    'st3_datasets': {
        'script': 'report/datasets/make_table.py',
        'inputs': [f'{A}/datasets.parquet', f'{A}/ssl_runs.parquet', 'analysis/m6a_label_noise/stats.json'],
        'outputs': [f'report/datasets/{f}' for f in ('st3_datasets.md', 'st3_datasets.csv', 'provenance.json')],
    },
    'st4_label_ledger': {
        'script': 'report/label_ledger/make_table.py',
        'inputs': [f'{A}/partitions.parquet', f'{A}/endpoints.parquet', REGISTRY],
        'outputs': ['report/label_ledger/st4_label_ledger.csv', 'report/label_ledger/st4_label_ledger.md'],
    },
    'st5_recipes': {
        'script': 'report/recipes/make_table.py',
        'inputs': [RUNS, f'{A}/scratch_winners.parquet', REGISTRY],
        'outputs': ['report/recipes/st5_recipes.csv', 'report/recipes/st5_recipes.md'],
    },
    'results_numbers': {
        'script': 'report/results_numbers/make.py',
        'inputs': [RESULTS, FLOOR_5MC, FLOOR_M6A, REFERENCE_M6A],
        'outputs': [f'report/results_numbers/{f}' for f in ('levels.csv', 'lifts.csv', 'sign_counts.csv', 'sign_totals.csv', 'width_rise.csv',
                                                            'label_efficiency.csv', 'above_floor.csv', 'anchors.csv')],
    },
    'selection_cost': {
        'script': f'{S}/selection_cost/make_table.py',
        'inputs': [RESULTS, RUNS, RECORDS],
        'outputs': [f'{S}/selection_cost/{f}' for f in ('same_run.csv', 'lifts.csv', 'equal_spend.csv', 'nested_budget.csv', 'selected_step.csv')],
    },
}

MANIFEST = 'report/MANIFEST.json'


def all_outputs():
    """Every renderer output, in registry order: the `report` target's inputs."""
    return [o for item in REPORT_ITEMS.values() for o in item['outputs']]
