"""The manuscript report registry: one entry per figure or table under report/,
naming the script, the files it reads and the files it writes (repo-relative).

Torch-free and gwf-free so three consumers share one definition: workflow.py
(group `report`: one target per item plus the `report` manifest target),
scripts/report_manifest.py (MANIFEST.json and --check) and
tests/test_report_registry.py (every path a script reads is declared, every
declared input exists, every declared output is written, no renderer reads a
run directory, a checkpoint, a dump or another renderer's output).

Layer rule (docs/adding_experiments.md, Plots): renderer inputs are collected
parquets under data/02_analysis/, anchor stats.json files under analysis/,
experiment configs and memmap schema files. Adding a figure or table = one
entry here plus its bare script; the registry test tells you what you forgot.
"""

A = 'data/02_analysis'
CONFIG = 'scripts/experiments/{}/config.yaml'

REPORT_ITEMS = {
    'fig2_5mc_label_efficiency': {
        'script': 'report/5mc_label_efficiency/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor/stats.json'],
        'outputs': ['report/5mc_label_efficiency/fig2_5mc_label_efficiency.svg',
                    'report/5mc_label_efficiency/fig2_5mc_label_efficiency.png',
                    'report/5mc_label_efficiency/stats.json'],
    },
    'fig3_capacity_scaling': {
        'script': 'report/capacity_scaling/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor/stats.json'],
        'outputs': ['report/capacity_scaling/fig3_capacity_scaling.svg',
                    'report/capacity_scaling/fig3_capacity_scaling.png',
                    'report/capacity_scaling/stats.json'],
    },
    'fig4_m6a_label_efficiency': {
        'script': 'report/m6a_label_efficiency/plot.py',
        'inputs': [f'{A}/pred_metrics.parquet', 'analysis/m6a_ipd_floor/stats.json',
                   'analysis/m6a_pilot_vs_floor/stats.json'],
        'outputs': ['report/m6a_label_efficiency/fig4_m6a_label_efficiency.svg',
                    'report/m6a_label_efficiency/fig4_m6a_label_efficiency.png',
                    'report/m6a_label_efficiency/stats.json'],
    },
    's3_readout_stability': {  # supplement: report/supplement/<folder>/, same rules as report/
        'script': 'report/supplement/readout_stability/plot.py',
        'inputs': [f'{A}/finetune_frozen_full_curves.parquet', f'{A}/finetune_example_curves.parquet',
                   f'{A}/finetune_stable_joint_curves.parquet',
                   'analysis/5mc_finetune_feature_drift/stats.json', f'{A}/ft_metrics.parquet'],
        'outputs': ['report/supplement/readout_stability/s3_readout_stability.svg',
                    'report/supplement/readout_stability/s3_readout_stability.png',
                    'report/supplement/readout_stability/stats.json'],
    },
    's4_pretraining_probe': {
        'script': 'report/supplement/pretraining_probe/plot.py',
        'inputs': [f'{A}/ssl_runs.parquet', f'{A}/ssl_probe_curves.parquet', 'analysis/5mc_ipd_floor/stats.json'],
        'outputs': ['report/supplement/pretraining_probe/s4_pretraining_probe.svg',
                    'report/supplement/pretraining_probe/s4_pretraining_probe.png',
                    'report/supplement/pretraining_probe/stats.json'],
    },
    's7_aggregation_theory': {
        'script': 'report/supplement/aggregation_theory/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor/stats.json'],
        'outputs': ['report/supplement/aggregation_theory/s7_aggregation_theory.svg',
                    'report/supplement/aggregation_theory/s7_aggregation_theory.png',
                    'report/supplement/aggregation_theory/stats.json'],
    },
    'st1_endpoints': {
        'script': 'report/endpoints/make_tables.py',
        'inputs': [f'{A}/ft_metrics.parquet', f'{A}/pred_metrics.parquet'],
        'outputs': ['report/endpoints/st1_endpoints.csv', 'report/endpoints/st1_endpoints.md'],
    },
    'st2_pretraining_runs': {
        'script': 'report/pretraining_runs/make_table.py',
        'inputs': [f'{A}/ssl_runs.parquet', f'{A}/ssl_probe_curves.parquet', f'{A}/ssl_attempts.parquet'],
        'outputs': ['report/pretraining_runs/st2_pretraining_runs.csv',
                    'report/pretraining_runs/st2_pretraining_runs.md',
                    'report/pretraining_runs/provenance.json'],
    },
    'st3_datasets': {
        'script': 'report/datasets/make_table.py',
        'inputs': [f'{A}/datasets.parquet', f'{A}/ssl_runs.parquet', 'analysis/m6a_label_noise/stats.json'],
        'outputs': ['report/datasets/st3_datasets.md', 'report/datasets/st3_datasets.csv',
                    'report/datasets/provenance.json'],
    },
    'st4_evaluation_contract': {
        'script': 'report/evaluation_contract/make_table.py',
        'inputs': ['data/01_processed/val_sets/cpg_pos_v2.memmap/train/schema.json',
                   'data/01_processed/val_sets/m6a_2_2.memmap/pos/train/schema.json',
                   'analysis/5mc_ipd_floor/stats.json', 'analysis/m6a_ipd_floor/stats.json',
                   'analysis/m6a_pilot_vs_floor/stats.json', 'analysis/m6a_label_noise/stats.json',
                   CONFIG.format('finetune_example'), f'{A}/ft_metrics.parquet', f'{A}/ssl_runs.parquet'],
        'outputs': ['report/evaluation_contract/st4_evaluation_contract.md',
                    'report/evaluation_contract/st4_evaluation_contract.csv'],
    },
    'st5_recipes': {
        'script': 'report/recipes/make_table.py',
        'inputs': [CONFIG.format(e) for e in ('finetune_example', 'finetune_frozen_full', 'finetune_stable_joint',
                                              'm6a_grid_2_2', 'm6a_frozen_full', 'm6a_stable_joint')]
                  + [f'{A}/ssl_runs.parquet'],
        'outputs': ['report/recipes/st5_recipes.md', 'report/recipes/st5_recipes.csv'],
    },
}

MANIFEST = 'report/MANIFEST.json'


def all_outputs():
    """Every renderer output, in registry order: the `report` target's inputs."""
    return [o for item in REPORT_ITEMS.values() for o in item['outputs']]
