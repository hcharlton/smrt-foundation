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
experiment configs and memmap schema files. Since 2026-10-06 a figure may also
read memmap shards and a pretraining checkpoint and compute in memory, writing
only its svg and png (S6 to S8): every shard and the checkpoint is a declared
input, listed by a comprehension with pinned counts, never a glob. Such an item
may carry `options` (cores, memory, walltime) for its gwf target. Since
2026-10-08 a figure whose data needs a slow collection step keeps that step in
its own folder: a collect.py beside plot.py, its own gwf target (workflow.py,
not an item here), writing one parquet beside the scripts, the one renderer
input allowed outside data/02_analysis (S12). Adding a figure or table = one
entry here plus its bare script; the registry test tells you what you forgot.
"""

A = 'data/02_analysis'
V = 'data/01_processed/val_sets'
CONFIG = 'scripts/experiments/{}/config.yaml'
CKPT_D768 = 'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt'  # the selected ssl_58 d768 checkpoint

REPORT_ITEMS = {
    'fig1c_5mc_ladder': {
        'script': 'report/5mc_ladder/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor_v3/stats.json'],
        'outputs': ['report/5mc_ladder/fig1c_5mc_ladder.svg',
                    'report/5mc_ladder/fig1c_5mc_ladder.png',
                    'report/5mc_ladder/stats.json'],
    },
    'fig2_5mc_lift': {
        'script': 'report/5mc_lift/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor_v3/stats.json'],
        'outputs': ['report/5mc_lift/fig2_5mc_lift.svg',
                    'report/5mc_lift/fig2_5mc_lift.png',
                    'report/5mc_lift/stats.json'],
    },
    'fig3_m6a_label_efficiency': {
        'script': 'report/m6a_label_efficiency/plot.py',
        'inputs': [f'{A}/pred_metrics.parquet', 'analysis/m6a_ipd_floor/stats.json',
                   'analysis/m6a_pilot_vs_floor/stats.json'],
        'outputs': ['report/m6a_label_efficiency/fig3_m6a_label_efficiency.svg',
                    'report/m6a_label_efficiency/fig3_m6a_label_efficiency.png',
                    'report/m6a_label_efficiency/stats.json'],
    },
    's1_ipd_floors': {  # 5mC anchor: gwf target anchor_5mc_ipd_floor_v3; m6A anchor: the run of analysis/m6a_ipd_floor that fig3 reads
        'script': 'report/supplement/ipd_floors/plot.py',
        'inputs': ['analysis/5mc_ipd_floor_v3/stats.json', 'analysis/m6a_ipd_floor/stats.json'],
        'outputs': ['report/supplement/ipd_floors/s1_ipd_floors.svg',
                    'report/supplement/ipd_floors/s1_ipd_floors.png'],
    },
    's2_frozen_random': {  # frozen SSL minus frozen random per replicate against width, 5mC at 1k (todo: m6A and the other rungs)
        'script': 'report/supplement/frozen_random/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet'],
        'outputs': ['report/supplement/frozen_random/s2_frozen_random.svg',
                    'report/supplement/frozen_random/s2_frozen_random.png'],
    },
    's3_readout_stability': {  # supplement: report/supplement/<folder>/, same rules as report/
        'script': 'report/supplement/readout_stability/plot.py',
        'inputs': [f'{A}/finetune_frozen_full_cpgv3_curves.parquet', f'{A}/finetune_stable_joint_cpgv3_curves.parquet',
                   f'{A}/ft_metrics.parquet'],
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
    's5_strand_views': {  # both inputs are gwf anchors (analysis_5mc_strand_view_alignment, analysis_m6a_strand_view_alignment)
        'script': 'report/supplement/strand_views/plot.py',
        'inputs': ['analysis/5mc_strand_view_alignment/stats.json', 'analysis/m6a_strand_view_alignment/stats.json'],
        'outputs': ['report/supplement/strand_views/s5_strand_views.svg',
                    'report/supplement/strand_views/s5_strand_views.png'],
    },
    's6_kinetics_distributions': {  # computes in the script: 8 shards of the pretraining store, the checkpoint's normaliser
        'script': 'report/supplement/kinetics_distributions/plot.py',
        'inputs': [f'data/01_processed/ssl_sets/yoran_raw.memmap/shard_{i:05d}.npy' for i in range(0, 6400, 800)] + [CKPT_D768],
        'outputs': ['report/supplement/kinetics_distributions/s6_kinetics_distributions.svg',
                    'report/supplement/kinetics_distributions/s6_kinetics_distributions.png'],
        'options': {'cores': 2, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's7_readout_pca': {  # computes in the script: the first train shard per class through the d768 encoder, pretrained and untrained
        'script': 'report/supplement/readout_pca/plot.py',
        'inputs': [f'{V}/cpg_{c}_v3.memmap/train/shard_00000.npy' for c in ('pos', 'neg')] + [CKPT_D768],
        'outputs': ['report/supplement/readout_pca/s7_readout_pca.svg',
                    'report/supplement/readout_pca/s7_readout_pca.png'],
        'options': {'cores': 8, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's8_mean_windows': {  # computes in the script: full val3 of both stores, the rows of s1_ipd_floors
        'script': 'report/supplement/mean_windows/plot.py',
        'inputs': [f'{V}/cpg_{c}_v3.memmap/val3/shard_{i:05d}.npy' for c, n in (('pos', 3), ('neg', 8)) for i in range(n)]
                  + [f'{V}/m6a_2_2.memmap/{c}/val3/shard_{i:05d}.npy' for c, n in (('pos', 72), ('neg', 485)) for i in range(n)]
                  + [f'{V}/m6a_2_2.memmap/pos/val3/schema.json'],
        'outputs': ['report/supplement/mean_windows/s8_mean_windows.svg',
                    'report/supplement/mean_windows/s8_mean_windows.png'],
        'options': {'cores': 2, 'memory': '16gb', 'walltime': '01:00:00'},
    },
    's9_selection_cost': {  # the 5mC ladder on val2 at the selected and at the last step; numbers: item selection_cost in the same folder
        'script': 'report/supplement/selection_cost/plot.py',
        'inputs': [f'{A}/finetune_frozen_full_cpgv3_curves.parquet', f'{A}/finetune_stable_joint_cpgv3_curves.parquet',
                   f'{A}/ft_metrics.parquet'],
        'outputs': ['report/supplement/selection_cost/s9_selection_cost.svg',
                    'report/supplement/selection_cost/s9_selection_cost.png'],
    },
    's10_loss_vs_probe': {  # the pretraining checkpoint by training loss against by probe, per milestone, ssl_58 and ssl_64
        'script': 'report/supplement/loss_vs_probe/plot.py',
        'inputs': [f'{A}/ssl_loss_milestones.parquet', f'{A}/ssl64_probe_curves.parquet',
                   f'{A}/ssl_probe_curves.parquet', f'{A}/ssl_runs.parquet'],
        'outputs': ['report/supplement/loss_vs_probe/s10_loss_vs_probe.svg',
                    'report/supplement/loss_vs_probe/s10_loss_vs_probe.png'],
    },
    's11_checkpoint_rule': {  # the selected pretraining checkpoint against the last and the lowest-loss milestone, ssl_58 only
        'script': 'report/supplement/checkpoint_rule/plot.py',
        'inputs': [f'{A}/ssl_loss_milestones.parquet', f'{A}/ssl_probe_curves.parquet', f'{A}/ssl_runs.parquet'],
        'outputs': ['report/supplement/checkpoint_rule/s11_checkpoint_rule.svg',
                    'report/supplement/checkpoint_rule/s11_checkpoint_rule.png'],
    },
    's12_ssl_families': {  # the pretext objective against the transfer probe, budget-invariant; probe.parquet is written by collect.py in the same folder (gwf target s12_ssl_families_collect)
        'script': 'report/supplement/ssl_families/plot.py',
        'inputs': ['report/supplement/ssl_families/probe.parquet'],
        'outputs': ['report/supplement/ssl_families/s12_ssl_families.svg',
                    'report/supplement/ssl_families/s12_ssl_families.png'],
    },
    's12b_ssl_families_direction': {  # the one-panel slide version of S12: the change of the probe over each run, its sign per family; same parquet
        'script': 'report/supplement/ssl_families/plot_direction.py',
        'inputs': ['report/supplement/ssl_families/probe.parquet'],
        'outputs': ['report/supplement/ssl_families/s12b_ssl_families_direction.svg',
                    'report/supplement/ssl_families/s12b_ssl_families_direction.png'],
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
        'inputs': ['data/01_processed/val_sets/cpg_pos_v3.memmap/train/schema.json',
                   'data/01_processed/val_sets/m6a_2_2.memmap/pos/train/schema.json',
                   'analysis/5mc_ipd_floor_v3/stats.json', 'analysis/m6a_ipd_floor/stats.json',
                   'analysis/m6a_pilot_vs_floor/stats.json', 'analysis/m6a_label_noise/stats.json',
                   CONFIG.format('finetune_stable_joint_cpgv3'), f'{A}/ft_metrics.parquet', f'{A}/ssl_runs.parquet'],
        'outputs': ['report/evaluation_contract/st4_evaluation_contract.md',
                    'report/evaluation_contract/st4_evaluation_contract.csv'],
    },
    'st5_recipes': {
        'script': 'report/recipes/make_table.py',
        'inputs': [CONFIG.format(e) for e in ('finetune_frozen_full_cpgv3', 'finetune_stable_joint_cpgv3',
                                              'm6a_frozen_full', 'm6a_stable_joint')]
                  + [f'{A}/ssl_runs.parquet'],
        'outputs': ['report/recipes/st5_recipes.md', 'report/recipes/st5_recipes.csv'],
    },
    'results_numbers': {  # every statistic the text quotes; definitions in the script's docstring
        'script': 'report/results_numbers/make.py',
        'inputs': [f'{A}/ft_metrics.parquet', f'{A}/pred_metrics.parquet', 'analysis/5mc_ipd_floor_v3/stats.json',
                   'analysis/m6a_ipd_floor/stats.json', 'analysis/m6a_pilot_vs_floor/stats.json'],
        'outputs': [f'report/results_numbers/{f}.csv' for f in
                    ('levels', 'lifts', 'sign_counts', 'sign_totals', 'width_rise', 'label_efficiency',
                     'above_floor', 'anchors')],
    },
    'selection_cost': {  # the reported runs scored at the last step of the budget beside the val2-selected step
        'script': 'report/supplement/selection_cost/make_table.py',
        'inputs': [f'{A}/{e}_curves.parquet' for e in ('finetune_frozen_full_cpgv3', 'finetune_stable_joint_cpgv3',
                                                        'm6a_frozen_full', 'm6a_stable_joint')]
                  + [f'{A}/ft_metrics.parquet', f'{A}/pred_metrics.parquet'],
        'outputs': [f'report/supplement/selection_cost/{f}.csv' for f in
                    ('runs', 'cells', 'lifts', 'sign_totals', 'label_efficiency')],
    },
    's13_scratch_search': {  # the from-scratch baseline at the search winner of each cell (finetune_scratch_tuned_cpgv3) against the manuscript recipe, val3, one point per replicate, identity line
        'script': 'report/supplement/scratch_search/plot.py',
        'inputs': [f'{A}/ft_metrics.parquet'],
        'outputs': ['report/supplement/scratch_search/s13_scratch_search.svg',
                    'report/supplement/scratch_search/s13_scratch_search.png'],
    },
    's14_scratch_search_landscape': {  # the whole from-scratch recipe search on val2 and where its winner stands; winners.parquet is written by winners.py in the same folder (gwf target s13_scratch_search_select)
        'script': 'report/supplement/scratch_search/plot_landscape.py',
        'inputs': [f'{A}/finetune_scratch_search_cpgv3_runs.parquet', f'{A}/finetune_stable_joint_cpgv3_runs.parquet',
                   f'{A}/finetune_frozen_full_cpgv3_runs.parquet', 'report/supplement/scratch_search/winners.parquet'],
        'outputs': ['report/supplement/scratch_search/s14_scratch_search_landscape.svg',
                    'report/supplement/scratch_search/s14_scratch_search_landscape.png'],
    },
    's15_raw_logistic': {  # logistic regression on the raw normalised window beside the three deep series, corrected store; raw_logistic.parquet is written by collect.py in the same folder (gwf target s15_raw_logistic_collect)
        'script': 'report/supplement/raw_logistic/plot.py',
        'inputs': ['report/supplement/raw_logistic/raw_logistic.parquet', f'{A}/ft_metrics.parquet', 'analysis/5mc_ipd_floor_v3/stats.json'],
        'outputs': ['report/supplement/raw_logistic/s15_raw_logistic.svg',
                    'report/supplement/raw_logistic/s15_raw_logistic.png'],
    },
}

MANIFEST = 'report/MANIFEST.json'

POLISHED = ['s1_ipd_floors', 's5_strand_views', 's9_selection_cost', 's10_loss_vs_probe', 's11_checkpoint_rule',
            's12_ssl_families', 's12b_ssl_families_direction',  # the flat rewrite, phase 1 (2026-10-16)
            's3_readout_stability', 's4_pretraining_probe',  # phase 2: the same without their stats.json
            's6_kinetics_distributions', 's7_readout_pca', 's8_mean_windows']  # phase 3: compute from the stores, exposition only
POLISHED_ITEMS = {  # the same figure from its rewritten script under report_polished/, svg and png only, rendered beside report/ until checked by eye
    name: {**item, 'script': item['script'].replace('report/', 'report_polished/', 1),
           'outputs': [o.replace('report/', 'report_polished/', 1) for o in item['outputs'] if not o.endswith('stats.json')]}
    for name, item in REPORT_ITEMS.items() if name in POLISHED
}


def all_outputs():
    """Every renderer output, in registry order: the `report` target's inputs."""
    return [o for item in REPORT_ITEMS.values() for o in item['outputs']]
