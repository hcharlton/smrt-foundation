"""The smrt-foundation gwf workflow: one DAG covering data prep, SSL pretraining,
and fine-tuning on GenomeDK.

This file is the registry and the wiring. `templates.py` holds the target
templates: how each step actually runs. Everything is registered onto the single `gwf` object 
and scoped with groups rather than split across files:

    conda activate smrt-foundation      # env with gwf
    bash status.sh [group]              # short view: per-group counts + failed/running
    gwf status                          # everything (2500+ lines)
    gwf status -f grouped               # per-group state counts
    gwf status -g data | ssl | finetune | recipe_grid | analysis | report
    gwf run -g <group>                  # submit one group
    gwf run <target> [<target> ...]     # submit specific targets
    gwf run report collect_all          # manuscript figures / tables + MANIFEST.json; every collected parquet + INDEX.md

To add a dataset, add an entry to CONFIG['datasets']. To add an experiment, append
its config path to FINETUNE_EXPERIMENTS or SSL_EXPERIMENTS. To add a manuscript
figure or table, add its entry to scripts/utils/report_items.py.
The full procedure, including the required docs/ record, is in docs/adding_experiments.md.
"""
import glob
import importlib.util
import os
import re

import yaml
from gwf import Workflow

import templates
from scripts.utils.recipe_grid import expand_recipe_axes
from scripts.utils.report_items import MANIFEST, REPORT_ITEMS, all_outputs


############################# CONFIG ###########################################

# Add more dataset entries here and they'll get processed automatically.
CONFIG = {
    'data_config': 'configs/data.yaml',
    'stats': {
        'path': 'data/02_analysis/norm_stats.yaml',
        'num_threads': 12,
        'chunk_stride': 5,
        'idx_stride': 20,
    },
    # Build parameters for `scripts/build_ssl_pair_val.py`. Datasets with
    # an `ssl_pair_val` path entry (below) get a corresponding target
    # that consumes their raw memmap and produces a frozen pair set with
    # known gap distances. The 19 default gaps (0..512 in 32-bp steps
    # plus 1024 and 2048) are the build script's own DEFAULT_GAPS_BP
    # tuple -- overriding them here would hand a `--gaps` flag to the
    # script. target_len=32 matches the SSL training ctx.
    'ssl_pair_val': {
        'target_len': 32,
        'total_cap': 10_000_000,
        'shard_size': 100_000,
        'seed': 42,
    },
    'datasets': {
        'da1': {
            'bam': 'data/00_raw/unlabeled/da1_kinetics_diploid.bam',
            'zarr': 'data/01_processed/ssl_sets/da1.zarr',
            'memmap_raw': 'data/01_processed/ssl_sets/da1_raw.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        'ob007': {
            'bam': 'data/00_raw/unlabeled/ob007_kinetics_diploid.bam',
            'zarr': 'data/01_processed/ssl_sets/ob007.zarr',
            'memmap': 'data/01_processed/ssl_sets/ob007.memmap',
            'memmap_raw':  'data/01_processed/ssl_sets/ob007_raw.memmap',
            'memmap_filter_qual':  'data/01_processed/ssl_sets/ob007_filter_qual.memmap',
            'memmap_fwdrev': 'data/01_processed/ssl_sets/ob007_fwdrev.memmap',
            'ssl_pair_val': 'data/01_processed/val_sets/ssl_pair_val_ob007_v1.memmap',
            'ssl_pair_val_fwdrev': 'data/01_processed/val_sets/ssl_pair_val_ob007_fwdrev.memmap',
            'optional_tags': ['sm', 'sx'],
            'n_reads': 0,
        },
        'yoran': {
            'bam': 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam',
            'zarr': 'data/01_processed/ssl_sets/yoran.zarr',
            'memmap': 'data/01_processed/ssl_sets/yoran.memmap',
            'memmap_raw':  'data/01_processed/ssl_sets/yoran_raw.memmap',
            'memmap_filter_qual':  'data/01_processed/ssl_sets/yoran_filter_qual.memmap',
            'memmap_fwdrev': 'data/01_processed/ssl_sets/yoran_fwdrev.memmap',
            'ssl_pair_val': 'data/01_processed/val_sets/ssl_pair_val_yoran_v1.memmap',
            'ssl_pair_val_fwdrev': 'data/01_processed/val_sets/ssl_pair_val_yoran_fwdrev.memmap',
            'optional_tags': ['sm', 'sx'],
            'n_reads': 0,
        },
        'cpg_pos': {
            'bam': 'data/00_raw/labeled/methylated_hifi_reads.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_pos.zarr',
            'memmap': 'data/01_processed/val_sets/cpg_pos_v2.memmap',
            'memmap_fwdrev': 'data/01_processed/val_sets/cpg_pos_fwdrev.memmap',
            'memmap_v3': 'data/01_processed/val_sets/cpg_pos_v3.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        'cpg_neg': {
            'bam': 'data/00_raw/labeled/unmethylated_hifi_reads.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_neg.zarr',
            'memmap': 'data/01_processed/val_sets/cpg_neg_v2.memmap',
            'memmap_fwdrev': 'data/01_processed/val_sets/cpg_neg_fwdrev.memmap',
            'memmap_v3': 'data/01_processed/val_sets/cpg_neg_v3.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        'cpg_pos_subset': {
            'bam': 'data/00_raw/labeled/methylated_subset.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_pos_subset.zarr',
            'memmap': 'data/01_processed/val_sets/cpg_pos_subset.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        'cpg_neg_subset': {
            'bam': 'data/00_raw/labeled/unmethylated_subset.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_neg_subset.zarr',
            'memmap': 'data/01_processed/val_sets/cpg_neg_subset.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
    },
    # Native-oriented rebuilds of the aligned BAMs (docs/indexing_bug_v3.md,
    # defect B): the same BAM through `scripts.bam_to_zarr_v3` into a new zarr
    # root, then the v3 SSL memmap (defect C) and its pair-val set. Registered
    # through register_dataset with the v3 zarr template; the old `yoran`
    # entry and its stores are untouched. Folded into `datasets` once the
    # fix is accepted (fix plan, fold-in list).
    'datasets_v3': {
        'yoran_v3': {
            'bam': 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam',
            'zarr': 'data/01_processed/ssl_sets/yoran_v3.zarr',
            'memmap_raw_v3': 'data/01_processed/ssl_sets/yoran_raw_v3.memmap',
            'ssl_pair_val_v3': 'data/01_processed/val_sets/ssl_pair_val_yoran_v3.memmap',
            'optional_tags': ['sm', 'sx'],
            'n_reads': 0,
        },
    },
    # Tissue-classification datasets. These bypass the zarr intermediate:
    # `scripts/bam_to_labeled_memmap.py` walks the BAM once, joins each
    # accepted read against the labels file in the same loop iteration,
    # and emits sharded uint8 windows with a manifest.parquet + labels
    # sidecar. Output is raw BAM values; normalization is the dataloader's job.
    'tissue_datasets': {
        'yoran_ctx4096': {
            'bam': 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam',
            'labels': 'data/01_processed/val_sets/yoran_read_labels.txt',
            'output_dir': 'data/01_processed/tissue_sets/yoran_ctx4096',
            # Blood is excluded: it comes from a single multiplexed cell
            # (m84108_250708_182754_s4) shared across individuals, so the
            # tissue:cell confound is unresolvable.
            'tissues': ['colon', 'kidney', 'liver', 'lung', 'muscle', 'skin', 'spleen', 'testis'],
            'context': 4096,
            'max_reads_per_tissue': 200000,
            'optional_tags': [],
            'shard_size': 16384,
            'seed': 42,
        },
    },
    # Fiberseq m6A datasets (train-m6A-calling / Zenodo 7809229), converted
    # from the unpacked npy dirs by `scripts/npy_to_m6a_memmap.py` under a
    # fiber-level split, then verified row-for-row by the reverse-translation
    # audit. Sources NOT converted, and why (all verified 2026-08-26, see
    # docs/fiberseq_m6a_dataset.md):
    #   - Revio *_val / *_semi_val: 100% of their fibers appear in Revio
    #     train (row-level partition of the same molecules) -- leaky.
    #   - PS00109_2_semi_train: pure 15% row-subsample of PS00109_2 with
    #     identical labels -- redundant.
    #   - PS00109_3_semi_val: independent window draw from the same cell-2
    #     BAM as PS00109_3_val, identical labels on shared windows -- redundant.
    #   - PS00243*: 3.2 chemistry, out of scope for the report.
    #   - Revio_train_npy: byte-duplicate of Revio.GM12878.244.ec.6_train_npy.
    # Entries with a `reference_model` also get a `<name>_refscores` target:
    # every source window scored with the shipped fibertools final CNN
    # (reference line + label-noise sensitivity, Phase 2b). The 2.2 datasets
    # share the 2.2 model; Revio has its own shipped model, deferred until
    # a Revio baseline needs it.
    'm6a_datasets': {
        'm6a_2_2': {
            'source': 'data/00_raw/labeled/m6a/PS00109_2_npy',
            'output': 'data/01_processed/val_sets/m6a_2_2.memmap',
            'split_spec': 'train:0.70,val1:0.10,val2:0.10,val3:0.10',
            'chemistry': 'sequel_ii_2.2',
            'label_provenance': ('ipdSummary GMM MM/ML tags, min_ml 200 presumed '
                                 '(m6adata defaults); not semi-supervised-refined '
                                 '(verified 2026-08-26)'),
            'reference_model': ('/faststorage/project/mutationalscanning/Workspaces/'
                                'chcharlton/train-m6A-calling/paper_v1/models/'
                                'm6A_2_2_semi_supervised_cnn.best.torch.pickle.pt'),
            'reference_precision_table': ('/faststorage/project/mutationalscanning/'
                                          'Workspaces/chcharlton/train-m6A-calling/'
                                          'paper_v1/results/semi_2_2_score_precision.tsv'),
        },
        # Different SMRT cell of the same 2.2 run: external test set.
        'm6a_2_2_cell2': {
            'source': 'data/00_raw/labeled/m6a/PS00109_3_val_npy',
            'output': 'data/01_processed/val_sets/m6a_2_2_cell2.memmap',
            'split_spec': 'test:1.0',
            'chemistry': 'sequel_ii_2.2',
            'label_provenance': ('ipdSummary GMM MM/ML tags, min_ml 200 presumed '
                                 '(m6adata defaults); not semi-supervised-refined '
                                 '(verified 2026-08-26)'),
            'reference_model': ('/faststorage/project/mutationalscanning/Workspaces/'
                                'chcharlton/train-m6A-calling/paper_v1/models/'
                                'm6A_2_2_semi_supervised_cnn.best.torch.pickle.pt'),
            'reference_precision_table': ('/faststorage/project/mutationalscanning/'
                                          'Workspaces/chcharlton/train-m6A-calling/'
                                          'paper_v1/results/semi_2_2_score_precision.tsv'),
        },
        'm6a_revio': {
            'source': 'data/00_raw/labeled/m6a/Revio.GM12878.244.ec.6_train_npy',
            'output': 'data/01_processed/val_sets/m6a_revio.memmap',
            'split_spec': 'train:0.70,val1:0.10,val2:0.10,val3:0.10',
            'chemistry': 'revio',
            'label_provenance': ('ipdSummary GMM MM/ML tags, min_ml 244 / ec 6 '
                                 '(encoded in source filename); not '
                                 'semi-supervised-refined (verified 2026-08-26)'),
        },
    },
}

# Fine-tune sweeps. Each entry expands to one single-GPU target per
# arch x init x train_size combo, plus a shared reprobe target per SSL encoder.
FINETUNE_EXPERIMENTS = [
    'scripts/experiments/finetune_example/config.yaml',
    # m6A grid (docs/fiberseq_m6a_dataset.md): 4 archs x {random, ssl_58_best}
    # x {1k, 5k, 10k, 100k, 8M}. Renamed from m6a_pilot_2_2 2026-09-01 when
    # the d768-only pilot was expanded to the full grid; both benchmarks share
    # the five-size ladder. Submit BY NAME - group sweeps pull stale targets.
    # Its reprobe dirs dedup against finetune_example's.
    'scripts/experiments/m6a_grid_2_2/config.yaml',
    # Frozen-encoder anchor for the low-n 5mC grid (d128 negative-transfer
    # mechanism check, 2026-08-31): d128+d768, ssl init only, n {1k, 5k}.
    # Its reprobe dirs dedup against finetune_example's.
    'scripts/experiments/finetune_lown_frozen/config.yaml',
    # Uniform-3e-4 low-n arm (LR-instability fix candidate, 2026-08-31):
    # 4 archs x 2 inits x n {1k, 5k}, one factor changed vs finetune_example.
    'scripts/experiments/finetune_lown_sane_lr/config.yaml',
    # Full-budget frozen arms (2026-09-04): early_stop_patience 0 on the full
    # five-size ladder with the replicate block, on BOTH benchmarks, both
    # inits (random-frozen = feature-quality control). The replicate analysis
    # (log 2026-09-01, analysis/5mc_val2_val3_tracking) showed the low-n spread
    # is an early-stopping lottery (patience 8 eval points is ~18 steps on
    # the geomspace schedule; killed reps score 0.07-0.10 below same-cell
    # survivors), and the truncated frozen anchor does not escape it.
    # Reprobe dirs dedup against finetune_example's. Submit BY NAME:
    # ft_collect chains every ft + fteval; the pred leaves by pattern.
    'scripts/experiments/finetune_frozen_full/config.yaml',
    'scripts/experiments/m6a_frozen_full/config.yaml',
    # Joint-recipe grid at n=5k (2026-09-04): the landed joint recipe also
    # oscillates (sign flips in 40-54% of eval intervals at 1k/5k, single
    # eval-interval drops up to 0.13 AUROC), so a full-budget rerun of it was
    # dropped as unpublishable. `recipe_axes` expands head LR x encoder LR x
    # warmup x partial freezing (200 recipes x 2 inits x 4 archs = 1600 runs,
    # all gpu-short) at patience 0 / 60 epochs; the winner, chosen on val2
    # and never on val3, becomes the joint arm. No preds and no fteval
    # (analysis knobs): selection lives in the per-run results.csv. Its own
    # gwf group (`recipe_grid`) keeps `gwf status -g finetune` readable.
    'scripts/experiments/finetune_recipe_grid/config.yaml',
    # Stable end-to-end arm (2026-09-08): the recipe grid's winner by
    # amplitude at n=5k (analysis/5mc_recipe_grid_selection; head 3e-3,
    # encoder 3e-5, warmup 0.3, all blocks, no early stop, 60-epoch budget,
    # 8M capped at 312,500 steps) on the full ladder with the replicate
    # block, both inits, BOTH benchmarks. Same data/archs/inits/ladder as
    # finetune_example and m6a_grid_2_2; own gwf group (`stable_joint`).
    # Reprobe dirs dedup against finetune_example's. Submit BY NAME.
    'scripts/experiments/finetune_stable_joint/config.yaml',
    'scripts/experiments/m6a_stable_joint/config.yaml',
    # 2026-09-19: the frozen arm on the fixed CpG store (cpg_*_v3, docs/indexing_bug_v3.md defect A)
    # with the EXISTING ssl_58 encoders; the only changes are the six data paths. Decides whether the
    # pretraining is rerun (fix plan, Phase 2 gate). Submit the 1k / 5k / 10k targets first, by name.
    'scripts/experiments/finetune_frozen_full_cpgv3/config.yaml',
    # 2026-09-22: the stable arm on the fixed CpG store with the existing encoders (from scratch and SSL
    # fine-tuned series); with the frozen arm above, the full manuscript grid on correct data. Group cpgv3.
    'scripts/experiments/finetune_stable_joint_cpgv3/config.yaml',
]

# SSL pretraining runs. One multi-GPU accelerate target each.
SSL_EXPERIMENTS = [
    'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long_gdk/config.yaml',
    # Phase 3a pilots of the strand-view fix (2026-09-21): DDP, staging throughput and the utilisation
    # rule on the H200 nodes, on the OLD store; throwaway checkpoints. Submit by name.
    'scripts/experiments/ssl_64_autoencoder_indexed/pilot_d768_ddp4/config.yaml',
    'scripts/experiments/ssl_64_autoencoder_indexed/pilot_d768_stage3000_1gpu/config.yaml',
    'scripts/experiments/ssl_64_autoencoder_indexed/pilot_d128_ddp4/config.yaml',
    # Phase 3 of the strand-view fix (2026-09-22): the ssl_58 recipe pretrained again on the
    # corrected store yoran_raw_v3.memmap, one H200 node per width (4 ranks), total_steps =
    # ssl_58's last milestone per width, a seeded random 8,197-shard subset staged per job.
    # Two at a time, one per node: d768 + d512 first, then d256 + d128. Submit by name.
    'scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8/config.yaml',
    'scripts/experiments/ssl_64_autoencoder_indexed/size_d512_L8/config.yaml',
    'scripts/experiments/ssl_64_autoencoder_indexed/size_d256_L8/config.yaml',
    'scripts/experiments/ssl_64_autoencoder_indexed/size_d128_L4/config.yaml',
]

gwf = Workflow(defaults={'account': 'mutationalscanning'})


############################# MEMMAP VARIANTS ##################################

# A dataset entry declares only the memmap variants it actually wants built; the
# key names both the CONFIG entry and the target suffix (`<name>_to_<key>`).
# Adding a variant is one row here plus the key in a dataset entry.
SSL_VARIANTS = {
    'memmap':             (templates.memmap_conversion,        {'profile': True,
                                                                'normalize': True}),
    'memmap_raw':         (templates.memmap_conversion,        {'profile': True,
                                                                'normalize': False,
                                                                'shards': 0}),
    'memmap_filter_qual': (templates.memmap_conversion,        {'profile': True,
                                                                'normalize': False,
                                                                'filter_qual': True,
                                                                'shards': 500}),
    'memmap_fwdrev':      (templates.memmap_fwdrev_conversion, {'profile': True}),
    # both strand views from their own kinetics, on a native-oriented zarr (docs/indexing_bug_v3.md, defect C)
    'memmap_raw_v3':      (templates.memmap_conversion_v3,     {'shards': 0}),
}

CPG_VARIANTS = {
    'memmap':        (templates.memmap_cpg_conversion,        {}),
    'memmap_fwdrev': (templates.memmap_cpg_fwdrev_conversion, {}),
    # reverse view unflipped, same rows / order / split as `memmap` (docs/indexing_bug_v3.md, defect A)
    'memmap_v3':     (templates.memmap_cpg_conversion_v3,     {}),
}


############################# DATA TARGETS #####################################

def register_dataset(name, data, zarr_template=templates.zarr_conversion):
    """BAM -> zarr -> the memmap variants this dataset declares, plus the
    downstream steps that consume them (validation, SSL pair-val sets).
    `zarr_template` selects the BAM -> zarr writer at registration time
    (`templates.zarr_conversion_v3` for the native-oriented rebuilds)."""
    zarr_target = gwf.target_from_template(
        name=f'{name}_to_zarr',
        template=zarr_template(
            bam_path=data['bam'],
            output_path=data['zarr'],
            n_reads=data.get('n_reads', 0),
            optional_tags=data.get('optional_tags', []),
            config=CONFIG['data_config'],
            profile=True,
            group='data',
        ),
    )

    # Datasets whose name starts with `cpg` are windowed on CpG sites; the rest
    # are segmented into full-read SSL rows.
    variants = CPG_VARIANTS if name.startswith('cpg') else SSL_VARIANTS
    built = {}
    for key, (template, kwargs) in variants.items():
        if key not in data:
            continue
        built[key] = gwf.target_from_template(
            name=f'{name}_to_{key}',
            template=template(
                zarr_path=zarr_target.outputs['out_file'],
                output_path=data[key],
                config_path=CONFIG['data_config'],
                group='data',
                **kwargs,
            ),
        )

    if name.startswith('cpg'):
        return

    if 'memmap' in built:
        gwf.target_from_template(
            name=f'{name}_validation',
            template=templates.validate_memmap(
                memmap_path=built['memmap'].outputs['out_file'],
                config_path=CONFIG['data_config'],
                group='data',
            ),
        )

    # The pair-val sets consume a memmap built above, so they are wired
    # explicitly rather than driven off the variant table.
    for pair_key, source_key in (('ssl_pair_val', 'memmap_raw'),
                                 ('ssl_pair_val_fwdrev', 'memmap_fwdrev'),
                                 ('ssl_pair_val_v3', 'memmap_raw_v3')):
        if pair_key not in data:
            continue
        if source_key not in built:
            raise ValueError(
                f"dataset {name!r} declares {pair_key!r} but not {source_key!r}, "
                f"which it is built from."
            )
        gwf.target_from_template(
            name=f'{name}_to_{pair_key}',
            template=templates.ssl_pair_val_conversion(
                memmap_path=built[source_key].outputs['out_file'],
                output_path=data[pair_key],
                group='data',
                **CONFIG['ssl_pair_val'],
            ),
        )


def register_m6a_dataset(name, data):
    """Unpacked fibertools npy dir -> labeled memmap, plus its full-scan
    reverse-translation audit. The audit's inputs name the conversion's
    partition.csv sentinel, so the conversion -> audit edge forms."""
    gwf.target_from_template(
        name=name,
        template=templates.npy_to_m6a_memmap_conversion(
            source_dir=data['source'],
            output_root=data['output'],
            config_path=CONFIG['data_config'],
            split_spec=data['split_spec'],
            chemistry=data['chemistry'],
            label_provenance=data['label_provenance'],
            group='data',
        ),
    )
    gwf.target_from_template(
        name=f'{name}_audit',
        template=templates.m6a_memmap_audit(
            memmap_root=data['output'],
            source_dir=data['source'],
            config_path=CONFIG['data_config'],
            group='data',
        ),
    )
    if 'reference_model' in data:
        gwf.target_from_template(
            name=f'{name}_refscores',
            template=templates.m6a_reference_scores(
                memmap_root=data['output'],
                source_dir=data['source'],
                model_pt=data['reference_model'],
                precision_table=data['reference_precision_table'],
                group='data',
            ),
        )


def register_tissue_dataset(name, data):
    """Single-pass BAM -> labeled memmap for the (paused) tissue task."""
    gwf.target_from_template(
        name=f'tissue_{name}',
        template=templates.bam_to_labeled_memmap_conversion(
            bam_path=data['bam'],
            label_path=data['labels'],
            output_dir=data['output_dir'],
            config_path=CONFIG['data_config'],
            tissues=data['tissues'],
            context=data['context'],
            max_reads_per_tissue=data['max_reads_per_tissue'],
            optional_tags=data.get('optional_tags', []),
            seed=data['seed'],
            shard_size=data['shard_size'],
            group='data',
        ),
    )


############################# EXPERIMENT TARGETS ###############################

def resolve_init(init_spec, arch_name):
    """(checkpoint CLI value, declared input path, ssl dir or None) for one (init, arch).

        checkpoint: null        -> random init, nothing upstream
        checkpoint: auto_best   -> the SSL dir's best-probe milestone
        checkpoint: <path>      -> that checkpoint

    auto_best is NOT resolved to a concrete step here. reprobe may rewrite
    probe_history_val1.csv in the same gwf run, so the winner is picked at
    fine-tune RUN time from the `auto_best:<dir>` token. The CSV is the declared
    input, which is what creates the reprobe -> finetune edge.
    """
    ckpt = init_spec.get('checkpoint')
    if ckpt is None:
        return 'none', None, None
    if ckpt == 'auto_best':
        ssl_dir = templates.abs_path(init_spec['ssl_exp_dirs'][arch_name])
        return (f'auto_best:{ssl_dir}',
                os.path.join(ssl_dir, 'probe_history_val1.csv'),
                ssl_dir)
    path = templates.abs_path(ckpt)
    return path, path, None


def combo_out_dir(exp_dir, init_name, arch_name, train_size, rep=0, recipe=None):
    """One combo's run dir. The single definition, shared by register_finetune
    (declared outputs) and register_analysis (declared inputs): gwf edges form
    on byte-identical paths, so the join must not be duplicated.

    Replicates land in a LEAF SUFFIX (`n1000_r1`), never a subdirectory:
    ft_eval._collect_results dispatches on path depth, and an extra level would
    hit the legacy-recipe branch and be silently dropped. rep 0 keeps the bare
    `n<size>` leaf so every pre-replicate run stays byte-identical (nothing
    completed goes stale).

    Recipe grids add one level ABOVE init (`<exp>/<recipe>/<init>/<arch>/<leaf>`),
    which is exactly the 5-part layout that walker's recipe branch expects.
    Recipe-less experiments keep the 4-part path byte-identical."""
    leaf = f'n{train_size}' if rep == 0 else f'n{train_size}_r{rep}'
    parts = [exp_dir] + ([recipe] if recipe else []) + [init_name, arch_name, leaf]
    return os.path.join(*parts)


def register_finetune(config_path):
    """Register one fine-tune target per (arch, init, train_size).

    Target names are prefixed with the experiment dir name so several experiments
    coexist without colliding. Returns `{ssl_dir: config}` for the encoders this
    experiment wants reprobed; the caller unions those so one reprobe target is
    registered per encoder (two targets declaring the same probe_history_val1.csv
    output is an error in gwf).
    """
    config_path = os.path.abspath(config_path)
    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    exp_dir = os.path.dirname(config_path)
    exp_name = os.path.basename(exp_dir)
    resources = config.get('resources', {})
    # gwf group for this experiment's fine-tune targets. Default `finetune`;
    # a large selection grid names its own (`group: recipe_grid`) so
    # `gwf status -g finetune` stays readable. Reprobe targets always stay in
    # `finetune`, the analysis half in `analysis`.
    group = config.get('group', 'finetune')
    # Small combos are minutes of compute dominated by per-job overhead, so a
    # config may route them elsewhere (e.g. gpu-short) via
    # `resources_by_train_size`: {train_size: shallow override of `resources`}.
    # Sizes without an entry, and the reprobe targets, use `resources` as is.
    size_resources = {
        size: {**resources, **override}
        for size, override in config.get('resources_by_train_size', {}).items()
    }
    # Memmap roots (the data targets' declared outputs); train + val2 subdirs
    # hang off these. Declared explicitly so the data -> finetune edge forms.
    data_inputs = [os.path.dirname(config['pos_data_train']),
                   os.path.dirname(config['neg_data_train'])]

    # Replicates per train size (error bars): rep 0 is the original run, extra
    # reps get `_r<rep>` names and leaf suffixes. Sizes without an entry run
    # once; finetune.py owns the rep -> (seed, chunk) mapping.
    reps_by_size = config.get('replicates_by_train_size') or {}
    # Recipe grids: `recipe_axes` expands to {name: classifier overrides}, one
    # more target dimension (`ft_<exp>_<recipe>_...`) and one more out-dir
    # level. Absent -> the single unnamed recipe and nothing changes.
    recipes = expand_recipe_axes(config.get('recipe_axes'))

    needs_reprobe = {}
    for arch_name in config['architectures']:
        for init_name, init_spec in config['inits'].items():
            ckpt_arg, ckpt_input, ssl_dir = resolve_init(init_spec, arch_name)
            if ssl_dir:
                needs_reprobe[ssl_dir] = config

            for recipe_name, overrides in recipes.items():
                recipe_part = f'_{recipe_name}' if recipe_name else ''
                for train_size in config['train_sizes']:
                    for rep in range(reps_by_size.get(train_size, 1)):
                        out_dir = combo_out_dir(exp_dir, init_name, arch_name, train_size,
                                                rep, recipe=recipe_name)
                        rep_suffix = '' if rep == 0 else f'_r{rep}'
                        gwf.target_from_template(
                            name=(f'ft_{exp_name}{recipe_part}_{init_name}_{arch_name}'
                                  f'_n{train_size}{rep_suffix}'),
                            template=templates.finetune_combo(
                                config_path=config_path,
                                arch_name=arch_name,
                                init_name=init_name,
                                ckpt_arg=ckpt_arg,
                                ckpt_input=ckpt_input,
                                train_size=train_size,
                                out_dir=out_dir,
                                resources=size_resources.get(train_size, resources),
                                group=group,
                                data_inputs=data_inputs,
                                rep=rep,
                                recipe=recipe_name,
                                overrides=overrides,
                            ),
                        )
    return needs_reprobe


def register_reprobe(ssl_dir, config):
    """Refresh one SSL encoder's val1 probe curve -- the input to the SSL ArgMax.

    Registered after the fine-tune targets that consume its output, which is fine:
    gwf resolves dependencies from declared input/output paths, not registration
    order. Basename keeps the name readable in `gwf status`.
    """
    gwf.target_from_template(
        name='reprobe_' + templates.sanitize(os.path.basename(ssl_dir)),
        template=templates.reprobe(
            ssl_dir_abs=ssl_dir,
            pos_train=config['pos_data_train'],
            neg_train=config['neg_data_train'],
            pos_val1=config['pos_data_val1'],
            neg_val1=config['neg_data_val1'],
            resources=config.get('resources', {}),
            group='finetune',
        ),
    )


def register_analysis(config_path):
    """Register the analysis half for one fine-tune experiment: one predict
    target per combo (val3 + own-training-subset dumps; rep 0 only unless the
    config sets `analysis.replicate_preds`) and one ft_eval evaluate target
    for the experiment's held-out val3 inter-SSL CSV. Returns
    {'fteval_csv': path or None, 'pred_val3': [dump paths]}: the ft_collect and
    pred_collect inputs.

    Mirrors register_finetune's grid walk. Predict inputs name each combo's
    best_ckpt.pt via the shared combo_out_dir join, so the finetune -> predict
    edges form structurally. Legacy s53/54 prediction dumps stay ad-hoc
    predict.py runs, not targets.
    """
    config_path = os.path.abspath(config_path)
    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    exp_dir = os.path.dirname(config_path)
    exp_name = os.path.basename(exp_dir)
    # The memmap roots (the data targets' declared outputs); the split subdirs
    # hang off these in the specs.
    pos_root = os.path.dirname(config['pos_data_train'])
    neg_root = os.path.dirname(config['neg_data_train'])
    # Optional per-experiment analysis knobs. natural_val3 switches the pred
    # targets' val3 dump to full rows at natural prevalence (the m6A path,
    # where AUPR must be commensurable with floor/reference numbers); absent
    # or false leaves the CpG specs byte-identical. replicate_preds registers
    # a pred target for every replicate (`_r<rep>` name suffix, the rep's own
    # leaf dir) instead of rep 0 only: the m6A endpoint (AUPR at natural
    # prevalence on full val3) lives in the dumps, not in fteval's balanced
    # rows, so its error bars need per-rep dumps (~68 MB each). The 5mC arms
    # leave it unset: their bars come from fteval's per-rep val3 AUROC, which
    # is prevalence-invariant. Neither knob touches fteval's inputs.
    # preds / fteval (default true) switch the two halves off entirely: a
    # recipe-selection grid is judged on its val2 trajectories, so it wants
    # neither 1600 dead pred targets nor a val3 eval of 1600 checkpoints
    # (which would also contaminate the endpoint split). collect (default
    # false) registers `collect_<exp>` instead: every run's results.csv ->
    # per-run trajectory metrics + curves parquets (scripts/grid_collect.py),
    # the grid's terminal target and its single analysis artifact.
    analysis_cfg = config.get('analysis') or {}
    natural_val3 = bool(analysis_cfg.get('natural_val3', False))
    replicate_preds = bool(analysis_cfg.get('replicate_preds', False))
    preds_on = bool(analysis_cfg.get('preds', True))
    fteval_on = bool(analysis_cfg.get('fteval', True))
    collect_on = bool(analysis_cfg.get('collect', False))

    # Mirrors register_finetune's rep and recipe loops so fteval's declared
    # inputs span every run. Rep-0 pred names and paths are byte-identical
    # whether or not replicate_preds is set; only rep > 0 is gated on it.
    reps_by_size = config.get('replicates_by_train_size') or {}
    recipes = expand_recipe_axes(config.get('recipe_axes'))

    combo_files, pred_val3 = [], []
    for arch_name in config['architectures']:
        for init_name in config['inits']:
            for recipe_name in recipes:
                recipe_part = f'_{recipe_name}' if recipe_name else ''
                for train_size in config['train_sizes']:
                    for rep in range(reps_by_size.get(train_size, 1)):
                        out_dir = combo_out_dir(exp_dir, init_name, arch_name, train_size,
                                                rep, recipe=recipe_name)
                        combo_files += [os.path.join(out_dir, 'results.csv'),
                                        os.path.join(out_dir, 'best_ckpt.pt')]
                        if not preds_on or (rep > 0 and not replicate_preds):
                            continue
                        rep_suffix = '' if rep == 0 else f'_r{rep}'
                        pred_val3.append(os.path.join(out_dir, 'preds_val3.parquet'))
                        gwf.target_from_template(
                            name=(f'pred_{exp_name}{recipe_part}_{init_name}_{arch_name}'
                                  f'_n{train_size}{rep_suffix}'),
                            template=templates.predict_combo(
                                out_dir=out_dir,
                                pos_root=pos_root,
                                neg_root=neg_root,
                                train_size=train_size,
                                group='analysis',
                                data_inputs=[pos_root, neg_root],
                                natural_val3=natural_val3,
                            ),
                        )

    if collect_on:
        register_collect(exp_name, exp_dir, combo_files, config)

    if not fteval_on:
        return {'fteval_csv': None, 'pred_val3': pred_val3}
    target = gwf.target_from_template(
        name=f'fteval_{exp_name}',
        template=templates.ft_evaluate(
            exp_dir=exp_dir,
            combo_files=combo_files,
            pos_root=pos_root,
            neg_root=neg_root,
            group='analysis',
            data_inputs=[pos_root, neg_root],
        ),
    )
    return {'fteval_csv': target.outputs[0], 'pred_val3': pred_val3}


# GenomeDK's sbatch cli_filter (lua) refuses a job that declares more than
# 1000 dependencies, and gwf hands every in-flight dependency to sbatch as an
# `afterok` job id. Seen 2026-09-04 when the 1600-run recipe grid's collect
# target was submitted: the runs went in, the collector was rejected.
MAX_SLURM_DEPS = 1000

# Every collector's final parquet, as (target name, path): the inputs of
# `collect_all` (REPORT section). Appended where each collector is registered,
# so a new collector joins the umbrella and INDEX.md with no edit there.
COLLECTED_PARQUETS = []


def register_collect(exp_name, exp_dir, combo_files, config):
    """`collect_<exp>`: the experiment's results.csv files -> runs/curves
    parquets in data/02_analysis (templates.grid_collect). A grid with more
    runs than MAX_SLURM_DEPS is collected per arch (`collect_<exp>_<arch>`,
    each depending on its own runs) and `collect_<exp>` becomes the merge of
    those shards, so no job declares more than an arch's worth of
    dependencies and the per-arch parquet is available as soon as that arch
    lands. Small experiments keep the single target."""
    out_runs = templates.abs_path(f'data/02_analysis/{exp_name}_runs.parquet')
    out_curves = templates.abs_path(f'data/02_analysis/{exp_name}_curves.parquet')
    result_csvs = [f for f in combo_files if f.endswith('results.csv')]
    COLLECTED_PARQUETS.extend([(f'collect_{exp_name}', out_runs), (f'collect_{exp_name}', out_curves)])
    if len(result_csvs) <= MAX_SLURM_DEPS:
        gwf.target_from_template(
            name=f'collect_{exp_name}',
            template=templates.grid_collect(
                exp_dir=exp_dir, result_csvs=result_csvs,
                out_runs=out_runs, out_curves=out_curves, group='analysis'),
        )
        return

    # The arch is the path component right above the leaf; combo_out_dir puts
    # it there in both the recipe and the recipe-less layout.
    by_arch = {}
    for f in result_csvs:
        by_arch.setdefault(os.path.basename(os.path.dirname(os.path.dirname(f))), []).append(f)
    shard_runs, shard_curves = [], []
    for arch_name, files in by_arch.items():
        if len(files) > MAX_SLURM_DEPS:
            raise ValueError(f'{exp_name}: arch {arch_name} has {len(files)} runs, above the '
                             f'{MAX_SLURM_DEPS}-dependency Slurm cap; split the collect further')
        runs_p = templates.abs_path(f'data/02_analysis/{exp_name}_{arch_name}_runs.parquet')
        curves_p = templates.abs_path(f'data/02_analysis/{exp_name}_{arch_name}_curves.parquet')
        gwf.target_from_template(
            name=f'collect_{exp_name}_{arch_name}',
            template=templates.grid_collect(
                exp_dir=exp_dir, result_csvs=files, out_runs=runs_p, out_curves=curves_p,
                group='analysis', arch=arch_name),
        )
        shard_runs.append(runs_p)
        shard_curves.append(curves_p)
    gwf.target_from_template(
        name=f'collect_{exp_name}',
        template=templates.grid_merge(
            shard_runs=shard_runs, shard_curves=shard_curves,
            out_runs=out_runs, out_curves=out_curves, group='analysis'),
    )


def register_ssl(config_path):
    """Register one multi-GPU SSL pretraining target for `config_path`.

    Target name: `ssl_<grid>_<leaf>` when the experiment dir sits in a numbered SSL
    grid directory (scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8 ->
    ssl_64_size_d768_L8), else `ssl_<leaf>`; the target then says which pretraining
    series it belongs to and the same leaf in two grids cannot collide.
    """
    config_path = os.path.abspath(config_path)
    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    exp_dir = os.path.dirname(config_path)
    grid = re.match(r'ssl_(\d+)_', os.path.basename(os.path.dirname(exp_dir)))
    prefix = f'ssl_{grid.group(1)}_' if grid else 'ssl_'
    gwf.target_from_template(
        name=prefix + templates.sanitize(os.path.basename(exp_dir)),
        template=templates.ssl_pretrain(exp_dir, config, group='ssl'),
    )


############################# REGISTRATION #####################################

for _name, _data in CONFIG['datasets'].items():
    register_dataset(_name, _data)

for _name, _data in CONFIG.get('datasets_v3', {}).items():
    register_dataset(_name, _data, zarr_template=templates.zarr_conversion_v3)

for _name, _data in CONFIG.get('tissue_datasets', {}).items():
    register_tissue_dataset(_name, _data)

for _name, _data in CONFIG.get('m6a_datasets', {}).items():
    register_m6a_dataset(_name, _data)

# Fine-tune combos first; each experiment reports the encoders it needs reprobed.
# setdefault dedups across experiments, first one wins.
_needs_reprobe = {}
for _cfg in FINETUNE_EXPERIMENTS:
    for _ssl_dir, _ssl_cfg in register_finetune(templates.abs_path(_cfg)).items():
        _needs_reprobe.setdefault(_ssl_dir, _ssl_cfg)

for _ssl_dir, _ssl_cfg in _needs_reprobe.items():
    register_reprobe(_ssl_dir, _ssl_cfg)

# Analysis half: prediction dumps + the held-out val3 eval, per experiment.
# Each experiment that keeps its fteval contributes its CSV to ft_collect;
# each experiment with pred targets contributes its dumps to pred_collect.
_eval_csvs, _pred_exps, _pred_files = [], [], []
for _cfg in FINETUNE_EXPERIMENTS:
    _exp_dir = os.path.dirname(templates.abs_path(_cfg))
    _reg = register_analysis(templates.abs_path(_cfg))
    if _reg['fteval_csv']:
        _eval_csvs.append((os.path.basename(_exp_dir), _reg['fteval_csv']))
    if _reg['pred_val3']:
        _pred_exps.append((os.path.basename(_exp_dir), _exp_dir))
        _pred_files += _reg['pred_val3']

# The pred-side analysis interface: every prediction dump's endpoint metrics
# (AUPR / AUROC at the dump's prevalence) in one parquet, with provenance.
# The m6A endpoint figures read this, not the dumps. Same Slurm dependency
# cap as the grid collectors; shard per experiment if it is ever exceeded.
if len(_pred_files) > MAX_SLURM_DEPS:
    raise ValueError(f'pred_collect would declare {len(_pred_files)} dependencies, above the '
                     f'{MAX_SLURM_DEPS} cap: shard it per experiment')
gwf.target_from_template(
    name='pred_collect',
    template=templates.pred_collect(
        exp_dirs=_pred_exps,
        pred_files=_pred_files,
        out_parquet=templates.abs_path('data/02_analysis/pred_metrics.parquet'),
        group='analysis',
    ),
)
COLLECTED_PARQUETS.append(('pred_collect', templates.abs_path('data/02_analysis/pred_metrics.parquet')))

# The analysis interface: every experiment's fteval CSV joined into one parquet
# (one row per experiment x init x arch x size x rep). Registry-driven off
# FINETUNE_EXPERIMENTS, so a new experiment joins the parquet with no edit here.
gwf.target_from_template(
    name='ft_collect',
    template=templates.ft_collect(
        eval_csvs=_eval_csvs,
        out_parquet=templates.abs_path('data/02_analysis/ft_metrics.parquet'),
        group='analysis',
    ),
)
COLLECTED_PARQUETS.append(('ft_collect', templates.abs_path('data/02_analysis/ft_metrics.parquet')))

for _cfg in SSL_EXPERIMENTS:
    register_ssl(templates.abs_path(_cfg))


############################# REPORT ##########################################
# The manuscript layer (docs/adding_experiments.md, Report). Three collectors
# feed the parquets that report/ reads alongside ft_collect, pred_collect and
# collect_<exp>; REPORT_ITEMS (scripts/utils/report_items.py) is one target per
# figure or table; `report` writes MANIFEST.json over every renderer output.
# `gwf run report` rebuilds exactly the stale set. Inputs are declared as files
# (a directory's mtime ignores changes inside it), globbed at definition time,
# so a new milestone or shard is seen on the next gwf invocation.

SSL_REPORT_RUNS = [  # (arch, run dir); a repeated arch lists its segments in training order
    ('d128_L4', 'scripts/experiments/ssl_58_autoencoder_grid/size_d128_L4_long'),
    ('d256_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d256_L8_long'),
    ('d512_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d512_L8_long'),
    ('d768_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long'),
    ('d1024_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d1024_L8'),
    ('d1024_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d1024_L8_long'),
]
SSL_LOGS = 'archive/training_logs/ssl'
SSL_CURVE_RUNS = [  # (family, arch, run dir): the report's encoders and the same recipe on the corrected corpus
    ('ssl_58', 'd128_L4', 'scripts/experiments/ssl_58_autoencoder_grid/size_d128_L4_long'),
    ('ssl_58', 'd256_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d256_L8_long'),
    ('ssl_58', 'd512_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d512_L8_long'),
    ('ssl_58', 'd768_L8', 'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long'),
    ('ssl_64', 'd128_L4', 'scripts/experiments/ssl_64_autoencoder_indexed/size_d128_L4'),
    ('ssl_64', 'd256_L8', 'scripts/experiments/ssl_64_autoencoder_indexed/size_d256_L8'),
    ('ssl_64', 'd512_L8', 'scripts/experiments/ssl_64_autoencoder_indexed/size_d512_L8'),
    ('ssl_64', 'd768_L8', 'scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8'),
]
SSL_CURVE_LOGS = {'ssl_58': SSL_LOGS, 'ssl_64': 'training_logs/ssl'}  # TensorBoard root per family
DATASET_INVENTORY = {  # NAME = <dataset>[.<class>], as scripts/dataset_inventory.py items are keyed
    'bams': [('pretraining', 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam'),
             ('5mC.pos', 'data/00_raw/labeled/methylated_hifi_reads.bam'),
             ('5mC.neg', 'data/00_raw/labeled/unmethylated_hifi_reads.bam')],
    'memmaps': [('pretraining', 'data/01_processed/ssl_sets/yoran_raw.memmap'),
                ('5mC.pos', 'data/01_processed/val_sets/cpg_pos_v3.memmap'),  # corrected store (docs/indexing_bug_v3.md); v2 rows, order and split
                ('5mC.neg', 'data/01_processed/val_sets/cpg_neg_v3.memmap'),
                ('m6A', 'data/01_processed/val_sets/m6a_2_2.memmap')],
    'uniform': ['pretraining'],
    'zarrs': [('pretraining', 'data/01_processed/ssl_sets/yoran.zarr'),  # the store yoran_raw.memmap was tiled from
              ('5mC.pos', 'data/01_processed/ssl_sets/cpg_pos.zarr'),
              ('5mC.neg', 'data/01_processed/ssl_sets/cpg_neg.zarr')],
    # The pretraining zarr tiled as its memmap (2026-10-13): the memmap is a
    # prefix (its conversion job hit the 18 h walltime, .gwf/logs/yoran_to_memmap_raw.stderr)
    # and ssl_58 started on an earlier prefix still, so ST3 maps the logged
    # segment count to the reads it covered.
    'tilings': ['pretraining'],
    'partitions': [('m6A', 'data/01_processed/val_sets/m6a_2_2.memmap/partition.csv')],
}


def _ssl_report_inputs():
    """The files ssl_collect reads, per run: config, slurm logs, probe csv, every
    step checkpoint (their mtimes are the timing data) and the event files."""
    files = []
    for _, d in SSL_REPORT_RUNS:
        d = templates.abs_path(d)
        with open(os.path.join(d, 'config.yaml')) as fh:
            exp_name = yaml.safe_load(fh)['experiment_name']
        files += [os.path.join(d, 'config.yaml'), os.path.join(d, 'probe_history_val1.csv')]
        files += sorted(glob.glob(os.path.join(d, '[0-9]*.out')))
        files += sorted(glob.glob(os.path.join(d, 'checkpoints', 'step_*.pt')))
        files += sorted(glob.glob(os.path.join(templates.abs_path(SSL_LOGS), exp_name, 'events.out.tfevents.*')))
    return files


def _inventory_inputs(inv):
    """The BAMs, every schema.json, the zarr metadata files, the partition csv and
    the directories holding shards (shard_00000.npy at depth 0, 1 or 2)."""
    files = [templates.abs_path(p) for _, p in inv['bams']] + [templates.abs_path(p) for _, p in inv['partitions']]
    for _, root in inv['memmaps']:
        root = templates.abs_path(root)
        files += sorted(glob.glob(os.path.join(root, '**', 'schema.json'), recursive=True))
        files += sorted({os.path.dirname(f) for depth in ('', '*', '*/*')
                         for f in glob.glob(os.path.join(root, depth, 'shard_00000.npy'))})
    for _, z in inv['zarrs']:
        z = templates.abs_path(z)
        files += [os.path.join(z, 'zarr.json'), os.path.join(z, 'indptr', 'zarr.json'), os.path.join(z, 'data', 'zarr.json')]
    return files


gwf.target_from_template(
    name='ssl_collect',
    template=templates.ssl_collect(
        runs=[(a, templates.abs_path(d)) for a, d in SSL_REPORT_RUNS],
        logs_root=templates.abs_path(SSL_LOGS),
        inputs=_ssl_report_inputs(),
        outputs=[templates.abs_path(f'data/02_analysis/{n}.parquet') for n in ('ssl_runs', 'ssl_probe_curves', 'ssl_attempts')],
        group='analysis',
    ),
)
COLLECTED_PARQUETS.extend(('ssl_collect', templates.abs_path(f'data/02_analysis/{n}.parquet'))
                          for n in ('ssl_runs', 'ssl_probe_curves', 'ssl_attempts'))


def _ssl_curve_inputs():
    """The files ssl_curves_collect reads, per run: config.yaml (its experiment_name
    names the event directory) and every event file there, one per slurm attempt."""
    files = []
    for family, _, d in SSL_CURVE_RUNS:
        d = templates.abs_path(d)
        with open(os.path.join(d, 'config.yaml')) as fh:
            exp_name = yaml.safe_load(fh)['experiment_name']
        files.append(os.path.join(d, 'config.yaml'))
        files += sorted(glob.glob(os.path.join(templates.abs_path(SSL_CURVE_LOGS[family]), exp_name, 'events.out.tfevents.*')))
    return files


gwf.target_from_template(
    name='ssl_curves_collect',
    template=templates.ssl_curves_collect(
        runs=[(f, a, templates.abs_path(d)) for f, a, d in SSL_CURVE_RUNS],
        logs={f: templates.abs_path(r) for f, r in SSL_CURVE_LOGS.items()},
        probe_family='ssl_64',
        inputs=_ssl_curve_inputs(),
        outputs=[templates.abs_path(f'data/02_analysis/{n}.parquet')
                 for n in ('ssl_loss_curves', 'ssl_loss_milestones', 'ssl64_probe_curves')],
        group='analysis',
    ),
)
COLLECTED_PARQUETS.extend(('ssl_curves_collect', templates.abs_path(f'data/02_analysis/{n}.parquet'))
                          for n in ('ssl_loss_curves', 'ssl_loss_milestones', 'ssl64_probe_curves'))

gwf.target_from_template(
    name='dataset_inventory',
    template=templates.dataset_inventory(
        bams=[(n, templates.abs_path(p)) for n, p in DATASET_INVENTORY['bams']],
        memmaps=[(n, templates.abs_path(p)) for n, p in DATASET_INVENTORY['memmaps']],
        uniform=DATASET_INVENTORY['uniform'],
        zarrs=[(n, templates.abs_path(p)) for n, p in DATASET_INVENTORY['zarrs']],
        partitions=[(n, templates.abs_path(p)) for n, p in DATASET_INVENTORY['partitions']],
        tilings=DATASET_INVENTORY['tilings'],
        inputs=_inventory_inputs(DATASET_INVENTORY),
        out_parquet=templates.abs_path('data/02_analysis/datasets.parquet'),
        group='analysis',
    ),
)
COLLECTED_PARQUETS.append(('dataset_inventory', templates.abs_path('data/02_analysis/datasets.parquet')))

# Anchor: the 5mC no-model IPD floor on the corrected store (analysis/5mc_ipd_floor_v3),
# read by fig1c, fig2 and st4. A gwf target so the number the figures draw is
# produced by the DAG, never by a by-hand run (CLAUDE.md rule 8). Inputs are the
# val3 shard files and schema of both class roots (files, never directories:
# a directory's mtime ignores changes inside it); the script writes beside itself.
gwf.target_from_template(
    name='anchor_5mc_ipd_floor_v3',
    template=templates.report_script(
        script=templates.abs_path('analysis/5mc_ipd_floor_v3/plot.py'),
        inputs=sorted(f for c in ('pos', 'neg') for f in
                      glob.glob(templates.abs_path(f'data/01_processed/val_sets/cpg_{c}_v3.memmap/val3/shard_*.npy'))
                      + [templates.abs_path(f'data/01_processed/val_sets/cpg_{c}_v3.memmap/val3/schema.json')]),
        outputs=[templates.abs_path(f'analysis/5mc_ipd_floor_v3/{f}')
                 for f in ('stats.json', '5mc_ipd_floor_v3.svg', '5mc_ipd_floor_v3.png')],
        group='analysis',
        options={'cores': 2, 'memory': '16gb', 'walltime': '02:00:00'},
    ),
)

# Diagnostics on the m6A benchmark as gwf targets (CLAUDE.md rule 8), two bare
# scripts per folder: check.py measures and writes stats beside itself, plot.py
# draws from those files only. Inputs are files: the store's sentinel
# (partition.csv), the sidecar that maps shard rows to source rows, the source's
# strand and fiber arrays, the dumps read row by row.
#   m6a_strand_view_alignment: are both strand populations of the m6A store one
#       of the two physical views (the twin of analysis/strand_view_alignment)?
#   m6a_prob_saturation: is the collected m6A AUPR lowered by ties in the
#       float32 prob column of the dumps?
_M6A_STORE = 'data/01_processed/val_sets/m6a_2_2.memmap'
_M6A_SOURCE = 'data/00_raw/labeled/m6a/PS00109_2_npy'
_M6A_VIEW_CELLS = [f'{exp}/{init}/d768_L8/n{n}' for exp, init, n in (
    ('m6a_stable_joint', 'random', 1000), ('m6a_frozen_full', 'random', 1000),
    ('m6a_frozen_full', 'ssl_58_best', 1000), ('m6a_stable_joint', 'ssl_58_best', 1000),
    ('m6a_stable_joint', 'random', 8000000), ('m6a_frozen_full', 'ssl_58_best', 8000000),
    ('m6a_stable_joint', 'ssl_58_best', 8000000))]
gwf.target_from_template(
    name='analysis_m6a_strand_view_alignment',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_strand_view_alignment/check.py'),
        inputs=[templates.abs_path(p) for p in
                [f'{_M6A_STORE}/partition.csv', f'{_M6A_STORE}/reference_scores.parquet',
                 f'{_M6A_SOURCE}/strands.npy', f'{_M6A_SOURCE}/fibers.npy']
                + [f'scripts/experiments/{c}/preds_val3.parquet' for c in _M6A_VIEW_CELLS]],
        outputs=[templates.abs_path(f'analysis/m6a_strand_view_alignment/{f}')
                 for f in ('stats.json', 'per_fiber.parquet')],
        group='analysis',
        options={'cores': 4, 'memory': '32gb', 'walltime': '01:00:00'},
    ),
)
gwf.target_from_template(
    name='analysis_m6a_strand_view_alignment_plot',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_strand_view_alignment/plot.py'),
        inputs=[templates.abs_path(p) for p in
                ('analysis/m6a_strand_view_alignment/stats.json', 'analysis/m6a_strand_view_alignment/per_fiber.parquet',
                 'analysis/strand_view_alignment/stats_v3.json')],
        outputs=[templates.abs_path(f'analysis/m6a_strand_view_alignment/m6a_strand_view_alignment.{e}')
                 for e in ('png', 'svg')],
        group='analysis',
    ),
)
gwf.target_from_template(
    name='analysis_m6a_prob_saturation',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_prob_saturation/check.py'),
        inputs=[templates.abs_path('data/02_analysis/pred_metrics.parquet')],
        outputs=[templates.abs_path(f'analysis/m6a_prob_saturation/{f}') for f in ('saturation.parquet', 'stats.json')],
        group='analysis',
        options={'cores': 8, 'memory': '32gb', 'walltime': '01:00:00'},
    ),
)
gwf.target_from_template(
    name='analysis_m6a_prob_saturation_plot',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_prob_saturation/plot.py'),
        inputs=[templates.abs_path('analysis/m6a_prob_saturation/saturation.parquet')],
        outputs=[templates.abs_path(f'analysis/m6a_prob_saturation/m6a_prob_saturation.{e}') for e in ('png', 'svg')],
        group='analysis',
    ),
)

# The 5mC twin of the strand-view check: CpG windows and pretraining segments,
# old build beside corrected build (the old stores are the defective case).
# Its stats.json and the m6A one are the two anchors of the supplement item
# s5_strand_views (scripts/utils/report_items.py), so these targets must exist
# whenever that item is registered. Inputs: the first shard of each store and
# the d768 rep-0 dumps of both store generations.
_5MC_VIEW_SHARDS = [f'data/01_processed/{s}/shard_00000.npy' for s in (
    'val_sets/cpg_neg_v2.memmap/train', 'val_sets/cpg_neg_v3.memmap/train',
    'ssl_sets/yoran_raw.memmap', 'ssl_sets/yoran_raw_v3.memmap')]
_5MC_VIEW_CELLS = [f'{exp}{gen}/{init}/d768_L8/n{n}' for gen in ('', '_cpgv3') for exp, init, n in (
    ('finetune_stable_joint', 'random', 1000), ('finetune_frozen_full', 'ssl_58_best', 1000),
    ('finetune_stable_joint', 'ssl_58_best', 1000), ('finetune_stable_joint', 'random', 8000000),
    ('finetune_stable_joint', 'ssl_58_best', 8000000))]
gwf.target_from_template(
    name='analysis_5mc_strand_view_alignment',
    template=templates.report_script(
        script=templates.abs_path('analysis/5mc_strand_view_alignment/check.py'),
        inputs=[templates.abs_path(p) for p in
                _5MC_VIEW_SHARDS + [f'scripts/experiments/{c}/preds_val3.parquet' for c in _5MC_VIEW_CELLS]],
        outputs=[templates.abs_path(f'analysis/5mc_strand_view_alignment/{f}')
                 for f in ('stats.json', 'per_segment.parquet')],
        group='analysis',
        options={'cores': 4, 'memory': '32gb', 'walltime': '01:00:00'},
    ),
)
gwf.target_from_template(
    name='analysis_5mc_strand_view_alignment_plot',
    template=templates.report_script(
        script=templates.abs_path('analysis/5mc_strand_view_alignment/plot.py'),
        inputs=[templates.abs_path(f'analysis/5mc_strand_view_alignment/{f}') for f in ('stats.json', 'per_segment.parquet')],
        outputs=[templates.abs_path(f'analysis/5mc_strand_view_alignment/5mc_strand_view_alignment.{e}')
                 for e in ('png', 'svg')],
        group='analysis',
    ),
)

# The probe's label budget (analysis/5mc_probe_label_budget): does a probe on
# 5,000 or 10,000 windows per class select the pretraining checkpoint that the
# probe on 250,000 per class selects, on the corrected store? check.py runs once
# per width on one L40S (gpu-short, 2 h cap) over a grid of that width's ssl_58
# milestones and writes probe_<arch>.parquet; plot.py reads the four and writes
# stats.json and the figure. Inputs: the four shards the probe rows come from
# (the first of train and val1 per class); the milestones are named in check.py.
_PROBE_BUDGET = 'analysis/5mc_probe_label_budget'
_PROBE_BUDGET_ARCHS = ('d128_L4', 'd256_L8', 'd512_L8', 'd768_L8')
for _arch in _PROBE_BUDGET_ARCHS:
    gwf.target_from_template(
        name=f'analysis_5mc_probe_label_budget_{_arch}',
        template=templates.report_script(
            script=templates.abs_path(f'{_PROBE_BUDGET}/check.py'),
            arg=_arch,
            inputs=[templates.abs_path(f'data/01_processed/val_sets/cpg_{c}_v3.memmap/{s}/shard_00000.npy')
                    for c in ('pos', 'neg') for s in ('train', 'val1')],
            outputs=[templates.abs_path(f'{_PROBE_BUDGET}/probe_{_arch}.parquet')],
            group='analysis',
            options=templates.gpu_options({'cores': 4, 'memory': '32gb', 'walltime': '02:00:00', 'partition': 'gpu-short'}),
        ),
    )
gwf.target_from_template(
    name='analysis_5mc_probe_label_budget_plot',
    template=templates.report_script(
        script=templates.abs_path(f'{_PROBE_BUDGET}/plot.py'),
        inputs=[templates.abs_path(f'{_PROBE_BUDGET}/probe_{a}.parquet') for a in _PROBE_BUDGET_ARCHS],
        outputs=[templates.abs_path(f'{_PROBE_BUDGET}/{f}')
                 for f in ('stats.json', '5mc_probe_label_budget.png', '5mc_probe_label_budget.svg')],
        group='analysis',
    ),
)

# Budgeted checkpoint selection, pilot (analysis/5mc_budgeted_selection_pilot): at d768 and
# 1,000 labels, what does a val2 chunk the size of the train chunk select, and what does it
# cost on val3? run.py trains one (series, replicate) on one L40S along the main arm's own
# trajectory (same config, chunk, seed, batch stream), evaluates every eval point on the
# million val2 rows and on the 1,000-row mirror chunk, and scores the checkpoint of each
# rule on val3 in-script; plot.py reads the 15 json files and writes stats.json and the
# figure. Nothing reaches a collector. Plan: ~/.claude/plans/ameliorate-pretraining-budget.md.
_PILOT = 'analysis/5mc_budgeted_selection_pilot'
_PILOT_SERIES = ('stable_random', 'stable_ssl', 'frozen_ssl')
_PILOT_REPS = range(5)
_PILOT_CKPT = 'scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long/checkpoints/step_3520000.pt'
_PILOT_SHARDS = [f'data/01_processed/val_sets/cpg_{c}_v3.memmap/{s}/shard_00000.npy'
                 for c in ('pos', 'neg') for s in ('train', 'val2', 'val3')]
for _series in _PILOT_SERIES:
    for _rep in _PILOT_REPS:
        gwf.target_from_template(
            name=f'analysis_5mc_budgeted_selection_pilot_{_series}_r{_rep}',
            template=templates.report_script(
                script=templates.abs_path(f'{_PILOT}/run.py'),
                arg=f'{_series}_r{_rep}',
                inputs=[templates.abs_path(p) for p in _PILOT_SHARDS + ([_PILOT_CKPT] if 'ssl' in _series else [])],
                outputs=[templates.abs_path(f'{_PILOT}/runs/{_series}_r{_rep}.json')],
                group='analysis',
                options=templates.gpu_options({'cores': 4, 'memory': '32gb', 'walltime': '01:00:00', 'partition': 'gpu-short'}),
            ),
        )
gwf.target_from_template(
    name='analysis_5mc_budgeted_selection_pilot_plot',
    template=templates.report_script(
        script=templates.abs_path(f'{_PILOT}/plot.py'),
        inputs=[templates.abs_path(f'{_PILOT}/runs/{s}_r{r}.json') for s in _PILOT_SERIES for r in _PILOT_REPS]
               + [templates.abs_path(p) for p in ('data/02_analysis/ft_metrics.parquet',
                                                  'data/02_analysis/finetune_stable_joint_cpgv3_curves.parquet',
                                                  'data/02_analysis/finetune_frozen_full_cpgv3_curves.parquet')],
        outputs=[templates.abs_path(f'{_PILOT}/{f}')
                 for f in ('stats.json', '5mc_budgeted_selection_pilot.png', '5mc_budgeted_selection_pilot.svg')],
        group='analysis',
    ),
)

# The analysis interface's own terminal target: every collector's parquet is
# an input, INDEX.md beside them is the output. `gwf run report collect_all`
# is the standing pair: the manuscript, and everything by-hand analysis reads.
gwf.target_from_template(
    name='collect_all',
    template=templates.collect_index(
        parquets=COLLECTED_PARQUETS,
        out_md=templates.abs_path('data/02_analysis/INDEX.md'),
        group='analysis',
    ),
)

def _bare_module(path):
    """The constants of a bare script whose body sits under a __main__ guard: a run list that exists once."""
    spec = importlib.util.spec_from_file_location(path.replace('/', '_').removesuffix('.py'), templates.abs_path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# S12 collector: the in-training probe of every archived pretraining run behind the
# SSL family comparison (report/supplement/ssl_families), from the TensorBoard event
# files into a parquet BESIDE the figure, not under data/02_analysis: a figure's
# intermediate lives in its own folder (decided 2026-10-08). The run list is the
# collector's own RUNS constant, imported here so it exists once (its tensorboard
# import sits inside the reader, so the import is cheap in the gwf env). Inputs are
# each run's hparams.yaml and event files; about 20 GB read at faststorage speed.
_S12 = _bare_module('report/supplement/ssl_families/collect.py')
gwf.target_from_template(
    name='s12_ssl_families_collect',
    template=templates.report_script(
        script=templates.abs_path('report/supplement/ssl_families/collect.py'),
        inputs=[f for _, run in _S12.RUNS for f in
                [os.path.join(_S12.LOGS, run, 'hparams.yaml')]
                + sorted(glob.glob(os.path.join(_S12.LOGS, run, 'events.out.tfevents.*')))],
        outputs=[templates.abs_path('report/supplement/ssl_families/probe.parquet')],
        group='report',
        options={'cores': 2, 'memory': '16gb', 'walltime': '03:00:00'},
    ),
)

for _name, _item in REPORT_ITEMS.items():
    gwf.target_from_template(
        name=_name,
        template=templates.report_script(
            script=templates.abs_path(_item['script']),
            inputs=[templates.abs_path(p) for p in _item['inputs']],
            outputs=[templates.abs_path(p) for p in _item['outputs']],
            group='report',
            options=_item.get('options'),  # only the figures that compute from shards ask for more than REPORT_OPTIONS
        ),
    )

gwf.target_from_template(
    name='report',
    template=templates.report_manifest(
        item_outputs=[templates.abs_path(p) for p in all_outputs()],
        out_json=templates.abs_path(MANIFEST),
        group='report',
    ),
)


############################# SMOKE TARGETS ####################################
# One-off scaffolding from the original ob007 bring-up: a norm-stats injection
# and a 30-shard memmap + its validation. Not part of any dataset's pipeline --
# kept because they are the cheapest way to exercise the chain end to end.

_ob007_zarr = CONFIG['datasets']['ob007']['zarr']

gwf.target_from_template(
    name='stats_test',
    template=templates.inject_norm_stats(
        zarr_path=_ob007_zarr,
        chunk_stride=CONFIG['stats']['chunk_stride'],
        idx_stride=CONFIG['stats']['idx_stride'],
        num_threads=CONFIG['stats']['num_threads'],
        group='data',
    ),
)

_test_memmap = gwf.target_from_template(
    name='zarr_to_memmap_test',
    template=templates.memmap_conversion(
        zarr_path=_ob007_zarr,
        output_path='data/01_processed/ssl_sets/ob007_test.memmap',
        config_path=CONFIG['data_config'],
        shards=30,
        context=4096,
        shard_size=16384,
        fwd_features=['seq', 'fi', 'fp'],
        rev_features=['seq', 'ri', 'rp'],
        reverse_complement=True,
        profile=True,
        normalize=True,
        group='data',
    ),
)

gwf.target_from_template(
    name='validate_memmap_test',
    template=templates.validate_memmap(
        memmap_path=_test_memmap.outputs['out_file'],
        config_path=CONFIG['data_config'],
        group='data',
    ),
)


############################# PARTITION RE-CHECK ###############################
# Diagnostic for the 2026-08-14 four-way CpG memmap rebuild: re-probe a single
# frozen ssl_58 milestone (the d768 auto_best winner, step_3520000, symlinked
# into the experiment dir) against the regenerated train/val1 partition and
# compare with its probe_history_val1.csv row (top1 0.713256 / auroc 0.790928;
# the probe fit is unseeded, so within ~0.01 passes). Unlike the sweep reprobe
# targets, whose curves predate the rebuild by design, this one declares the
# rebuilt memmap roots as inputs. See the experiment dir's README.md.

_pos_root = CONFIG['datasets']['cpg_pos']['memmap']
_neg_root = CONFIG['datasets']['cpg_neg']['memmap']

gwf.target_from_template(
    name='partition_reprobe_test_1',
    template=templates.reprobe(
        ssl_dir_abs=templates.abs_path('scripts/experiments/partition_reprobe_test_1'),
        pos_train=os.path.join(_pos_root, 'train'),
        neg_train=os.path.join(_neg_root, 'train'),
        pos_val1=os.path.join(_pos_root, 'val1'),
        neg_val1=os.path.join(_neg_root, 'val1'),
        # gpu-short: L40S node gn-1001, 2h partition cap. The probe underuses a
        # GPU, so it should not occupy an H200; gpu-l40s (gn-1002) is typically
        # deep-queued, gpu-short schedules immediately.
        resources={'walltime': '01:00:00', 'partition': 'gpu-short'},
        out_csv='probe_recheck.csv',
        extra_inputs=[_pos_root, _neg_root],
        group='data',
    ),
)
