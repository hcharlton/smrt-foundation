"""The smrt-foundation gwf workflow: one DAG for the data pipeline, the pretraining runs, fine-tuning
and the collected tables, on GenomeDK.

This file is the wiring; `templates.py` holds how each kind of target runs. The fine-tuning experiments
are not listed here: they are the registry `EXPERIMENTS` of smrt_foundation/config.py, and this file
registers one target per run of it.

    conda activate smrt-foundation      # the environment with gwf
    gwf status -f summary               # state counts
    gwf status -g cpg_finetune          # one experiment; groups: data, ssl, <experiment>, gates, finetune, analysis, report
    gwf run <target> [<target> ...]     # submit targets by name; gwf chains what they still need
    gwf -v debug run -d <target>        # dry run

    partitions                          the label blocks of every run; completed before the first run
    ft_<experiment>_<arch>_<init>_n<rung>_r<rep>    one run: trains, selects, scores, writes its tables
    done_<experiment>_<arch>            a gate: completes when every run of one experiment and width has
    ft_collect                          the four tables of every run, each as one file for the report
    collect_all                         every collected parquet and its index
    report                              every figure and table under report/, then report/MANIFEST.json

To add a dataset, add an entry to CONFIG['datasets']. To add a fine-tuning experiment, add an entry to
EXPERIMENTS in smrt_foundation/config.py. To add a figure or a table, add an entry to REPORT_ITEMS in
scripts/utils/report_items.py.
"""
import glob
import os
import re

import numpy as np
import yaml
from gwf import AnonymousTarget, Workflow

import templates
from scripts.utils.report_items import MANIFEST, REPORT_ITEMS, all_outputs
from smrt_foundation import chunks, config


############################# CONFIG ###########################################

# Site-specific values, GenomeDK by default: the Slurm account every job is billed to, and the checkout of
# train-m6A-calling (Zenodo 7809229) that ships the fibertools reference CNN. On another cluster, set the
# two environment variables instead of editing this file.
SLURM_ACCOUNT = os.environ.get('SMRT_SLURM_ACCOUNT', 'mutationalscanning')
M6A_REFERENCE = os.environ.get(
    'SMRT_M6A_REFERENCE', '/faststorage/project/mutationalscanning/Workspaces/chcharlton/train-m6A-calling')

# Add more dataset entries here and they'll get processed automatically.
CONFIG = {
    'data_config': 'configs/data.yaml',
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
    # Stores the DAG still builds. Everything the manuscript trains and evaluates on:
    # the two CpG libraries (zarr by the original writer, which is correct for unaligned
    # BAMs; windows by the v3 writer, scripts/readme.md defect A) and the native-
    # oriented rebuild of the pretraining corpus (defects B and C). The superseded stores
    # (the other aligned libraries, the first builds of the corpus and of the CpG windows,
    # the two-strand and quality-filtered variants, the subset fixtures) are frozen
    # artifacts on disk with no producer and no reader here (retired 2026-10-16 and
    # 2026-11-19; archive/README.md at the git tag archive-part-a).
    'datasets': {
        'cpg_pos': {
            'bam': 'data/00_raw/labeled/methylated_hifi_reads.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_pos.zarr',
            'zarr_template': templates.zarr_conversion,   # the original writer: correct for an unaligned BAM
            'memmap_v3': 'data/01_processed/val_sets/cpg_pos_v3.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        'cpg_neg': {
            'bam': 'data/00_raw/labeled/unmethylated_hifi_reads.bam',
            'zarr': 'data/01_processed/ssl_sets/cpg_neg.zarr',
            'zarr_template': templates.zarr_conversion,   # the original writer: correct for an unaligned BAM
            'memmap_v3': 'data/01_processed/val_sets/cpg_neg_v3.memmap',
            'optional_tags': [],
            'n_reads': 0,
        },
        # Native-oriented rebuild of the aligned pretraining BAM through
        # `scripts.bam_to_zarr_v3` (the zarr_template key selects the writer), then the
        # v3 SSL memmap and its pair-val set. ssl_64 trained on it.
        'yoran_v3': {
            'bam': 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam',
            'zarr': 'data/01_processed/ssl_sets/yoran_v3.zarr',
            'zarr_template': templates.zarr_conversion_v3,
            'memmap_raw_v3': 'data/01_processed/ssl_sets/yoran_raw_v3.memmap',
            'ssl_pair_val_v3': 'data/01_processed/val_sets/ssl_pair_val_yoran_v3.memmap',
            'optional_tags': ['sm', 'sx'],
            'n_reads': 0,
        },
    },
    # Fiberseq m6A datasets (train-m6A-calling / Zenodo 7809229), converted
    # from the unpacked npy dirs by `scripts/npy_to_m6a_memmap.py` under a
    # fiber-level split, then verified row-for-row by the reverse-translation
    # audit. Sources NOT converted, and why (all verified 2026-08-26):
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
            'reference_model': f'{M6A_REFERENCE}/paper_v1/models/m6A_2_2_semi_supervised_cnn.best.torch.pickle.pt',
            'reference_precision_table': f'{M6A_REFERENCE}/paper_v1/results/semi_2_2_score_precision.tsv',
        },
    },
}

# The pretraining runs whose milestones the fine-tuning runs load, one multi-GPU target each: the
# encoder_dir of every width in smrt_foundation/config.py.
SSL_EXPERIMENTS = [f'{arch.encoder_dir}/config.yaml' for arch in config.ARCHS.values()]

gwf = Workflow(defaults={'account': SLURM_ACCOUNT})


############################# MEMMAP VARIANTS ##################################

# A dataset entry declares only the memmap variants it actually wants built; the
# key names both the CONFIG entry and the target suffix (`<name>_to_<key>`).
# Adding a variant is one row here plus the key in a dataset entry.
SSL_VARIANTS = {
    # both strand views from their own kinetics, on a native-oriented zarr (scripts/readme.md, defect C)
    'memmap_raw_v3': (templates.memmap_conversion_v3, {'shards': 0}),
}

CPG_VARIANTS = {
    # reverse view unflipped, same rows / order / split as the retired v2 windows (scripts/readme.md, defect A)
    'memmap_v3': (templates.memmap_cpg_conversion_v3, {}),
}


############################# DATA TARGETS #####################################

def register_dataset(name, data):
    """BAM -> zarr -> the memmap variants this dataset declares, plus the SSL
    pair-val set that consumes the raw memmap. Every entry names its BAM -> zarr
    writer under `zarr_template`, and there is no default: `templates.zarr_conversion_v3`
    for an aligned BAM, the original `templates.zarr_conversion` only for an unaligned
    one (scripts/readme.md, defect B). An entry without the key fails at `gwf status`."""
    zarr_template = data['zarr_template']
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

    # The pair-val set consumes the memmap built above, so it is wired
    # explicitly rather than driven off the variant table.
    for pair_key, source_key in (('ssl_pair_val_v3', 'memmap_raw_v3'),):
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


############################# PRETRAINING ######################################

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

# Every collector's final parquet, as (target name, path): the inputs of `collect_all`.
COLLECTED_PARQUETS = []

for _name, _data in CONFIG['datasets'].items():
    register_dataset(_name, _data)

for _name, _data in CONFIG.get('m6a_datasets', {}).items():
    register_m6a_dataset(_name, _data)

for _cfg in SSL_EXPERIMENTS:
    register_ssl(templates.abs_path(_cfg))


############################# FINE-TUNING ######################################
# The registry is smrt_foundation/config.py. One target per run, one gate per (experiment, width)
# and four single targets; nothing here is specific to one experiment beyond what its fields say.
# No run target declares code or the partition tables as an input, so neither an edit nor a rewritten
# table reschedules a run; a run checks its own rows against the tables before it reads data.

PARTITIONS, ENDPOINTS = templates.abs_path(config.PARTITIONS), templates.abs_path(config.ENDPOINTS)
ORACLE, WINNERS = templates.abs_path(config.ORACLE), templates.abs_path(config.WINNERS)
STORES = {}                                   # benchmark -> its two memmap roots, the data targets' outputs
for _exp in config.EXPERIMENTS.values():
    _roots = [templates.abs_path(_exp.benchmark.pos_root), templates.abs_path(_exp.benchmark.neg_root)]
    if _exp.benchmark.name not in STORES:
        STORES[_exp.benchmark.name] = _roots
    # an impossible ladder fails here, at `gwf status`, not in a job (two shard headers per pool)
    chunks.check_pool(_exp.ladder, *(chunks.pool_rows(f'{_root}/train') for _root in _roots))

# The runs. A budgeted or last-milestone init waits on its pretraining run's sentinel (the milestone
# files are not listed one by one, so the graph is the same for any n_milestones), the oracle init on the
# oracle json, a confirmation run on the winners of the search.
RUN_SENTINELS = {}                            # (experiment, width) -> the run.json of each of its runs
for _exp in config.EXPERIMENTS.values():
    for _run in config.runs(_exp):
        _latest = templates.abs_path(f'{_run.arch.encoder_dir}/checkpoints/latest')
        _encoder = {'none': [], 'probe': [_latest], 'last': [_latest], 'oracle': [ORACLE]}[_run.init.rule]
        gwf.target_from_template(
            name=config.target_name(_run),
            template=templates.finetune_run(
                _run, STORES[_exp.benchmark.name] + _encoder + ([WINNERS] if _exp.recipe_from else []), group=_exp.name),
        )
        RUN_SENTINELS.setdefault((_exp.name, _run.arch.name), []).append(templates.abs_path(f'{config.run_dir(_run)}/run.json'))

# The gates. A gate carries no data: its spec is the `touch` of a marker. It exists because Slurm caps a
# job at 1,000 dependencies, so no single target can wait on every run.
DONE = {}                                     # (experiment, width) -> the marker of its gate
for (_name, _width), _sentinels in RUN_SENTINELS.items():
    DONE[_name, _width] = templates.abs_path(f'{config.RUN_ROOT}/{_name}/{_width}/DONE')
    gwf.target_from_template(
        name=f'done_{_name}_{_width}',
        template=AnonymousTarget(inputs=_sentinels, outputs=[DONE[_name, _width]], spec=f'touch {DONE[_name, _width]}',
                                 options={'cores': 1, 'memory': '1gb', 'walltime': '00:10:00'}, group='gates'),
    )

# The four single targets, each `python -m scripts.<module>` on data-only inputs.
FT_COLLECTED = [templates.abs_path(f'data/02_analysis/{name}.parquet') for name in ('ft_results', 'ft_runs', 'ft_records', 'ft_probe')]
for _name, _module, _inputs, _outputs in (
        ('partitions', 'partitions', [_root for _roots in STORES.values() for _root in _roots], [PARTITIONS, ENDPOINTS]),
        ('encoder_oracle', 'encoder_oracle', [templates.abs_path(config.PROBE_CURVES)], [ORACLE]),
        ('scratch_winners', 'scratch_winners', [_marker for (_exp_name, _), _marker in DONE.items() if config.EXPERIMENTS[_exp_name].search], [WINNERS]),
        ('ft_collect', 'collect', list(DONE.values()), FT_COLLECTED)):
    gwf.target_from_template(
        name=_name,
        template=AnonymousTarget(inputs=_inputs, outputs=_outputs, spec=f'\n{templates.venv_prelude()}\npython -m scripts.{_module}\n',
                                 options=dict(templates.REPORT_OPTIONS), group='finetune'),
    )
COLLECTED_PARQUETS.extend([('partitions', PARTITIONS), ('partitions', ENDPOINTS), ('scratch_winners', WINNERS)]
                          + [('ft_collect', _path) for _path in FT_COLLECTED])


############################# COLLECTORS AND ANCHORS ###########################
# The collectors of the pretraining runs and of the datasets, the no-model anchors, and `collect_all`.
# Inputs are declared as files (a directory's mtime ignores changes inside it), globbed at definition
# time, so a new milestone or shard is seen on the next gwf invocation.

SSL_REPORT_RUNS = [(arch.name, arch.encoder_dir) for arch in config.ARCHS.values()]   # (arch, run dir)
SSL_LOGS = 'training_logs/ssl'
# The stdout of each pretraining job, read by ssl_collect for the job facts. gwf keeps the last attempt of
# a target here; the log of an earlier attempt is saved in the run dir as attempt<N>.stdout (d256_L8 has one).
SSL_ATTEMPT_LOGS = [(arch, f'.gwf/logs/ssl_64_{os.path.basename(run_dir)}.stdout') for arch, run_dir in SSL_REPORT_RUNS]
SSL_CURVE_RUNS = [('ssl_64', arch, run_dir) for arch, run_dir in SSL_REPORT_RUNS]     # (family, arch, run dir)
SSL_CURVE_LOGS = {'ssl_64': SSL_LOGS}                                                # TensorBoard root per family
DATASET_INVENTORY = {  # NAME = <dataset>[.<class>], as scripts/dataset_inventory.py items are keyed
    'bams': [('pretraining', 'data/00_raw/unlabeled/yoran_kinetics_diploid.bam'),
             ('5mC.pos', 'data/00_raw/labeled/methylated_hifi_reads.bam'),
             ('5mC.neg', 'data/00_raw/labeled/unmethylated_hifi_reads.bam')],
    'memmaps': [('pretraining', 'data/01_processed/ssl_sets/yoran_raw_v3.memmap'),
                ('5mC.pos', 'data/01_processed/val_sets/cpg_pos_v3.memmap'),
                ('5mC.neg', 'data/01_processed/val_sets/cpg_neg_v3.memmap'),
                ('m6A', 'data/01_processed/val_sets/m6a_2_2.memmap')],
    'uniform': ['pretraining'],
    'zarrs': [('pretraining', 'data/01_processed/ssl_sets/yoran_v3.zarr'),
              ('5mC.pos', 'data/01_processed/ssl_sets/cpg_pos.zarr'),
              ('5mC.neg', 'data/01_processed/ssl_sets/cpg_neg.zarr')],
    'tilings': ['pretraining'],
    # the shard list each pretraining run staged to node-local disk (the four lists are the same list)
    'staged': [('pretraining', f'{run_dir}/staged_shards.txt') for _, run_dir in SSL_REPORT_RUNS],
    'partitions': [('m6A', 'data/01_processed/val_sets/m6a_2_2.memmap/partition.csv')],
}


def _ssl_report_inputs():
    """The files ssl_collect reads: per run its config, every step checkpoint (their mtimes are the timing
    data), the event files and the attempt logs saved in the run dir; then the job logs under .gwf/logs and
    the in-training probe parquet of ssl_curves_collect."""
    files = []
    for _, d in SSL_REPORT_RUNS:
        d = templates.abs_path(d)
        with open(os.path.join(d, 'config.yaml')) as fh:
            exp_name = yaml.safe_load(fh)['experiment_name']
        files.append(os.path.join(d, 'config.yaml'))
        files += sorted(glob.glob(os.path.join(d, 'attempt*.stdout')))
        files += sorted(glob.glob(os.path.join(d, 'checkpoints', 'step_*.pt')))
        files += sorted(glob.glob(os.path.join(templates.abs_path(SSL_LOGS), exp_name, 'events.out.tfevents.*')))
    return files + [templates.abs_path(p) for _, p in SSL_ATTEMPT_LOGS] + [templates.abs_path(config.PROBE_CURVES)]


def _inventory_inputs(inv):
    """The BAMs, every schema.json, the zarr metadata files, the partition csv and
    the directories holding shards (shard_00000.npy at depth 0, 1 or 2)."""
    files = [templates.abs_path(p) for key in ('bams', 'partitions', 'staged') for _, p in inv[key]]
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
        attempt_logs=[(a, templates.abs_path(p)) for a, p in SSL_ATTEMPT_LOGS],
        probe_curves=templates.abs_path(config.PROBE_CURVES),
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
        staged=[(n, templates.abs_path(p)) for n, p in DATASET_INVENTORY['staged']],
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

# The two no-model anchors of the m6A benchmark, by-hand scripts until 2026-11 and gwf targets since
# (CLAUDE.md rule 8): the single-position IPD floor on val3 and the suspect-label rates under the
# reference scores. Each script writes beside itself.
_M6A_STORE = 'data/01_processed/val_sets/m6a_2_2.memmap'
gwf.target_from_template(
    name='anchor_m6a_ipd_floor',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_ipd_floor/plot.py'),
        inputs=sorted(f for c in ('pos', 'neg') for f in
                      glob.glob(templates.abs_path(f'{_M6A_STORE}/{c}/val3/shard_*.npy'))
                      + [templates.abs_path(f'{_M6A_STORE}/{c}/val3/schema.json')]),
        outputs=[templates.abs_path(f'analysis/m6a_ipd_floor/{f}')
                 for f in ('stats.json', 'm6a_ipd_floor.svg', 'm6a_ipd_floor.png')],
        group='analysis',
        options={'cores': 2, 'memory': '16gb', 'walltime': '02:00:00'},
    ),
)
gwf.target_from_template(
    name='anchor_m6a_label_noise',
    template=templates.report_script(
        script=templates.abs_path('analysis/m6a_label_noise/plot.py'),
        inputs=[templates.abs_path(f'{_M6A_STORE}/reference_scores.parquet')],
        outputs=[templates.abs_path(f'analysis/m6a_label_noise/{f}')
                 for f in ('stats.json', 'm6a_label_noise.svg', 'm6a_label_noise.png')],
        group='analysis',
        options={'cores': 4, 'memory': '32gb', 'walltime': '01:00:00'},
    ),
)

# The reference CNN on m6A val3 and the two strand-view checks on the stores in use: reduced from the
# by-hand analyses of the first report to what the 2n report reads. Each script writes beside itself.
_M6A_SOURCE = CONFIG['m6a_datasets']['m6a_2_2']['source']
_M6A_NEG_TRAIN = sorted(glob.glob(templates.abs_path(f'{_M6A_STORE}/neg/train/shard_*.npy')))
for _name, _inputs, _outputs, _options in (
        ('m6a_reference_cnn',
         [f'{_M6A_STORE}/reference_scores.parquet', f'{_M6A_STORE}/partition.csv'],
         ['stats.json'],
         {'cores': 2, 'memory': '16gb', 'walltime': '00:30:00'}),
        ('5mc_strand_views',
         ['data/01_processed/val_sets/cpg_neg_v3.memmap/train/shard_00000.npy',
          'data/01_processed/ssl_sets/yoran_raw_v3.memmap/shard_00000.npy'],
         ['stats.json', 'per_segment.parquet'],
         {'cores': 2, 'memory': '16gb', 'walltime': '00:30:00'}),
        ('m6a_strand_views',
         # the 25 evenly spaced negative train shards the script picks, by the script's own rule
         [f'{_M6A_STORE}/reference_scores.parquet', f'{_M6A_SOURCE}/strands.npy', f'{_M6A_SOURCE}/fibers.npy']
         + [_M6A_NEG_TRAIN[int(i)] for i in np.linspace(0, len(_M6A_NEG_TRAIN) - 1, 25).round()],
         ['stats.json', 'per_fiber.parquet'],
         {'cores': 4, 'memory': '32gb', 'walltime': '01:00:00'})):
    gwf.target_from_template(
        name=f'anchor_{_name}',
        template=templates.report_script(
            script=templates.abs_path(f'analysis/{_name}/check.py'),
            inputs=[templates.abs_path(p) for p in _inputs],
            outputs=[templates.abs_path(f'analysis/{_name}/{f}') for f in _outputs],
            group='analysis',
            options=_options,
        ),
    )

# `collect_all`: every collected parquet is an input, so it brings the whole analysis interface up to
# date (chaining whatever runs are still owed), then writes INDEX.md beside the parquets.
gwf.target_from_template(
    name='collect_all',
    template=templates.collect_index(
        parquets=COLLECTED_PARQUETS,
        out_md=templates.abs_path('data/02_analysis/INDEX.md'),
        group='analysis',
    ),
)


############################# REPORT ###########################################
# The manuscript's figures and tables: one target per entry of REPORT_ITEMS (scripts/utils/report_items.py),
# each a bare script that reads collected parquets, anchor stats or shards and writes beside itself, and the
# `report` target, which waits on every output and writes MANIFEST.json. A script is its own first input,
# so editing it marks only its item stale.

# S15's collector: a run's protocol with a logistic regression in place of the network, on the 409 label
# partitions of the main design, into raw_logistic.parquet BESIDE the figure. Inputs: the label and endpoint
# tables and the memmap roots, as a run declares them.
gwf.target_from_template(
    name='s15_raw_logistic_collect',
    template=templates.report_script(
        script=templates.abs_path('report/supplement/raw_logistic/collect.py'),
        inputs=[PARTITIONS, ENDPOINTS] + [_root for _roots in STORES.values() for _root in _roots],
        outputs=[templates.abs_path('report/supplement/raw_logistic/raw_logistic.parquet')],
        group='report',
        options={'cores': 8, 'memory': '48gb', 'walltime': '12:00:00'},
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
