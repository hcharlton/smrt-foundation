"""gwf target templates for the smrt-foundation workflow.

Every function here returns an `AnonymousTarget` and nothing else. 
`workflow.py` decides what gets built and in what combinations.

Layout mirrors the pipeline:

    data pipeline   BAM -> zarr -> memmap (SSL / CpG / m6A variants)
    training        SSL pretraining, fine-tuning, SSL reprobe
    validation      memmap fidelity checks, norm-stat injection
    analysis        prediction dumps, val3 eval, collectors (flat parquets)
    report          the manuscript renderers and the MANIFEST target (bottom)

GenomeDK only. The Gefion branches were removed when that grant expired
(2026-05-14). 
"""
import os
import re

from gwf import AnonymousTarget
from gwf.backends import slurm as _slurm

# This file sits at the project root, next to workflow.py. One definition of the
# root, imported by workflow.py rather than duplicated there.
ROOT = os.path.dirname(os.path.abspath(__file__))

# The experiment registry: standard library only, so the environment that runs gwf imports it.
from smrt_foundation import config  # noqa: E402


############################# SLURM BACKEND ####################################

_slurm.TARGET_DEFAULTS.setdefault('gpus', None)
_slurm.OPTION_FLAGS.setdefault('gpus', '--gpus ')


############################# RESOURCE PROFILES ################################

# Single point of control for resources in each group of jobs
BAM_SCAN = {'cores': 12, 'memory': '128gb', 'walltime': '18:00:00'}   # BAM -> zarr
MEMMAP   = {'cores': 8,  'memory': '64gb',  'walltime': '18:00:00'}   # zarr -> memmap
PAIR_VAL = {'cores': 4,  'memory': '32gb',  'walltime': '04:00:00'}   # pair-val build

# Fine-tune / reprobe fallbacks, overridable from an experiment config's
# `resources:` block.
GPU_DEFAULTS = {
    'cores': 8,
    'memory': '64gb',
    'walltime': '12:00:00',
    'gpus': 1,
    'partition': 'gpu-h200',   # GenomeDK GPU partition -> gwf 'queue' -> -p
}


############################# HELPERS ##########################################

def sanitize(s):
    """Filesystem/experiment name -> valid gwf target name component."""
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')


def abs_path(path, root=ROOT):
    return path if os.path.isabs(path) else os.path.join(root, path)


def walltime(value):
    """Normalize a walltime read from YAML. PyYAML reads an unquoted 15:00:00 as the base-60 integer
    54000, which Slurm takes as minutes (37.5 days); an integer is turned back into HH:MM:SS here.
    """
    if isinstance(value, int):
        hours, rem = divmod(value, 3600)
        minutes, seconds = divmod(rem, 60)
        return f'{hours:02d}:{minutes:02d}:{seconds:02d}'
    return value

def conda_prelude(env='data_prep'):
    """Spec header for data-pipeline steps: activate the conda env and cd to root."""
    return (
        "source $(conda info --base)/etc/profile.d/conda.sh\n"
        f"conda activate {env}\n"
        f"cd {ROOT}"
    )


def venv_activate():
    """The training venv activation line (not the conda env that runs gwf)."""
    return f"source {os.path.join(ROOT, '.venv', 'bin', 'activate')}"

def venv_prelude():
    """Spec header for training steps: activate the venv and cd to root."""
    return f"{venv_activate()}\ncd {ROOT}"

def gpu_options(resources):
    """Single-GPU target options from an experiment config's `resources:` block."""
    options = {
        'cores': resources.get('cores', GPU_DEFAULTS['cores']),
        'memory': resources.get('memory', GPU_DEFAULTS['memory']),
        'walltime': walltime(resources.get('walltime', GPU_DEFAULTS['walltime'])),
        'gpus': resources.get('gpus', GPU_DEFAULTS['gpus']),
    }
    partition = resources.get('partition', GPU_DEFAULTS['partition'])
    if partition:
        options['queue'] = partition
    return options


############################# DATA PIPELINE ####################################

def zarr_conversion(bam_path, output_path, n_reads, optional_tags, config,
                    profile=False, *, group):
    """BAM (PacBio HiFi + kinetics tags) -> zarr uint8 CSR store."""
    inputs = {'in_file': bam_path}
    outputs = {'out_file': output_path}

    tags_str = ' '.join(optional_tags)
    profiler_env = "TimeLINE_PROFILE=1" if profile else ""

    spec = f"""
{conda_prelude()}
{profiler_env} python -m scripts.bam_to_zarr \
    --input {bam_path} \
    --n_reads {n_reads} \
    --output_path {output_path} \
    --optional_tags {tags_str} \
    --config {config}
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**BAM_SCAN},
                           spec=spec, group=group)


def zarr_conversion_v3(bam_path, output_path, n_reads, optional_tags, config,
                       profile=False, *, group):
    """BAM -> zarr uint8 CSR store with every read in native orientation
    (`scripts.bam_to_zarr_v3`, scripts/readme.md defect B). Same command
    line and options as `zarr_conversion`; `profile` is accepted because
    `register_dataset` passes it, and ignored (the v3 writer has no profiler).
    """
    inputs = {'in_file': bam_path}
    outputs = {'out_file': output_path}

    tags_str = ' '.join(optional_tags)

    spec = f"""
{conda_prelude()}
python -m scripts.bam_to_zarr_v3 \
    --input {bam_path} \
    --n_reads {n_reads} \
    --output_path {output_path} \
    --optional_tags {tags_str} \
    --config {config}
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**BAM_SCAN},
                           spec=spec, group=group)


def memmap_conversion_v3(zarr_path, output_path, config_path,
                         shard_size=16384, shards=0, context=4096,
                         fwd_features=('seq', 'fi', 'fp'),
                         rev_features=('seq', 'ri', 'rp'),
                         *, group):
    """zarr -> 4-channel raw SSL memmap shards with both strand views built from
    their own kinetics (`scripts.zarr_to_memmap_v3`, scripts/readme.md
    defect C). The memmap_raw command line minus the unused normalize /
    filter_qual flags; the zarr must be native-oriented (`zarr_conversion_v3`).
    """
    inputs = {'in_file': zarr_path}
    outputs = {'out_file': output_path}

    fwd_str = " ".join(fwd_features)
    rev_str = " ".join(rev_features)

    spec = f"""
{conda_prelude()}

python -m scripts.zarr_to_memmap_v3 \
    --input_path {zarr_path} \
    --output_path {output_path} \
    --config_path {config_path} \
    --shard_size {shard_size} \
    --max_shards {shards} \
    --context {context} \
    --fwd_features {fwd_str} \
    --rev_features {rev_str} \
    --reverse_complement
"""
    # yoran_raw_v3 needs about 23.5 h (job 64359064 wrote 6,326 of about 8,190 shards in the 18 h MEMMAP
    # walltime, 10.2 s per shard), so this template asks for 36 h; the CpG-sized builds finish in under 2 h.
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**MEMMAP, 'walltime': '36:00:00'},
                           spec=spec, group=group)


def memmap_cpg_conversion_v3(zarr_path, output_path, config_path,
                             shard_size=4 * 2**20, shards=0, context=32,
                             val1_pct=0.10, val2_pct=0.10, val3_pct=0.10,
                             seed=42, profile=False, *, group):
    """zarr -> CpG-centred labelled windows, four-way split, with the reverse
    view's kinetics unflipped (`scripts.zarr_to_methyl_memmap_v3`,
    scripts/readme.md defect A). Same command line as
    `memmap_cpg_conversion`, so the v3 store has the same rows in the same
    order and split as the v2 store. `profile` is ignored.
    """
    inputs = {'in_file': zarr_path}
    outputs = {'out_file': f'{output_path}'}

    spec = f"""
{conda_prelude()}

python -m scripts.zarr_to_methyl_memmap_v3 \
    --input_path {zarr_path} \
    --output_path {output_path} \
    --config_path {config_path} \
    --shard_size {shard_size} \
    --max_shards {shards} \
    --context {context} \
    --val1_pct {val1_pct} \
    --val2_pct {val2_pct} \
    --val3_pct {val3_pct} \
    --seed {seed}
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**MEMMAP},
                           spec=spec, group=group)


def ssl_pair_val_conversion(memmap_path, output_path, target_len=32,
                            total_cap=10_000_000, shard_size=100_000, seed=42,
                            *, group):
    """SSL pair validation set: pre-extracted positive pairs at known
    non-overlapping gap distances. Source is a raw SSL memmap (e.g.,
    `yoran_raw_v3.memmap`); output is a frozen pair set sharded by
    `scripts/build_ssl_pair_val.py`. Used as the held-out diagnostic
    for any contrastive SSL encoder. `PairedGapMemmapDataset` loads
    the result and returns `(view1, view2, gap_bp)` per item, the
    encoder produces embeddings, and per-gap top-1 accuracy /
    cosine-similarity-vs-gap correlation fall out of the eval pass.

    Per-gap target = total_cap / 19 (the script's DEFAULT_GAPS_BP has 19
    entries: 0..512 in 32-bp steps plus 1024 and 2048). The script
    skips per-(read, gap) combinations where the source read's
    unpadded length can't fit `2*target_len + gap_bp` real bases, so
    actual per-gap counts may be lower than the target for the
    largest gaps when the source has many short reads.
    """
    inputs = {'in_file': memmap_path}
    outputs = {'out_file': output_path}

    spec = f"""
{conda_prelude()}

python -m scripts.build_ssl_pair_val \
    --source_memmap {memmap_path} \
    --output_path {output_path} \
    --target_len {target_len} \
    --total_cap {total_cap} \
    --shard_size {shard_size} \
    --seed {seed}
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**PAIR_VAL},
                           spec=spec, group=group)


def npy_to_m6a_memmap_conversion(source_dir, output_root, config_path,
                                 split_spec, chemistry, label_provenance,
                                 context=32, shard_size=16384, seed=42,
                                 *, group):
    """Unpacked fibertools npy dir -> m6A labeled memmap (fiber-level split).

    Sentinel: `<output_root>/partition.csv` is written last by the converter,
    so its existence implies all shards + schema.json are on disk. The pos/neg
    roots are declared as outputs too: they are byte-identical to the
    `data_inputs` that register_finetune/register_analysis derive from an
    experiment config's `pos_data_train`/`neg_data_train`, which is what forms
    the data -> finetune DAG edges.

    `--overwrite` is passed so a rerun after a partial failure replaces the
    stale root instead of refusing.
    """
    inputs = {'features': os.path.join(source_dir, 'features.npy')}
    outputs = {'partition': os.path.join(output_root, 'partition.csv'),
               'pos_root': os.path.join(output_root, 'pos'),
               'neg_root': os.path.join(output_root, 'neg')}

    spec = f"""
{conda_prelude()}

python -m scripts.npy_to_m6a_memmap \
    --input_path {source_dir} \
    --output_path {output_root} \
    --config_path {config_path} \
    --context {context} \
    --shard_size {shard_size} \
    --seed {seed} \
    --split_spec "{split_spec}" \
    --chemistry {chemistry} \
    --label_provenance "{label_provenance}" \
    --overwrite
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**MEMMAP},
                           spec=spec, group=group)


def m6a_reference_scores(memmap_root, source_dir, model_pt, precision_table,
                         *, group):
    """Score every m6A source window with the shipped fibertools CNN.

    Streams the SOURCE features.npy through their TorchScript model (CPU;
    2,737 params, IO-bound) and writes <memmap_root>/reference_scores.parquet:
    one row per source window with its routed (leaf, shard, shard_row)
    coordinates and the reference m6A probability. The sidecar is the
    reference line for every m6A figure and the input to the label-noise
    sensitivity analysis (analysis/m6a_label_noise). Blocks nothing downstream.

    The partition.csv sentinel is the declared input, so this runs only after
    the conversion has finalized the shards the row mapping addresses.
    """
    inputs = {'partition': os.path.join(memmap_root, 'partition.csv'),
              'features': os.path.join(source_dir, 'features.npy'),
              'model': model_pt}
    outputs = {'scores': os.path.join(memmap_root, 'reference_scores.parquet')}

    spec = f"""
{conda_prelude()}

python -m scripts.score_m6a_reference \
    --source_dir {source_dir} \
    --memmap_root {memmap_root} \
    --model_pt {model_pt} \
    --precision_table {precision_table} \
    --batch 8192 \
    --device cpu
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**MEMMAP},
                           spec=spec, group=group)


def m6a_memmap_audit(memmap_root, source_dir, config_path, *, group):
    """Reverse-translation audit of an m6A memmap against its source arrays.

    Full scan (`--sample 0`): every shard row is mapped back to its source row
    and the encoding is reversed and compared (tokens -> one-hot, kinetics ->
    /255, padding geometry). Nonzero exit on any mismatch, so a failed audit
    leaves the target failed and no audit_report.json behind.
    """
    inputs = {'partition': os.path.join(memmap_root, 'partition.csv'),
              'features': os.path.join(source_dir, 'features.npy')}
    outputs = {'report': os.path.join(memmap_root, 'audit_report.json')}

    spec = f"""
{conda_prelude()}

python -m scripts.audit_m6a_memmap \
    --memmap_root {memmap_root} \
    --source_dir {source_dir} \
    --config_path {config_path} \
    --sample 0
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs, options={**MEMMAP},
                           spec=spec, group=group)


############################# TRAINING #########################################

def stage_cmd(stage, ssl_dataset):
    """Staging step of the Gefion launcher (archive/scripts/run.sh, git tag archive-part-a): copy the memmap shards to $TMPDIR local NVMe and
    point SMRT_SSL_MEMMAP_DIR at them. Returns None when staging is disabled
    (the harness then reads from shared storage -- risky under GenomeDK's
    utilization policy). `$TMPDIR` stays a runtime literal, resolved inside the
    SLURM allocation.
    """
    if not stage.get('enabled'):
        return None
    src = os.path.join(ROOT, 'data/01_processed/ssl_sets', ssl_dataset)
    shuffle = '--shuffle ' if stage.get('shuffle') else ''
    stage_sh = os.path.join(ROOT, 'scripts', 'stage_ssl_to_tmpdir.sh')
    return (
        f"bash {stage_sh} {src} $TMPDIR/{ssl_dataset} "
        f"--n-shards {stage.get('n_shards', 0)} {shuffle}"
        f"--seed {stage.get('seed', 42)} --parallel {stage.get('parallel', 16)} && "
        f"export SMRT_SSL_MEMMAP_DIR=$TMPDIR/{ssl_dataset}"
    )


def staged_manifest_cmd(ssl_dataset, exp_dir):
    """Record which shards a staged run trained on: the sorted staged file names go to
    <exp_dir>/staged_shards.txt (added 2026-09-22 for the ssl_64 grid, whose corpus is a
    seeded random subset of the store, so the subset is an artifact on disk and not a
    property of `find` order plus a seed). A resume that stages a different list aborts
    before training, so a run never continues on another corpus; delete the manifest to
    accept a new subset on purpose.
    """
    tmp = f"$TMPDIR/{ssl_dataset}"
    manifest = os.path.join(exp_dir, 'staged_shards.txt')
    return (
        f"find {tmp} -maxdepth 1 -name 'shard_*.npy' -printf '%f\\n' | sort > $TMPDIR/staged_shards.txt && "
        f"( [ ! -f {manifest} ] || cmp -s $TMPDIR/staged_shards.txt {manifest} ) && "
        f"cp $TMPDIR/staged_shards.txt {manifest}"
    )


def ssl_pretrain(exp_dir, config, *, group):
    """One multi-GPU `accelerate` SSL pretraining job.

    Unlike the fine-tune sweep (one single-GPU target per combo), an SSL run is
    ONE job per experiment, reproducing run.sh's GenomeDK launch: stage the
    memmap to $TMPDIR local NVMe, then `accelerate launch --num_processes=N`.

    Staging is REQUIRED, not cosmetic: SSL streams the dataset every step and
    can go dataloader-bound (analysis/profile_ssl51_*), and GenomeDK reclaims
    poorly-utilized GPU jobs. Reading from local NVMe keeps the GPUs fed.

    Single-node only: `num_processes` GPUs on one node. Multi-node accelerate
    needs an srun rendezvous the gwf single-sbatch model can't emit (the archived
    two-node run of the earlier grid launched through its own submit.sh).
    """
    res = config.get('resources', {})
    num_procs = int(res.get('num_processes', 4))
    ssl_dataset = config['ssl_dataset']    # required: the store name is never defaulted

    # One node, N GPUs, one task -- accelerate spawns the N processes itself, one
    # per GPU. `--ntasks=1` is deliberately NOT set: sbatch already defaults to
    # one task per node, and `sbatch --test-only` gives an identical allocation
    # with and without it. run.sh spells the same request
    # `--nodes=1 --ntasks=1 --gpus-per-node=N`, which is equivalent on a single
    # node but not flag-identical.
    options = {
        'cores': res.get('cores', 32),
        'memory': res.get('memory', '256gb'),
        'walltime': walltime(res.get('walltime', '48:00:00')),
        'nodes': 1,
        'gpus': num_procs,
    }
    if res.get('partition'):
        options['queue'] = res['partition']

    train_py = os.path.join(exp_dir, 'train.py')
    config_yaml = os.path.join(exp_dir, 'config.yaml')
    # The flag below does not set the precision of a run: the trainer builds Accelerator(mixed_precision='bf16'),
    # and the constructor argument takes precedence over the launcher's, so the ssl_64 runs trained in bf16.
    # The text stays as the completed targets were submitted.
    launch = (f"accelerate launch --num_processes={num_procs} --mixed_precision=no "
              f"{train_py} {config_yaml}")

    # Fully &&-chained like run.sh's --wrap, so a staging failure aborts the job.
    steps = [venv_activate(), f"cd {ROOT}"]
    stage = stage_cmd(config.get('stage') or {}, ssl_dataset)
    if stage:
        steps.append(stage)
        steps.append(staged_manifest_cmd(ssl_dataset, exp_dir))
    # Optional env vars (config `env:` block) exported before launch and inherited
    # by every accelerate rank -- e.g. NCCL_DEBUG for diagnosing multi-GPU init.
    for k, v in (config.get('env') or {}).items():
        steps.append(f"export {k}={v}")
    steps.append(launch)
    spec = "\n" + " && \\\n".join(steps) + "\n"

    # checkpoints/latest appears after the first resume_every_steps save, so gwf
    # goes shouldrun -> running -> completed. (A full 10M-step run is walltime-
    # bounded and resumable; a completion sentinel at total_steps is a follow-up.)
    outputs = [os.path.join(exp_dir, 'checkpoints', 'latest')]
    return AnonymousTarget(inputs=[], outputs=outputs, options=options,
                           spec=spec, group=group)


def finetune_run(run, inputs, *, group):
    """One fine-tuning run of the registry (smrt_foundation/config.py): `python -m scripts.finetune` with
    the names of the run. `inputs` are data only (the stores, a pretraining sentinel, the oracle json,
    the winners parquet), never code, so an edit of the code reschedules nothing and a queued job runs
    the tree it finds. The outputs are the files training.run_one writes for this run, run.json last;
    the resources are the experiment's for the run's rung."""
    experiment = run.experiment
    files = ['run.json', 'records.parquet', 'run.parquet'] \
        + (['probe.parquet'] if run.init.rule == 'probe' else []) \
        + (['result.parquet'] if experiment.scored_rules else []) \
        + [f'ckpt_{rule}.pt' for rule in experiment.checkpoint_rules]
    recipe = f' --recipe {run.recipe}' if experiment.search else ''
    spec = f"""
{venv_prelude()}
python -m scripts.finetune --experiment {experiment.name} --arch {run.arch.name} --init {run.init.name} \\
    --rung {run.rung} --rep {run.rep}{recipe}
"""
    return AnonymousTarget(inputs=list(inputs), outputs=[abs_path(f'{config.run_dir(run)}/{f}') for f in files],
                           options=gpu_options(experiment.resources[run.rung]), spec=spec, group=group)


############################# REPORT ###########################################
# The manuscript layer. Two collectors turn
# the raw artifacts the tables describe into flat parquets; the renderers
# (group `report`, one per figure or table, registry in
# scripts/utils/report_items.py) turn parquets, anchor stats and configs into
# the files under report/; the `report` target writes MANIFEST.json over every
# renderer output. CPU only; seconds of work behind the scheduler's overhead.

REPORT_OPTIONS = {'cores': 2, 'memory': '16gb', 'walltime': '00:30:00'}


def ssl_collect(runs, attempt_logs, probe_curves, logs_root, inputs, outputs, *, group):
    """scripts/ssl_collect.py over the pretraining runs (ssl_64). `runs` is
    [(arch, run_dir)] with a repeated arch listing its segments in training
    order; `attempt_logs` is [(arch, log)], the job stdout files kept outside
    the run dirs (.gwf/logs), in time order per arch; `probe_curves` is the
    in-training probe parquet of ssl_curves_collect; `inputs` are the files
    the parquets summarise (config.yaml, the attempt logs, the probe parquet,
    every step checkpoint, the event files), declared as files because a
    directory's mtime ignores changes inside it; `outputs` = (runs, probe
    curves, attempts) parquets."""
    run_flags = ' \\\n    '.join([f'--run {arch}={d}' for arch, d in runs] + [f'--log {arch}={p}' for arch, p in attempt_logs])
    spec = f"""
{venv_prelude()}
python -m scripts.ssl_collect \\
    {run_flags} \\
    --probe-curves {probe_curves} \\
    --logs {logs_root} \\
    --out-runs {outputs[0]} \\
    --out-curves {outputs[1]} \\
    --out-attempts {outputs[2]}
"""
    return AnonymousTarget(inputs=list(inputs), outputs=list(outputs),
                           options=dict(REPORT_OPTIONS), spec=spec, group=group)


def ssl_curves_collect(runs, logs, probe_family, inputs, outputs, *, group):
    """scripts/ssl_curves_collect.py over the pretraining runs (ssl_64): the training
    loss per 1,000-step bucket and per 10,000-step milestone of every run, and the
    in-training probe of `probe_family`. `runs` is [(family, arch, run_dir)], `logs` is
    {family: TensorBoard root}; `inputs` are each run's config.yaml and event files,
    declared as files (a directory's mtime ignores changes inside it; a resumed
    attempt adds an event file, seen on the next gwf invocation); `outputs` =
    (loss curves, loss milestones, probe curves) parquets. The reader does about
    30 s per GB, 10 GB in all, so REPORT_OPTIONS with the walltime raised to an hour."""
    run_flags = ' \\\n    '.join(f'--run {family}={arch}={d}' for family, arch, d in runs)
    log_flags = ' '.join(f'--logs {family}={root}' for family, root in logs.items())
    spec = f"""
{venv_prelude()}
python -m scripts.ssl_curves_collect \\
    {run_flags} \\
    {log_flags} \\
    --probe-family {probe_family} \\
    --out-curves {outputs[0]} \\
    --out-milestones {outputs[1]} \\
    --out-probe {outputs[2]}
"""
    return AnonymousTarget(inputs=list(inputs), outputs=list(outputs),
                           options={**REPORT_OPTIONS, 'walltime': '01:00:00'}, spec=spec, group=group)


def dataset_inventory(bams, memmaps, uniform, zarrs, partitions, inputs, out_parquet, *, group, tilings=(), staged=()):
    """scripts/dataset_inventory.py: BAM headers, memmap schema and shard
    headers, zarr shapes, the zarr-to-memmap tiling, the staged pretraining
    subset and the m6A partition into one long-format parquet. Each list is
    [(NAME, path)]; `uniform` names the memmaps with equal shards; `tilings`
    the NAMEs whose zarr is tiled into their memmap; `staged` the shard lists
    the pretraining runs staged; `inputs` are the BAMs, schema.json files,
    zarr metadata files, staged lists, partition csv and the per-split shard
    directories (a shard added or removed bumps that directory)."""
    flags = [f'--bam {n}={p}' for n, p in bams] + [f'--memmap {n}={p}' for n, p in memmaps] \
        + [f'--uniform {n}' for n in uniform] + [f'--zarr {n}={p}' for n, p in zarrs] \
        + [f'--tiling {n}' for n in tilings] + [f'--staged {n}={p}' for n, p in staged] \
        + [f'--partition {n}={p}' for n, p in partitions]
    spec = f"""
{venv_prelude()}
python -m scripts.dataset_inventory \\
    {' '.join(flags)} \\
    --out {out_parquet}
"""
    return AnonymousTarget(inputs=list(inputs), outputs=[out_parquet],
                           options=dict(REPORT_OPTIONS), spec=spec, group=group)


def report_script(script, inputs, outputs, *, group, options=None, arg=''):
    """One manuscript figure or table, or an anchor computation the report
    reads: `python <script>`, a bare script that writes beside itself. The
    script is its own first input, so editing it marks only its item stale;
    the rest are parquets, anchor stats and configs, or the memmap shards and
    the pretraining checkpoint a figure computes from (never a run dir, a
    fine-tune checkpoint or another renderer's output). `options` overrides
    REPORT_OPTIONS for an anchor or a figure that scans a store. `arg` is one
    positional argument for an analysis script that runs once per width; the
    spec of a target without it is unchanged."""
    spec = f"""
{venv_prelude()}
python {script}{' ' + arg if arg else ''}
"""
    return AnonymousTarget(inputs=[script] + list(inputs), outputs=list(outputs),
                           options=dict(REPORT_OPTIONS if options is None else options), spec=spec, group=group)


def report_manifest(item_outputs, out_json, *, group):
    """The terminal `report` target: every renderer output is an input, so
    `gwf run report` chains whatever is stale below it, then MANIFEST.json
    records the hash of every output and of every declared input
    (scripts/report_manifest.py). A committed manifest is the figure freeze."""
    spec = f"""
{venv_prelude()}
python -m scripts.report_manifest --out {out_json}
"""
    return AnonymousTarget(inputs=list(item_outputs), outputs=[out_json],
                           options=dict(REPORT_OPTIONS), spec=spec, group=group)


def collect_index(parquets, out_md, *, group):
    """The `collect_all` target: every collector's parquet is an input, so
    `gwf run collect_all` brings the whole analysis interface up to date
    (chaining whatever runs an in-flight arm still owes, which `report` never
    does), then scripts/collect_index.py writes INDEX.md beside the parquets:
    producing target, rows, columns, last write and purpose of each."""
    flags = ' \\\n    '.join(f'--parquet {t}={p}' for t, p in parquets)
    spec = f"""
{venv_prelude()}
python -m scripts.collect_index \\
    {flags} \\
    --out {out_md}
"""
    return AnonymousTarget(inputs=[p for _, p in parquets], outputs=[out_md],
                           options=dict(REPORT_OPTIONS), spec=spec, group=group)

