"""
gwf orchestration for SSL pretraining reruns (ssl_58 etc.) on GenomeDK.

Unlike the fine-tune sweep (one single-GPU target per combo), an SSL run is ONE
multi-GPU `accelerate` job per experiment. `build_ssl_targets` registers one gwf
target per SSL experiment config, reproducing run.sh's GenomeDK launch: stage the
memmap to $TMPDIR local NVMe, then `accelerate launch --num_processes=N`.

Staging is REQUIRED, not cosmetic: SSL streams the dataset every step and can go
dataloader-bound (report/profile_ssl51_*), and GenomeDK reclaims poorly-utilized
GPU jobs. Reading from local NVMe keeps the GPUs fed.

Registered from the top-level workflow.py (SSL_EXPERIMENTS), grouped 'ssl':
    gwf status -g ssl
    gwf run -g ssl

Single-node only here: `num_processes` GPUs on one node via `--gpus` + `-N 1`.
Multi-node accelerate needs an srun rendezvous the gwf single-sbatch model can't
emit (see size_d768_L8_h200_2node/submit.sh).
"""
import os
import re

from gwf import AnonymousTarget
from gwf.backends import slurm as _slurm

# gwf 2.1.1 lacks these GPU/task sbatch options; register the ones we need.
# Idempotent (the `gpus` one is shared with finetune_workflow). SSL targets use
# --gpus-per-node + --ntasks so the launch matches run.sh's known-good GenomeDK
# partition branch exactly (--partition=<p> --nodes=1 --ntasks=1 --gpus-per-node=N).
_slurm.TARGET_DEFAULTS.setdefault('gpus', None)
_slurm.OPTION_FLAGS.setdefault('gpus', '--gpus ')
_slurm.TARGET_DEFAULTS.setdefault('gpus_per_node', None)
_slurm.OPTION_FLAGS.setdefault('gpus_per_node', '--gpus-per-node=')
_slurm.TARGET_DEFAULTS.setdefault('ntasks', None)
_slurm.OPTION_FLAGS.setdefault('ntasks', '--ntasks=')

import yaml


def _sanitize(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')


def _stage_cmd(stage, ssl_dataset, root):
    """run.sh's staging step: copy the memmap shards to $TMPDIR local NVMe and
    point SMRT_SSL_MEMMAP_DIR at them. None when staging is disabled (the harness
    then reads from shared storage -- risky under GenomeDK's util policy).
    `$TMPDIR` stays a runtime literal (resolved inside the SLURM allocation)."""
    if not stage.get('enabled'):
        return None
    src = os.path.join(root, 'data/01_processed/ssl_sets', ssl_dataset)
    shuffle = '--shuffle ' if stage.get('shuffle') else ''
    stage_sh = os.path.join(root, 'scripts', 'stage_ssl_to_tmpdir.sh')
    return (
        f"bash {stage_sh} {src} $TMPDIR/{ssl_dataset} "
        f"--n-shards {stage.get('n_shards', 0)} {shuffle}"
        f"--seed {stage.get('seed', 42)} --parallel {stage.get('parallel', 16)} && "
        f"export SMRT_SSL_MEMMAP_DIR=$TMPDIR/{ssl_dataset}"
    )


def _ssl_target(exp_dir, config, root, group=None):
    res = config.get('resources', {})
    num_procs = int(res.get('num_processes', 4))
    ssl_dataset = config.get('ssl_dataset', 'yoran_raw.memmap')

    # GPU request matches run.sh's partition branch exactly:
    #   --partition=<p> --nodes=1 --ntasks=1 --gpus-per-node=<N>
    # so a gwf rerun is flag-identical to the known-good run.sh launch (one task
    # per node; accelerate spawns the N processes, one per GPU).
    options = {
        'cores': res.get('cores', 32),
        'memory': res.get('memory', '256gb'),
        'walltime': res.get('walltime', '48:00:00'),
        'nodes': 1,
        'ntasks': 1,
        'gpus_per_node': num_procs,
    }
    if res.get('partition'):
        options['queue'] = res['partition']

    venv = os.path.join(root, '.venv', 'bin', 'activate')
    train_py = os.path.join(exp_dir, 'train.py')
    config_yaml = os.path.join(exp_dir, 'config.yaml')
    launch = (f"accelerate launch --num_processes={num_procs} --mixed_precision=no "
              f"{train_py} {config_yaml}")

    # Fully &&-chained like run.sh's --wrap, so a staging failure aborts the job.
    steps = [f"source {venv}", f"cd {root}"]
    stage = _stage_cmd(config.get('stage') or {}, ssl_dataset, root)
    if stage:
        steps.append(stage)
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
    return AnonymousTarget(inputs=[], outputs=outputs, options=options, spec=spec, group=group)


def build_ssl_targets(gwf, config_path, project_root=None, group=None):
    """Register one multi-GPU SSL pretraining target for `config_path`. Returns
    the target name."""
    root = project_root or os.getcwd()
    config_path = os.path.abspath(config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    exp_dir = os.path.dirname(config_path)
    name = 'ssl_' + _sanitize(os.path.basename(exp_dir))
    gwf.target_from_template(
        name=name,
        template=_ssl_target(exp_dir, config, root, group=group),
    )
    return name
