"""
gwf orchestration for the fine-tune sweep -- the "Finetune exp_i" fan-out of
report/finetuning.jpg, wired to the SSL-ArgMax box upstream.

`build_finetune_targets(gwf, config_path)` builds two kinds of target:

  reprobe_<ssl_dir>   (one per unique auto_best SSL dir)
      Regenerates the diagram's "Top1 Accuracies" under the CURRENT partition:
      `python -m scripts.ft_eval reprobe` re-runs the linear probe on every SSL
      milestone against val1 and writes `probe_history_val1.csv`. This is the
      retroactive step needed after switching to the four-way (train/val1/val2/
      val3) split -- the in-training probe history used the old partition and
      would leak val2/val3 into SSL selection. Incremental (skips steps already
      in the CSV) and idempotent (gwf skips it entirely when the CSV exists and
      the encoder is stable, which is the case for the ssl_58 *_long dirs).

  ft_<init>_<arch>_n<size>   (one per combo)
      `python -m scripts.finetune`. For auto_best inits it takes the
      `probe_history_val1.csv` as a declared INPUT (so gwf makes it depend on
      the reprobe target) and resolves the best milestone at RUN time via the
      `auto_best:<dir>` token -- after reprobe has written the fresh curve. So
      the SSL ArgMax is now part of the DAG, not a manual prerequisite.

gwf has no include() (one Workflow object == one DAG), so the top-level
workflow.py registers each fine-tune experiment onto the SAME `gwf` by calling
this function from its FINETUNE_EXPERIMENTS list. This is gwf's recommended
"build targets in a function, parameterise from external config" pattern
(gwf.app guide/patterns). Scope with groups instead of separate files:
    conda activate smrt-foundation      # the env that has gwf
    gwf status                          # data pipeline + finetune
    gwf status -f grouped               # grouped dashboard
    gwf status -g finetune              # just the sweep
    gwf run -g finetune                 # submit just the sweep

GenomeDK GPU note: gwf 2.1.1's slurm backend ships `--gres=` but NOT `--gpus`,
while GenomeDK's gpu-h200 partition requires `#SBATCH --gpus N`. We register a
`gpus` option on the backend below (mutating the module dicts in place is visible
both to the backend, which holds TARGET_DEFAULTS by reference, and to
compile_script, which reads OPTION_FLAGS as a module global).
"""
import os
import re

import yaml
from gwf import AnonymousTarget
from gwf.backends import slurm as _slurm


def _register_gpus_option():
    """Add a `--gpus` option to gwf 2.1.1's slurm backend (GenomeDK needs it).

    gwf ships `--gres=` but not `--gpus`, while the gpu-h200 partition requires
    `#SBATCH --gpus N`. Mutating these module dicts in place is visible both to
    the backend (it holds TARGET_DEFAULTS by reference) and to compile_script
    (which reads OPTION_FLAGS as a module global). Idempotent.
    """
    _slurm.TARGET_DEFAULTS.setdefault('gpus', None)
    _slurm.OPTION_FLAGS.setdefault('gpus', '--gpus ')


_register_gpus_option()


DEFAULT_RESOURCES = {
    'cores': 8,
    'memory': '64gb',
    'walltime': '12:00:00',
    'gpus': 1,
    'partition': 'gpu-h200',   # GenomeDK GPU partition -> gwf 'queue' -> -p
}


def _abs(path, root):
    return path if os.path.isabs(path) else os.path.join(root, path)


def _sanitize(rel):
    return re.sub(r'[^A-Za-z0-9]+', '_', rel).strip('_')


def _gpu_options(resources):
    options = {
        'cores': resources.get('cores', DEFAULT_RESOURCES['cores']),
        'memory': resources.get('memory', DEFAULT_RESOURCES['memory']),
        'walltime': resources.get('walltime', DEFAULT_RESOURCES['walltime']),
        'gpus': resources.get('gpus', DEFAULT_RESOURCES['gpus']),
    }
    partition = resources.get('partition', DEFAULT_RESOURCES['partition'])
    if partition:
        options['queue'] = partition
    return options


def _spec_prelude(root):
    """Shared spec header: activate the training venv (not the gwf conda env) and
    cd to the project root."""
    venv = os.path.join(root, '.venv', 'bin', 'activate')
    return f"source {venv}\ncd {root}"


def resolve_checkpoint_arg(init_spec, arch_name, root):
    """(checkpoint_cli_value, checkpoint_input_path, ssl_dir_abs) for one (init, arch).

    - random (checkpoint: null)            -> ('none', None, None)
    - literal path or '{arch}' template    -> (abspath, abspath, None)   [no reprobe]
    - 'auto_best' + ssl_exp_dirs[arch]     -> ('auto_best:<dir>',
                                              '<dir>/probe_history_val1.csv',
                                              '<dir>')

    auto_best is intentionally NOT resolved to a concrete step here: reprobe may
    (re)write probe_history_val1.csv in the same gwf run, so the winner is picked
    at fine-tune RUN time. The val1 CSV is the declared input, giving the
    reprobe -> finetune dependency edge.
    """
    ckpt = init_spec.get('checkpoint')
    if ckpt is None and init_spec.get('checkpoint_template') is not None:
        ckpt = init_spec['checkpoint_template']
    if ckpt is None or ckpt == 'none':
        return 'none', None, None
    if ckpt == 'auto_best':
        ssl_dir = (init_spec.get('ssl_exp_dirs') or {}).get(arch_name)
        if not ssl_dir:
            raise ValueError(
                f"auto_best for arch {arch_name!r} needs ssl_exp_dirs[{arch_name!r}] "
                f"in the init spec."
            )
        ssl_dir_abs = _abs(ssl_dir, root)
        val1_csv = os.path.join(ssl_dir_abs, 'probe_history_val1.csv')
        return f'auto_best:{ssl_dir_abs}', val1_csv, ssl_dir_abs
    if '{arch}' in ckpt:
        ckpt = ckpt.format(arch=arch_name)
    path = os.path.abspath(os.path.expandvars(ckpt))
    return path, path, None


def _val1_from_val_paths(config):
    """Derive val1 pos/neg dirs from the config's fine-tune val paths (val2), so
    reprobe fits/selects on the same partition family the fine-tune uses. Replaces
    the final path component (e.g. .../val2 or .../val) with .../val1."""
    def to_val1(p):
        return os.path.join(os.path.dirname(p), 'val1')
    return to_val1(config['pos_data_val']), to_val1(config['neg_data_val'])


def _reprobe_target(ssl_dir_abs, config, resources, root, group=None):
    out_csv = os.path.join(ssl_dir_abs, 'probe_history_val1.csv')
    pos_val1, neg_val1 = _val1_from_val_paths(config)
    spec = f"""
{_spec_prelude(root)}
python -m scripts.ft_eval reprobe \\
    --exp_dir {ssl_dir_abs} \\
    --probe_pos_train {config['pos_data_train']} --probe_neg_train {config['neg_data_train']} \\
    --probe_pos_val {pos_val1} --probe_neg_val {neg_val1}
"""
    # No declared inputs: gwf runs this only when probe_history_val1.csv is
    # missing (so the already-reprobed *_long dirs are skipped). Delete the CSV
    # to force a refresh after retraining the encoder; reprobe then appends only
    # the new milestones.
    return AnonymousTarget(inputs=[], outputs=[out_csv],
                           options=_gpu_options(resources), spec=spec, group=group)


def _finetune_target(config_path, arch_name, init_name, ckpt_arg, ckpt_input,
                     train_size, out_dir, resources, root, group=None):
    inputs = [ckpt_input] if ckpt_input else []
    outputs = [os.path.join(out_dir, 'best_ckpt.pt'), os.path.join(out_dir, 'results.csv')]
    spec = f"""
{_spec_prelude(root)}
mkdir -p {out_dir}
python -m scripts.finetune \\
    --config {config_path} \\
    --arch {arch_name} --init {init_name} --checkpoint {ckpt_arg} \\
    --train-size {train_size} --out-dir {out_dir} --gpu 0
"""
    return AnonymousTarget(inputs=inputs, outputs=outputs,
                           options=_gpu_options(resources), spec=spec, group=group)


def build_finetune_targets(gwf, config_path, project_root=None, group=None,
                           reprobe_seen=None):
    """Register reprobe + per-combo fine-tune targets on `gwf` for one experiment.

    This is the gwf-recommended "encapsulate construction in a function +
    parameterise from external config" pattern: the top-level workflow.py calls
    it once per fine-tune experiment, so everything lands on one Workflow object
    (one `gwf status` / `gwf run`). `group` (e.g. 'finetune') tags every target so
    `gwf status -f grouped` and `gwf run -g <group>` can scope to this sweep.

    Fine-tune target names are prefixed with the experiment dir name so several
    experiments coexist on one workflow without colliding. `reprobe_seen` (a dict
    the caller shares across experiments) dedups reprobe targets globally by SSL
    dir -- two experiments reusing the same SSL encoder share one reprobe target
    (and avoid two targets declaring the same `probe_history_val1.csv` output,
    which gwf forbids).
    """
    root = project_root or os.getcwd()
    config_path = os.path.abspath(config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    exp_dir = os.path.dirname(config_path)
    exp_name = os.path.basename(exp_dir)
    resources = config.get('resources', {})
    reprobe_resources = {**resources, **config.get('reprobe_resources', {})}
    reprobe_seen = reprobe_seen if reprobe_seen is not None else {}

    skip = {(s['arch'], s['init']) for s in config.get('skip', [])}
    train_sizes = list(config['train_sizes'])

    n_reprobe, n_ft = 0, 0
    for arch_name in config['architectures']:
        for init_name, init_spec in config['inits'].items():
            if (arch_name, init_name) in skip:
                continue
            ckpt_arg, ckpt_input, ssl_dir_abs = resolve_checkpoint_arg(init_spec, arch_name, root)

            # One reprobe target per unique SSL dir, shared across experiments
            # (dedup on the absolute dir). Basename keeps the name readable in
            # `gwf status`; two genuinely different SSL dirs with the same
            # basename would raise a clear duplicate-target error from gwf.
            if ssl_dir_abs and ssl_dir_abs not in reprobe_seen:
                rname = 'reprobe_' + _sanitize(os.path.basename(ssl_dir_abs))
                gwf.target_from_template(
                    name=rname,
                    template=_reprobe_target(ssl_dir_abs, config, reprobe_resources,
                                             root, group=group),
                )
                reprobe_seen[ssl_dir_abs] = rname
                n_reprobe += 1

            for train_size in train_sizes:
                out_dir = os.path.join(exp_dir, init_name, arch_name, f'n{train_size}')
                gwf.target_from_template(
                    name=f"ft_{exp_name}_{init_name}_{arch_name}_n{train_size}",
                    template=_finetune_target(
                        config_path, arch_name, init_name, ckpt_arg, ckpt_input,
                        train_size, out_dir, resources, root, group=group,
                    ),
                )
                n_ft += 1
    return {'reprobe': n_reprobe, 'finetune': n_ft}
