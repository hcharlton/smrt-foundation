# Adding an experiment to the gwf workflow

All GenomeDK experiments run through one gwf workflow (`workflow.py`). gwf has no
`include()` -- one Workflow object is one DAG -- so experiments are registered on
the top-level `workflow.py` and scoped by group, not split into separate files.

Two files, and the split matters when you are editing:

- `workflow.py` -- the registry. `CONFIG` (datasets), `FINETUNE_EXPERIMENTS`,
  `SSL_EXPERIMENTS`, and the functions that wire them into targets. This is the
  file you edit to add an experiment.
- `templates.py` -- how each step runs: resource profiles, spec preludes, and one
  template function per kind of job. Edit this only to change how a job is
  launched, not which jobs exist.

```bash
conda activate smrt-foundation      # the env with gwf (not .venv)
gwf status                          # data pipeline + finetune + ssl, one dashboard
gwf status -f grouped               # grouped, per-state counts
gwf status -g <group>               # one group: data | finetune | ssl
gwf run -g <group>                  # submit a whole group
gwf run <target> [<target> ...]     # submit specific targets (validate ONE first)
```

Two halves to "adding an experiment": register the gwf target(s), and record it in
`docs/` (both required).

## Fine-tune experiment

Trainer: `scripts/finetune.py` (one single-GPU target per arch x init x train_size
combo). No `train.py` -- the config is the whole definition.

```bash
cp -r scripts/experiments/finetune_example scripts/experiments/<name>
# edit scripts/experiments/<name>/config.yaml:
#   architectures / inits (auto_best + ssl_exp_dirs) / train_sizes / classifier / scaling / resources
#   data paths: name all three partitions explicitly --
#     pos/neg_data_train, pos/neg_data_val1 (reprobe = SSL selection),
#     pos/neg_data_val (val2, finetune selection). val3 stays untouched for ft_eval.
```

`inits` supports exactly three checkpoint forms: `null` (random control),
`auto_best` (needs `ssl_exp_dirs[<arch>]`; the winner is resolved at run time from
the reprobed val1 curve), or a literal path. A missing `ssl_exp_dirs` entry for an
arch is a `KeyError` at graph build, not a silent skip.

Register in `workflow.py` (`FINETUNE_EXPERIMENTS` list):
```python
FINETUNE_EXPERIMENTS = [
    ...,
    'scripts/experiments/<name>/config.yaml',
]
```

Run (targets are `ft_<name>_<init>_<arch>_n<size>`):
```bash
gwf status -g finetune
gwf run ft_<name>_ssl_58_best_<arch>_n<size>   # one target first, to validate the h200 spec
gwf run -g finetune                            # the sweep
```
reprobe (SSL-ArgMax on val1) is wired upstream automatically; it is skipped when
the SSL dir already has `probe_history_val1.csv`.

## SSL pretraining experiment

Harness: `scripts/experiments/ssl_58_autoencoder_grid/_shared_train.py` (one
multi-GPU `accelerate` target per experiment). Needs a `train.py` wrapper.

```bash
cp -r scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long_gdk \
      scripts/experiments/<name>
# train.py: leave verbatim (thin wrapper -> parent _shared_train.py)
# config.yaml: edit smrt2vec / resources. GenomeDK single node =
#   partition: gpu-h200, num_processes: 4, NO gres, stage.enabled: true (REQUIRED --
#   GenomeDK reclaims poorly-utilized GPU jobs), batch_size so num_processes*batch_size
#   is the global batch you want.
```

Register in `workflow.py` (`SSL_EXPERIMENTS` list):
```python
SSL_EXPERIMENTS = [
    ...,
    'scripts/experiments/<name>/config.yaml',
]
```

Run (target `ssl_<dirname>`):
```bash
gwf status -g ssl
gwf run -g ssl                       # or: gwf run ssl_<dirname>
```
Watch `iters/sec` + `step_time_ms` in TB / `nvtop` for utilization. Single-node
only; multi-node needs an `srun` rendezvous gwf can't emit yet.

## Research record (required, per CLAUDE.md)

Registering the target is the mechanical half. Also:

1. On setup: append a row to `docs/experiment_log.md` (Date, Experiment, Hypothesis,
   Configuration; Results/Interpretation = `[pending]`).
2. Non-obvious choice (arch, loss, recipe, split, resource shape): `docs/methodology.md`.
3. Results back: fill the `[pending]` row; if negative, add `docs/negative_results.md`.
4. Session end: refresh `docs/status.md`.

## Where results go / legacy

- Versioned: the `config.yaml` (+ `train.py` for SSL) and the `docs/` narrative.
  Gitignored (cluster-only): `*.pt` checkpoints, `*.csv` metrics, `training_logs/`
  TensorBoard. So the durable record is config + `docs/`.
- Legacy experiments (supervised_15-55, ssl_21-62) were moved to `archive/experiments/`
  on 2026-08-14, all but the live set: ssl_58_autoencoder_grid, finetune_example,
  supervised_53_finetune_revamp, supervised_54_d768_lr_recipe. They still run via
  `bash run.sh archive/experiments/<dir>`. Paths in older docs/ entries refer to the
  pre-move location under `scripts/experiments/`. New work uses gwf.
