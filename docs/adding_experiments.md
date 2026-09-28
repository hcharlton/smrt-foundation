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
bash status.sh [group]              # SHORT view: per-group counts + failed/running only
gwf status                          # every target, one line each (2500+)
gwf status -f grouped               # grouped, per-state counts
gwf status -g <group>               # one group: data | finetune | recipe_grid | analysis | ssl
gwf status 'ft_<exp>_h3em3_*'       # name glob
gwf run -g <group>                  # submit a whole group
gwf run <target> [<target> ...]     # submit specific targets (validate ONE first)
```
`gwf status` has no configurable default format, so `status.sh` is the short
default. A config's `group:` key (default `finetune`) names the gwf group of
its fine-tune targets; big selection grids get their own.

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

Replicates (error bars) are config data -- no code edits per size or count:
```yaml
replicates_by_train_size:   # unlisted sizes run once
  1000: 5
  5000: 5
```
Rep r trains on a disjoint chunk (per-class offset r * n, sorted shard order)
with seed 42 + r; rep 0 = the bare `n<size>` run, so adding the block re-runs
nothing. Extra reps get targets `ft_..._n<size>_r<rep>` and out-dir leaves
`n<size>_r<rep>` (leaf suffix, never a subdirectory -- ft_eval dispatches on
path depth). Prediction dumps are rep-0 only unless the config asks for them;
fteval writes one row per rep (plus `*_aurocsel` columns from the
auroc-selected sibling checkpoint) and `ft_collect` joins every experiment's
CSV into `data/02_analysis/ft_metrics.parquet`. Methodology entry: 2026-09-01.

Analysis knobs (optional `analysis:` block, read by `register_analysis`):
```yaml
analysis:
  natural_val3: true      # val3 dump = full rows at natural prevalence (m6A endpoint)
  replicate_preds: true   # pred target per replicate: pred_..._n<size>_r<rep>
  preds: false            # no pred targets at all (default true)
  fteval: false           # no fteval target; experiment left out of ft_collect (default true)
  collect: true           # collect_<name>: results.csv -> per-run + curves parquets (default false)
```
`replicate_preds` is for experiments whose endpoint metric lives in the dumps
(m6A AUPR at natural prevalence); ~68 MB per natural val3 dump. Rep-0 pred
names/paths never change, and fteval's inputs are untouched by the first two
knobs. `preds: false` / `fteval: false` are for selection grids that must not
touch val3; `collect: true` gives such a grid its terminal target
(`gwf run collect_<name>` chains every run) and its single analysis
artifact. Methodology entry: 2026-09-04.

Full-budget arms (`*_frozen_full`): `early_stop_patience: 0` disables the
stop entirely (finetune.py: `patience > 0 and ...`); every run then executes
its whole geomspace eval schedule.

Recipe grids (config-only, `finetune_recipe_grid` is the template):
```yaml
recipe_axes:                 # classifier keys -> values; cartesian product
  head_lr: [3e-3, 3e-4]
  encoder_lr: [3e-4, 3e-5]
  pct_start: [0.1, 0.3]
  train_top_blocks: [null, 2]   # k: train only the top k blocks + head; null = all
```
`scripts/utils/recipe_grid.py` (torch-free, shared by workflow.py and
finetune.py) names each cell from its values (`h3em3_e3em4_w0.1_top2`);
targets are `ft_<name>_<recipe>_<init>_<arch>_n<size>` and runs land in
`<name>/<recipe>/<init>/<arch>/n<size>` (the 5-part layout ft_eval walks).
Every axis value is passed as `--override key=value` in the spec; keys must
exist in the `classifier:` block. results.csv and best_ckpt.pt carry
`recipe`, `pct_start`, `train_top_blocks`. `train_top_blocks` conflicts
with `freeze_encoder: true`.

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
# config.yaml: edit smrt2vec / resources. GenomeDK =
#   partition: gpu-h200, NO gres, stage.enabled: true (REQUIRED -- GenomeDK
#   reclaims poorly-utilized GPU jobs).
#   num_processes: DEFAULT 1. Memory is rarely the constraint on an H200, a
#   1-GPU job schedules onto either node, and num_processes=1 skips NCCL/DDP
#   entirely; go multi-GPU only when step throughput demands it. When changing
#   num_processes, keep global batch = num_processes * batch_size; this
#   equivalence needs a per-sample loss (methodology 2026-08-25).
```

Register in `workflow.py` (`SSL_EXPERIMENTS` list):
```python
SSL_EXPERIMENTS = [
    ...,
    'scripts/experiments/<name>/config.yaml',
]
```

Run. The target is `ssl_<N>_<dirname>` when the experiment sits in a numbered
grid directory `scripts/experiments/ssl_<N>_*/` (`ssl_64_size_d768_L8`), else
`ssl_<dirname>`; the ssl_64 grid carries its own copy of the harness.
```bash
gwf status -g ssl
gwf run -g ssl                       # or: gwf run ssl_64_size_d768_L8
```
Watch `iters/sec` + `step_time_ms` in TB / `nvtop` for utilization. Single-node
only; multi-node needs an `srun` rendezvous gwf can't emit yet.

## Analysis targets

Each entry in `FINETUNE_EXPERIMENTS` also registers an analysis half
(`workflow.py:register_analysis`), group `analysis`, gpu-short / 1 GPU / 2h:

- `pred_<name>_<init>_<arch>_n<size>[_r<rep>]` -- `scripts/predict.py` on the
  combo's `best_ckpt.pt`. Writes `preds_val3.parquet` (200k val3 rows, or
  every row at natural prevalence under `analysis.natural_val3`) and
  `preds_train.parquet` (the run's own training subset, capped 200k) into the
  run dir. Columns: row identity (label, shard, shard_file, row), logit, prob,
  the exact post-norm model input features, run metadata. The `_r<rep>`
  targets exist only under `analysis.replicate_preds`.
- `fteval_<name>` -- `scripts/ft_eval.py evaluate` over every combo.
  Writes `<exp_dir>/inter_ssl_eval.csv`: held-out val3 metrics, one row per
  (init, arch, size, rep). gpu-h200 / 8h (outgrew gpu-short with replicates).
- `ft_collect` (one target, registry-wide) -- joins every experiment's
  fteval CSV into `data/02_analysis/ft_metrics.parquet`, the single by-hand
  analysis artifact. Submitting it by name chains the whole closure.
- `pred_collect` (one target, registry-wide) -- `scripts/pred_collect.py`
  over every experiment's `preds_val3.parquet` dumps:
  `data/02_analysis/pred_metrics.parquet`, one row per dump (experiment,
  recipe, init, arch, size, rep, checkpoint step, n_rows, prevalence,
  `natural` = positive rate outside 0.35-0.65, AUPR, AUROC). The m6A
  endpoint figures read this at a fixed path instead of globbing the run
  dirs and recomputing AUPR from 9.1M-row dumps (2026-09-07). Runs by hand
  on whatever dumps exist: `python -m scripts.pred_collect --exp NAME=DIR ...
  --out data/02_analysis/pred_metrics.parquet`.
- `collect_<name>` (`analysis.collect: true`) -- `scripts/grid_collect.py`
  over every run's `results.csv`: `data/02_analysis/<name>_runs.parquet`
  (one row per run: trajectory metrics amp / flips / max_drop / drawdown,
  best and accuracy-selected val2 numbers, reached_end / still_rising,
  provenance) and `<name>_curves.parquet` (every eval point). val2 only;
  CPU. Also runs by hand on any experiment dir, legacy layouts included.
  GenomeDK's sbatch filter refuses a job with more than 1000 dependencies
  and gwf passes every in-flight dependency as an `afterok` id, so an
  experiment with more than 1000 runs is collected per arch
  (`collect_<name>_<arch>`, `<name>_<arch>_{runs,curves}.parquet`) and
  `collect_<name>` becomes the merge of those shards (`MAX_SLURM_DEPS` in
  workflow.py). Submitting `collect_<name>` still chains everything.
- `ssl_collect` (`scripts/ssl_collect.py`, report DAG 2026-09-10) -- the ssl_58 pretraining runs behind
  the manuscript into `data/02_analysis/ssl_runs.parquet` (one row per run
  dir: config, slurm-log facts, the auto_best checkpoint's encoder
  parameters and git hash, `selected` = the segment holding the arch's
  auto_best), `ssl_probe_curves.parquet` (one row per milestone: val1 probe
  and checkpoint mtime) and `ssl_attempts.parquet` (one row per slurm job).
  `--run ARCH=DIR` repeats per segment in training order (d1024 = base run,
  then `_long`). ST2-ST5 and S4 read these; nothing under `report/`
  reads an SSL run dir any more (2026-09-09).
- `dataset_inventory` (`scripts/dataset_inventory.py`) -- BAM headers, memmap
  schema.json files and shard headers, zarr shapes and the m6A partition
  into `data/02_analysis/datasets.parquet`, long format (dataset, item,
  JSON value, dtype, source). ST3 reads it. Walking the m6A shard headers
  takes about four minutes; the pretraining store uses `--uniform`.
- `collect_all` (one target, registry-wide) -- every collector's parquet is
  an input (`COLLECTED_PARQUETS` in workflow.py, appended where each
  collector is registered); writes `data/02_analysis/INDEX.md`
  (`scripts/collect_index.py`): per parquet the producing target, rows,
  columns, last write and purpose. Read INDEX.md before opening workflow.py
  or a job spec to recall what a parquet is. Submitting `collect_all`
  chains whatever an in-flight arm still owes; `report` never does.

```bash
gwf run -g analysis          # after the finetune combos have produced ckpts
```

Dependencies wire themselves: predict inputs name each combo's declared
outputs, so gwf orders finetune -> predict -> (nothing downstream; plots are
manual). Legacy s53/54 prediction dumps are ad-hoc `python -m scripts.predict`
runs, not targets.

## Plots

Two trees since 2026-09-07. `analysis/<name>/` holds diagnostics and probes
(the former `report/`); `report/<name>/` holds manuscript figures only, one
folder per figure. Both use self-contained folders: `plot.py` plus its outputs
at the same level. Plain python (`python analysis/<name>/plot.py`), polars +
altair, no gwf, no shared helper modules, no repo imports; a path dict at the
top of the file names the inputs. Downsample by default when reading
prediction dumps (never load the feature list columns for histograms).
Manuscript figures are bare (constants at the top, no argparse), write png at
300 ppi + svg + stats.json, and use the fixed series vocabulary and palette
(frozen SSL #eb6834, frozen random #8a8984, from scratch #4a3aa7, SSL
fine-tuned #2a78d6; architectures on a blue ramp). Cross-tree inputs (floors,
reference stats) are read from `analysis/...` at fixed paths.

Engineer the data, do not glob: a per-run scalar a figure needs comes from
a collection parquet under `data/02_analysis/` (`ft_metrics.parquet` for
fteval rows, `pred_metrics.parquet` for dump endpoints, `<grid>_runs.parquet`
for trajectory metrics, `<grid>_curves.parquet` for every val2 eval point,
`ssl_{runs,probe_curves,attempts}.parquet` for the pretraining runs,
`datasets.parquet` for BAM / schema / shard / zarr / partition facts), read
at a fixed path with `rep` as a column. Only row-level analyses (joins
against the reference-score sidecar) read dumps. Since 2026-09-09 no script
under `report/` reads a run directory, a checkpoint, a BAM or a shard, and
no table reads another table's csv: each renderer's inputs are parquets,
anchor stats.json files, configs and schema files only.

Folder names carry the benchmark: `5mc_*` for the CpG methylation grid,
`m6a_*` for the fiberseq m6A task (renamed 2026-08-31; unprefixed names are
pre-rename history). CpG diagnostics: `analysis/5mc_model_size_scaling/`
(AUROC vs d_model at a fixed `--train-size`, size-suffixed outputs),
`analysis/5mc_grid_gap/` (paired lift vs train size) and
`analysis/5mc_confidence_histogram/` (logit distributions by class from the
`pred_*` parquet dumps); `analysis/5mc_auroc_scaling/` is superseded (best-val2
oracle endpoint). Manuscript figures: `report/5mc_ladder/` (Fig 1c, the drop-in
SVG for the draw.io Fig 1), `report/5mc_lift/` (Fig 2), `report/m6a_label_efficiency/` (Fig 3),
`report/endpoints/`; tables ST3-ST5 in `report/datasets/`, `report/evaluation_contract/`, `report/recipes/`. Supplement figures live one level down in `report/supplement/<folder>/` under the same rules (declared inputs, outputs beside the script, registered in `scripts/utils/report_items.py`); the first is `report/supplement/readout_stability/` (S3, the former Fig 5, moved 2026-09-10). Table outputs carry their manuscript number as a filename prefix (`st1_endpoints.csv`), figures theirs (`fig2_...png`, `s3_...png`); folders stay descriptive.

## Report

The manuscript layer is a DAG since 2026-09-10 (design and tracking sheet:
`~/.claude/plans/report-dag.md`). Four layers, each reading only the one
below: raw artifacts (run dirs, checkpoints, logs, memmaps, BAMs) -> collectors
(group `analysis`, CPU: ft_collect, pred_collect, collect_<exp>, ssl_collect,
dataset_inventory -> flat parquets under `data/02_analysis/`) -> anchors (the
analysis/ stats.json files a figure or table cites; since 2026-09-28 each new
one is a gwf target `anchor_<name>` in group `analysis`, registered with
`templates.report_script` and its shard or schema files as inputs, so the
number a figure draws is produced by the DAG and never by a by-hand run:
CLAUDE.md rule 8; the pre-2026-09-28 anchors were by-hand runs of the same
kind of bare script) -> renderers
(group `report`, one target per figure or table, registry
`scripts/utils/report_items.py`: script, inputs, outputs). Renderers are
leaves: a table never reads another table's csv.

```bash
gwf status -g report                 # nine renderers + report
gwf run --dry-run report collect_all # the stale set, in dependency order
gwf run report collect_all           # the standing pair: manuscript files + MANIFEST.json; every parquet + INDEX.md
python -m scripts.report_manifest --check    # after a checkout: outputs vs recorded input hashes
python -m pytest tests/test_report_registry.py -v
```

`report/MANIFEST.json` (the `report` target's output) records sha256 and size
of every renderer output and the sha256 of every declared input and script at
render time, plus the git commit. Committing it is the figure freeze.
`--check` closes the mtime hole (a checkout can leave a committed output
newer than an input whose content changed): it exits 1 listing items rendered
from other content or re-rendered without a manifest rewrite.

Adding a figure or table: one bare script under `report/<name>/` writing beside
itself, one `REPORT_ITEMS` entry naming the script, every file it reads and
every file it writes. `tests/test_report_registry.py` enforces the layer rule:
every path literal in the script is declared, every declared input exists and
is referenced, every declared output is written and unique, inputs are only
collected parquets / anchor stats / configs / schema files, and no renderer
reads results.csv, checkpoints, dumps, probe histories, slurm logs, or another
renderer's output. Inputs are declared as files, never directories (a
directory's mtime ignores changes inside it), globbed at workflow-definition
time; a new SSL milestone or memmap shard is seen on the next gwf call.
Developing a script by hand is fine (`python report/<name>/plot.py`); then
`gwf run report` registers the result in the manifest.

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
- The Gefion-era wrappers followed on 2026-08-25: ds_grid_v2.py, ft_grid.sh,
  reprobe_grid.sh, train_ssl.py, train_supervised.py and configs/supervised.yaml now
  live under `archive/` (the sbatch flow they served is documented in
  `docs/ft_pipeline_cookbook.md`, itself legacy). `ds_grid.py` and `ds_grid_v3.py`
  stay in `scripts/`: tests and the legacy checkpoint loader import them.
