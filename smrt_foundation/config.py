"""The fine-tuning method as data: every default and every experiment is defined here and nowhere else.

Frozen dataclasses, standard library only, because the environment that runs gwf imports this file to
build the DAG. `EXPERIMENTS` is the registry workflow.py iterates; `runs(experiment)` is every run of one
entry. Changing a field of an experiment that has completed runs means a new entry under a new name:
code is not a declared input of any run target, so an edit in place would leave the old runs on disk
under a definition that no longer describes them.
"""
import itertools
from dataclasses import asdict, dataclass, field, replace

RUN_ROOT = 'data/03_runs'
PARTITIONS = 'data/02_analysis/partitions.parquet'
ENDPOINTS = 'data/02_analysis/endpoints.parquet'
ORACLE = 'data/02_analysis/encoder_oracle.json'
PROBE_CURVES = 'data/02_analysis/ssl64_probe_curves.parquet'
WINNERS = 'data/02_analysis/scratch_winners.parquet'


# ---- architectures and their pretrained encoders

@dataclass(frozen=True)
class Arch:
    name: str
    d_model: int
    n_layers: int
    n_head: int                    # must equal the pretraining run's: a mismatch loads without error
    context: int = 32
    encoder_dir: str = ''          # the pretraining run; milestones are <encoder_dir>/checkpoints/step_<N>.pt
    last_step: int = 0
    milestone_every: int = 10_000  # the grid the pretraining run saved on


_ENCODERS = 'scripts/experiments/ssl_64_autoencoder_indexed'
ARCHS = {
    'd128_L4': Arch('d128_L4', 128, 4, 2, encoder_dir=f'{_ENCODERS}/size_d128_L4', last_step=2_400_000),
    'd256_L8': Arch('d256_L8', 256, 8, 4, encoder_dir=f'{_ENCODERS}/size_d256_L8', last_step=4_390_000),
    'd512_L8': Arch('d512_L8', 512, 8, 8, encoder_dir=f'{_ENCODERS}/size_d512_L8', last_step=5_230_000),
    'd768_L8': Arch('d768_L8', 768, 8, 12, encoder_dir=f'{_ENCODERS}/size_d768_L8', last_step=5_700_000),
}


def milestones(arch, k):
    """The candidate milestones of the budgeted probe: for k > 0 the k evenly spaced steps
    i * last_step / k, each floored to the saved grid; for k = 0 every saved milestone. Both lists
    end at the last milestone, hold no step 0 (the untrained encoder is the random init) and are
    fixed without a label."""
    if k < 0:
        raise ValueError(f'n_milestones must be 0 or positive, got {k}')
    every = arch.milestone_every
    if k == 0:
        return tuple(range(every, arch.last_step + 1, every))
    return tuple(i * arch.last_step // k // every * every for i in range(1, k + 1))


def milestone_path(arch, step):
    return f'{arch.encoder_dir}/checkpoints/step_{step}.pt'


# ---- recipes

@dataclass(frozen=True)
class Recipe:
    name: str
    freeze_encoder: bool
    head_lr: float = 3e-3
    encoder_lr: float = 3e-5       # inert when freeze_encoder
    weight_decay: float = 0.02
    warmup: float = 0.3            # share of the steps before the cosine decay
    batch_size: int = 512          # capped at the training half
    max_epochs: int = 60
    min_steps: int = 100
    max_steps: int = 312_500
    n_evals: int = 40              # geometric schedule to the last step
    first_eval_step: int = 100     # clamped: first = min(first_eval_step, max(1, total_steps // n_evals))
    label_smoothing: float = 0.0


STABLE = Recipe('stable', freeze_encoder=False)
FROZEN = Recipe('frozen', freeze_encoder=True, warmup=0.1, max_epochs=20, max_steps=400_000)


# ---- benchmarks

@dataclass(frozen=True)
class Benchmark:
    name: str                      # 'cpg' | 'm6a'
    pos_root: str                  # memmap roots; the splits are <root>/train and <root>/val3
    neg_root: str
    endpoint: str                  # 'balanced_1m' | 'natural_1m': the val3 subset every run is scored on
    endpoint_metric: str           # 'auroc' | 'auprc'
    pos_molecule_rows: int         # consecutive rows one molecule holds in the positive pool, and in the
    neg_molecule_rows: int         # negative pool: the largest stride of a spread label block
    endpoint_rows: int = 1_000_000
    selection_metric: str = 'auroc'


_STORES = 'data/01_processed/val_sets'
# 5mC: one library per class, about 173 CpG windows per molecule in either (290 molecules in 50,000 rows).
# m6A: both classes come from the same fibres, about 50 positive and 336 negative rows of a fibre in a row.
CPG = Benchmark('cpg', f'{_STORES}/cpg_pos_v3.memmap', f'{_STORES}/cpg_neg_v3.memmap', 'balanced_1m', 'auroc', 173, 173)
M6A = Benchmark('m6a', f'{_STORES}/m6a_2_2.memmap/pos', f'{_STORES}/m6a_2_2.memmap/neg', 'natural_1m', 'auprc', 51, 337)


# ---- the label ladder

@dataclass(frozen=True)
class Ladder:
    rungs: dict                    # label -> total labels of the rung, half for training, half for selection
    replicates: dict               # label -> replicate count, the same for every series
    layout: str = 'spread'         # 'spread': a label block takes rows about one molecule apart;
                                   # 'consecutive': it takes adjacent rows, the windows of a few molecules
    selection_cap: int = 1_000_000 # rows of the selection half, total
    probe_max_rows: int = 100_000  # rows of each half the milestone probe reads, total


_RUNGS = {'1k': 1_000, '2k': 2_000, '3k': 3_000, '5k': 5_000, '10k': 10_000, '30k': 30_000, '50k': 50_000,
          '100k': 100_000, '300k': 300_000, '500k': 500_000, '1M': 1_000_000, '3M': 3_000_000, '5M': 5_000_000}
LADDER = Ladder(rungs=_RUNGS, replicates={rung: 25 if labels <= 50_000 else 5 for rung, labels in _RUNGS.items()})
LADDER_M6A = replace(LADDER, replicates={**LADDER.replicates, '5M': 4})   # five do not fit the m6A positives
CONSECUTIVE, CONSECUTIVE_M6A = replace(LADDER, layout='consecutive'), replace(LADDER_M6A, layout='consecutive')


# ---- inits

@dataclass(frozen=True)
class Init:
    name: str                      # 'random' | 'ssl' | 'ssl_last' | 'ssl_oracle'
    rule: str                      # 'none' | 'probe' | 'last' | 'oracle': how the milestone is chosen


RANDOM = Init('random', 'none')            # no encoder is loaded
SSL = Init('ssl', 'probe')                 # the milestone the budgeted probe picks on the run's own labels
SSL_LAST = Init('ssl_last', 'last')        # reference: the last milestone, which costs no label
SSL_ORACLE = Init('ssl_oracle', 'oracle')  # reference: the best milestone of the in-training probe curve


# ---- the from-scratch recipe search

@dataclass(frozen=True)
class SearchGrid:
    max_lr: tuple = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
    weight_decay: tuple = (0, 0.02, 0.1, 0.3)
    batch_size: tuple = (64, 512)
    steps: int = 10_000            # min_steps = max_steps = steps
    first_eval_step: int = 20
    rungs: tuple = ('1k', '2k', '5k', '10k')
    replicates: tuple = (25, 26, 27)   # three chunks outside the arms' 0..24; the winner of a (width, rung)
                                       # has the highest mean over them of the selected AUROC


def _small(value):
    """0.003 -> '3em3': the shortest exponent form that round-trips, without a dash."""
    text = next(t for t in (f'{value:.{p}e}' for p in range(8)) if float(t) == value)
    mantissa, exponent = text.split('e')
    return f"{mantissa}e{'m' if exponent[0] == '-' else 'p'}{int(exponent[1:])}"


def _cells(grid):
    """{name: (max_lr, weight_decay, batch_size)} over the grid, in grid order (first axis slowest)."""
    return {f'lr{_small(lr)}_wd{wd}_bs{bs}': (lr, wd, bs)
            for lr, wd, bs in itertools.product(grid.max_lr, grid.weight_decay, grid.batch_size)}


def recipe_of(grid, cell):
    """The Recipe of the search cell named `cell` (lr1em3_wd0.02_bs512): one rate for head and encoder,
    the cell's weight decay and batch size, the grid's fixed step count, the rest from STABLE."""
    lr, wd, bs = _cells(grid)[cell]
    return replace(STABLE, name=cell, head_lr=lr, encoder_lr=lr, weight_decay=wd, batch_size=bs,
                   min_steps=grid.steps, max_steps=grid.steps, first_eval_step=grid.first_eval_step)


# ---- experiments

# by rung: up to 1M labels on gpu-short (2 h cap; the d768 fine-tune at 1M takes about 52 min on an L40S), 3M and 5M on gpu-h200
_SHORT = {'partition': 'gpu-short', 'walltime': '02:00:00', 'cores': 8, 'memory': '64gb', 'gpus': 1}
_LARGE = {'partition': 'gpu-h200', 'walltime': '04:00:00', 'cores': 8, 'memory': '64gb', 'gpus': 1}


@dataclass(frozen=True)
class Experiment:
    name: str
    benchmark: Benchmark
    recipe: Recipe
    inits: tuple
    ladder: Ladder
    widths: tuple = tuple(ARCHS)
    rungs: tuple | None = None                # None = every rung of the ladder
    n_milestones: int = 16                    # candidates of the budgeted milestone probe; 0 = every saved one
    checkpoint_rules: tuple = ('selected',)   # states written as ckpt_<rule>.pt
    scored_rules: tuple = ('selected',)       # states scored on the val3 endpoint inside the run
    search: SearchGrid | None = None          # set: every run is one cell of the grid on its replicates
    recipe_from: str | None = None            # set: the recipe is the winner in this parquet, read at run time
    resources: dict = field(default_factory=lambda: {rung: _SHORT if labels <= 1_000_000 else _LARGE
                                                      for rung, labels in _RUNGS.items()})


SEARCH = SearchGrid()
BOTH = ('selected', 'last')
SMALL = ('1k', '2k', '3k', '5k', '10k')       # the rungs of the consecutive arm
EXPERIMENTS = {e.name: e for e in (
    Experiment('cpg_finetune', CPG, STABLE, (RANDOM, SSL, SSL_LAST, SSL_ORACLE), LADDER, scored_rules=BOTH),
    Experiment('cpg_frozen', CPG, FROZEN, (SSL, SSL_LAST, SSL_ORACLE, RANDOM), LADDER, scored_rules=BOTH),
    Experiment('m6a_finetune', M6A, STABLE, (RANDOM, SSL, SSL_LAST, SSL_ORACLE), LADDER_M6A, scored_rules=BOTH),
    Experiment('m6a_frozen', M6A, FROZEN, (SSL, SSL_LAST, SSL_ORACLE, RANDOM), LADDER_M6A, scored_rules=BOTH),
    Experiment('cpg_scratch_search', CPG, STABLE, (RANDOM,), LADDER, rungs=SEARCH.rungs, search=SEARCH,
               checkpoint_rules=(), scored_rules=()),
    Experiment('cpg_scratch_tuned', CPG, STABLE, (RANDOM,), LADDER, rungs=SEARCH.rungs, recipe_from=WINNERS),
    # the consecutive arm: the three main series on budgets that are the windows of a few molecules; scored, not saved
    Experiment('cpg_finetune_consecutive', CPG, STABLE, (RANDOM, SSL), CONSECUTIVE, rungs=SMALL,
               checkpoint_rules=(), scored_rules=BOTH),
    Experiment('cpg_frozen_consecutive', CPG, FROZEN, (SSL,), CONSECUTIVE, rungs=SMALL,
               checkpoint_rules=(), scored_rules=BOTH),
    Experiment('m6a_finetune_consecutive', M6A, STABLE, (RANDOM, SSL), CONSECUTIVE_M6A, rungs=SMALL,
               checkpoint_rules=(), scored_rules=BOTH),
    Experiment('m6a_frozen_consecutive', M6A, FROZEN, (SSL,), CONSECUTIVE_M6A, rungs=SMALL,
               checkpoint_rules=(), scored_rules=BOTH),
)}


# ---- runs

@dataclass(frozen=True)
class Run:
    experiment: Experiment
    arch: Arch
    init: Init
    rung: str
    rep: int
    recipe: str | None             # the recipe's name; None where it is read at run time (recipe_from)

    @property
    def partition(self):
        """The key of partitions.parquet: the label blocks this run shares with every width, init and recipe."""
        return f'{self.experiment.benchmark.name}/{self.experiment.ladder.layout}/n{self.rung}/r{self.rep:02d}'

    @property
    def seed(self):
        return 42 + self.rep


def runs(experiment):
    """Every Run of one experiment. Every init has the ladder's replicates at a rung, so the series
    are paired replicate by replicate; a search experiment runs each of its cells on the grid's replicates."""
    ladder = experiment.ladder
    if experiment.search:
        names = tuple(_cells(experiment.search))
    else:
        names = (None if experiment.recipe_from else experiment.recipe.name,)
    for width in experiment.widths:
        for init in experiment.inits:
            for rung in experiment.rungs or tuple(ladder.rungs):
                for rep in experiment.search.replicates if experiment.search else range(ladder.replicates[rung]):
                    for name in names:
                        yield Run(experiment, ARCHS[width], init, rung, rep, name)


def n_runs():
    return sum(1 for experiment in EXPERIMENTS.values() for _ in runs(experiment))


def run_dir(run):
    """data/03_runs/<experiment>/<arch>/<init>/n<rung>/r<rep>, one level deeper for a search cell."""
    path = f'{RUN_ROOT}/{run.experiment.name}/{run.arch.name}/{run.init.name}/n{run.rung}/r{run.rep:02d}'
    return f'{path}/{run.recipe}' if run.experiment.search else path


def target_name(run):
    name = f'ft_{run.experiment.name}_{run.arch.name}_{run.init.name}_n{run.rung}_r{run.rep}'
    return f'{name}_{run.recipe}' if run.experiment.search else name


def resolved(run):
    """The definition of one run as a nested dict, the `config` block of its run.json."""
    experiment = run.experiment
    if experiment.search:
        recipe = asdict(recipe_of(experiment.search, run.recipe))
    else:
        recipe = {'from': experiment.recipe_from} if experiment.recipe_from else asdict(experiment.recipe)
    return {
        'experiment': experiment.name, 'benchmark': asdict(experiment.benchmark), 'arch': asdict(run.arch),
        'init': asdict(run.init), 'recipe': recipe, 'rung': run.rung, 'rung_labels': experiment.ladder.rungs[run.rung],
        'rep': run.rep, 'seed': run.seed, 'partition': run.partition, 'n_milestones': experiment.n_milestones,
        'checkpoint_rules': list(experiment.checkpoint_rules), 'scored_rules': list(experiment.scored_rules),
        'layout': experiment.ladder.layout, 'selection_cap': experiment.ladder.selection_cap,
        'probe_max_rows': experiment.ladder.probe_max_rows,
    }
