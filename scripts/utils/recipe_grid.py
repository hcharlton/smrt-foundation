"""Recipe-grid expansion for fine-tune experiments.

A fine-tune config may carry a `recipe_axes:` block, a mapping of classifier
keys to lists of values:

    recipe_axes:
      head_lr: [3e-3, 1e-3, 3e-4]
      encoder_lr: [3e-4, 3e-5]
      pct_start: [0.1, 0.3]
      train_top_blocks: [null, 2]

The cartesian product is the recipe set. Each recipe gets a name built from
its values (`h3em3_e3em4_w0.1_topall`) and an overrides dict that the trainer
applies on top of the config's `classifier:` block. Runs land one directory
level deeper (`<exp>/<recipe>/<init>/<arch>/<leaf>`), the layout
ft_eval._collect_results already walks, and the recipe name becomes a target
name component (`ft_<exp>_<recipe>_<init>_<arch>_n<size>`).

Shared by workflow.py (the target registry; runs under the gwf conda env, so
this module stays torch-free) and scripts/finetune.py (applies the overrides
handed over on the command line). One definition of the expansion and of the
name format, so the registry and the trainer cannot disagree.

PyYAML reads dot-less scientific notation (`3e-4`) as a string; values are
coerced here so the axes may be written either way.
"""
import itertools
import re

# gwf's target-name rule (gwf.utils.is_valid_name). Recipe names are target
# name components, so they must satisfy it: no dashes, so 3e-3 -> 3em3.
_GWF_NAME = re.compile(r'^[a-zA-Z_][a-zA-Z0-9._]*$')

# Name prefixes per axis key; unknown keys use the key itself. The last three
# were added 2026-10-16 for the from-scratch recipe search (lr3em4_wd0.02_bs512);
# no earlier recipe used those keys, so every existing name is unchanged.
_PREFIX = {'head_lr': 'h', 'encoder_lr': 'e', 'pct_start': 'w',
           'train_top_blocks': 'top',
           'max_lr': 'lr', 'weight_decay': 'wd', 'batch_size': 'bs'}


def parse_override(text):
    """Scalar text -> typed value: null/none -> None, then int, float, str."""
    s = str(text).strip()
    if s.lower() in ('null', 'none', '~'):
        return None
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def format_override(key, value):
    """`key=value` for the trainer CLI; parse_override(value) round-trips
    (str(0.003) == '0.003', str(3e-05) == '3e-05', both parse as float)."""
    return f"{key}={'null' if value is None else value}"


def _fmt_small_float(v):
    """Shortest exponent form that round-trips, dash-free: 0.003 -> '3em3',
    2.5e-4 -> '2.5em4'."""
    for precision in range(0, 8):
        s = f'{v:.{precision}e}'
        if float(s) == v:
            break
    mantissa, exponent = s.split('e')
    sign = 'm' if exponent.startswith('-') else 'p'
    return f'{mantissa}e{sign}{int(exponent[1:])}'


def format_axis_value(key, value):
    """One name component: `h3em3`, `w0.1`, `top2`, `topall`."""
    prefix = _PREFIX.get(key, key)
    if value is None:
        return f"{prefix}{'all' if key == 'train_top_blocks' else 'none'}"
    if isinstance(value, float) and abs(value) < 0.01:
        return f'{prefix}{_fmt_small_float(value)}'
    return f'{prefix}{value}'


def recipe_name(overrides):
    """The name of one recipe from its {classifier_key: value} overrides, in
    the dict's key order: `lr3em4_wd0.02_bs512`. The single definition behind
    a grid's names and a `recipes_by_cell` config's per-cell names."""
    name = '_'.join(format_axis_value(k, v) for k, v in overrides.items())
    if not _GWF_NAME.match(name):
        raise ValueError(f'recipe name {name!r} is not a valid gwf name component')
    return name


def expand_recipe_axes(axes):
    """{recipe_name: {classifier_key: value}} over the cartesian product of
    `axes`, in itertools.product order (first key slowest). No axes -> the
    single unnamed recipe {None: {}} so callers need no special case."""
    if not axes:
        return {None: {}}
    keys = list(axes)
    values = [[parse_override(v) if isinstance(v, str) else v for v in axes[k]]
              for k in keys]
    for key, vals in zip(keys, values):
        if len(set(vals)) != len(vals):
            raise ValueError(f'recipe axis {key!r} has duplicate values: {vals}')
    recipes = {}
    for combo in itertools.product(*values):
        overrides = dict(zip(keys, combo))
        name = recipe_name(overrides)
        if name in recipes:
            raise ValueError(f'duplicate recipe name {name!r}')
        recipes[name] = overrides
    return recipes


def cell_recipes(config):
    """{(arch, train_size): {recipe_name: overrides}} for every cell a fine-tune
    config runs. `recipe_axes` puts the same grid in every cell (and no key at
    all the single unnamed recipe {None: {}}); `recipes_by_cell`, a mapping
    arch -> train_size -> {classifier key: value}, puts one named recipe in each
    listed cell and nothing in the others (2026-10-16, the confirmation stage of
    the from-scratch recipe search: the winner of each cell). The two keys are
    exclusive; a cell outside architectures x train_sizes is an error."""
    axes, by_cell = config.get('recipe_axes'), config.get('recipes_by_cell')
    if axes and by_cell:
        raise ValueError('recipe_axes and recipes_by_cell are exclusive')
    archs, sizes = list(config['architectures']), list(config['train_sizes'])
    if by_cell is None:
        grid = expand_recipe_axes(axes)
        return {(a, s): grid for a in archs for s in sizes}
    unknown = [(a, s) for a, m in by_cell.items() for s in (m or {})
               if a not in archs or s not in sizes]
    if unknown:
        raise ValueError(f'recipes_by_cell names cells outside architectures x train_sizes: {unknown}')
    cells = {}
    for a in archs:
        for s in sizes:
            overrides = (by_cell.get(a) or {}).get(s)
            if not overrides:
                cells[(a, s)] = {}
                continue
            overrides = {k: parse_override(v) if isinstance(v, str) else v for k, v in overrides.items()}
            cells[(a, s)] = {recipe_name(overrides): overrides}
    return cells
