"""
Single-combo CpG methylation fine-tune trainer.

Trains ONE (architecture, encoder-init, train_size) fine-tune run on ONE GPU and
writes `best_ckpt.pt` + `results.csv`. This is the "Finetune exp_i" box of
report/finetuning.jpg: load the ArgMax-selected SSL encoder, fine-tune on labeled
CpG windows, and save the best-val checkpoint (the fine-tune ArgMax).

Dispatch is external. The gwf workflow (`workflow.py:register_finetune`) expands a
config's `architectures x inits x train_sizes` grid into one single-GPU target per
combo; `auto_best` inits arrive as an `auto_best:<ssl_dir>` token and are resolved
here at run time, after any upstream reprobe has refreshed the probe CSV. Because this script
trains exactly one combo, it stays small enough to read top-to-bottom and edit
directly -- that is the point. The pieces you are most likely to change each have
their own function: build_model, load_encoder, build_optimizer, finetune.

    python -m scripts.finetune --config <cfg.yaml> \
        --arch d768_L8 --init ssl_58_best --checkpoint <path|none|auto_best:<ssl_dir>> \
        --train-size 100000 --out-dir <exp>/<init>/<arch>/n100000 [--gpu 0] [--rep r]

Replicates: `--rep r` trains on a disjoint chunk of the train pool (per-class
offset r * train_size) with seed 42 + r; rep 0 is byte-identical to the
original single runs. The mapping is defined here only -- the workflow loops
rep indices and the out_dir leaf gains an `_r<rep>` suffix for rep > 0.

Recipe grids: `--recipe <name> --override key=value ...` applies per-cell
classifier overrides (scripts/utils/recipe_grid.py expands a config's
`recipe_axes` block into names + overrides; the workflow emits one flag per
axis). The run dir gains a `<recipe>/` level above `<init>/`. Overrides may
set `train_top_blocks: k` for a partial fine-tune: encoder frozen except its
top k transformer blocks, head trainable (between freeze_encoder and joint).

Winning recipe (supervised_54 'sane_lr'; see docs/experiment_log.md): full
fine-tune with decoupled LR (head 3e-3, encoder 3e-4), cosine schedule, and
best-val-checkpoint selection. Best-checkpoint selection is load-bearing: at high
capacity val-accuracy collapses toward 0.5 late in training while AUROC holds, so
the last checkpoint is often a coin-flip and the ArgMax is what salvages it.
"""

import argparse
import csv
import math
import os
import subprocess

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.classification import (
    BinaryF1Score, BinaryAUROC, BinaryAveragePrecision, BinaryAccuracy,
)
from accelerate.utils import set_seed

from smrt_foundation.dataset import LabeledMemmapDataset
from smrt_foundation.model import DirectClassifierSmallRF, DirectClassifierMidLayer
from smrt_foundation.normalization import KineticsNorm
from smrt_foundation.optim import get_cosine_schedule_with_warmup
from scripts.utils.select_best_ssl_checkpoint import select_best_ssl_checkpoint
from scripts.utils.recipe_grid import parse_override


# Classifier defaults. A config's `classifier:` block overrides these. The LR
# knobs default to None, meaning "use max_lr for the whole model"; set head_lr /
# encoder_lr to different numbers for the decoupled-LR recipe.
DEFAULT_CLASSIFIER = {
    'context': 32,
    'weight_decay': 0.02,
    'pct_start': 0.1,
    'batch_size': 512,
    'max_lr': 3e-3,
    'head_lr': None,          # None -> max_lr
    'encoder_lr': None,       # None -> max_lr (set below max_lr for the winning recipe)
    'label_smoothing': 0.0,   # >0 smooths BCE targets toward 0.5
    'freeze_encoder': False,  # True == linear probe (head-only optimisation)
    'train_top_blocks': None, # k: encoder frozen except its top k transformer blocks; None = all
    'select_metric': 'accuracy',  # which val metric picks best_ckpt: accuracy|auroc|auprc|f1|loss
}

# The first 17 columns are the original layout; provenance columns are appended
# at the tail (replicates 2026-09-01, recipe grids 2026-09-04) so positional
# readers of the original block stay valid.
CSV_HEADER = [
    'arch_name', 'init_name', 'train_size', 'train_bs',
    'max_lr', 'head_lr', 'encoder_lr', 'label_smoothing',
    'eval_point', 'step', 'train_loss', 'val_loss',
    'val_f1', 'val_auroc', 'val_auprc', 'val_accuracy',
    'epochs_completed',
    'rep', 'seed', 'subset_offset',
    'recipe', 'pct_start', 'train_top_blocks',
]


# ---------------------------------------------------------------------------
# Small self-contained helpers (kept here so finetune.py has no dependency on
# the legacy ds_grid.py grid trainer)
# ---------------------------------------------------------------------------

def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except Exception:
        return "unknown"


def plan_batch_size(c, n):
    """Batch size for `n` examples: the configured batch_size, capped at n."""
    return min(c['batch_size'], n)


def compute_step_budget(train_size, batch_size, scaling):
    """(total_steps, steps_per_epoch, eval_steps) with a geomspace eval schedule.
    total_steps = clamp(max_epochs*steps_per_epoch, min_steps, max_steps)."""
    steps_per_epoch = math.ceil(train_size / batch_size)
    total_steps = min(
        max(scaling['max_epochs'] * steps_per_epoch, scaling['min_steps']),
        scaling['max_steps'],
    )
    first_eval = min(scaling['first_eval_step'], max(1, total_steps // scaling['n_evals']))
    eval_steps = sorted(set(
        np.geomspace(first_eval, total_steps, scaling['n_evals']).astype(int).tolist()
    ))
    return total_steps, steps_per_epoch, eval_steps


def preload_to_gpu(dataset, device):
    """Materialise an entire dataset onto `device` as (x, y) tensors. Fine-tune
    train/val sets are small enough to live resident on one GPU, which removes
    the dataloader from the step loop entirely."""
    pin = torch.cuda.is_available()
    loader = DataLoader(dataset, batch_size=8192, num_workers=4, pin_memory=pin, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def build_metrics(device):
    return {
        'f1': BinaryF1Score().to(device),
        'auroc': BinaryAUROC().to(device),
        'auprc': BinaryAveragePrecision().to(device),
        'accuracy': BinaryAccuracy().to(device),
    }


def evaluate(model, val_x, val_y, batch_size, metrics, criterion):
    model.eval()
    amp_dev = 'cuda' if val_x.is_cuda else 'cpu'
    val_loss_sum, val_samples = 0.0, 0
    for i in range(0, len(val_x), batch_size):
        vx, vy = val_x[i:i + batch_size], val_y[i:i + batch_size]
        with torch.no_grad(), torch.autocast(amp_dev, dtype=torch.bfloat16, enabled=val_x.is_cuda):
            vlogits = model(vx)
            vloss = criterion(vlogits, vy.unsqueeze(1))
        # Sample-weighted: a mean over batch means would overweight the partial
        # last batch, and this loss drives early stopping.
        val_loss_sum += vloss.item() * len(vx)
        val_samples += len(vx)
        vy_hat = (vlogits > 0).squeeze(-1)
        vy_int = vy.long()
        metrics['f1'].update(vy_hat, vy_int)
        metrics['auroc'].update(vlogits.squeeze(-1).float(), vy_int)
        metrics['auprc'].update(vlogits.squeeze(-1).float(), vy_int)
        metrics['accuracy'].update(vy_hat, vy_int)
    avg_val_loss = val_loss_sum / max(val_samples, 1)
    results = {name: m.compute().item() for name, m in metrics.items()}
    for m in metrics.values():
        m.reset()
    return results, avg_val_loss


# ---------------------------------------------------------------------------
# Config + combo resolution
# ---------------------------------------------------------------------------

REQUIRED_KEYS = [
    'pos_data_train', 'neg_data_train', 'pos_data_val', 'neg_data_val',
    'architectures', 'classifier', 'scaling',
]


def load_config(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    for k in REQUIRED_KEYS:
        assert k in config, f"missing required config key: {k}"
    config['classifier'] = DEFAULT_CLASSIFIER | config['classifier']
    sm = config['classifier']['select_metric']
    assert sm in {'accuracy', 'auroc', 'auprc', 'f1', 'loss'}, \
        f"select_metric {sm!r} not one of accuracy|auroc|auprc|f1|loss"
    config['git_hash'] = git_hash()
    return config


def apply_overrides(config, items):
    """Apply `key=value` classifier overrides (a recipe grid's per-cell values)
    on top of the loaded config. Keys must already exist in the classifier
    block, so a typo cannot add an inert knob. Returns the typed overrides
    for provenance (checkpoint + TensorBoard config text)."""
    overrides = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f"--override expects KEY=VALUE, got {item!r}")
        key, text = item.split('=', 1)
        if key not in config['classifier']:
            raise KeyError(f"--override {key!r} is not a classifier key: "
                           f"{sorted(config['classifier'])}")
        overrides[key] = parse_override(text)
    config['classifier'].update(overrides)
    return overrides


def resolve_arch(config, arch_name):
    """Merge architectures[arch_name] with the shared context. `readout_layer`
    (optional) selects a middle transformer layer; None means top-layer read-out."""
    if arch_name not in config['architectures']:
        raise KeyError(f"arch {arch_name!r} not in config.architectures {list(config['architectures'])}")
    a = dict(config['architectures'][arch_name])
    for k in ('d_model', 'n_layers', 'n_head'):
        if k not in a:
            raise ValueError(f"architecture {arch_name!r} missing {k!r}")
    a['context'] = config['classifier']['context']
    a.setdefault('readout_layer', None)
    a['name'] = arch_name
    return a


def resolve_checkpoint(spec):
    """None/'none' -> random init. 'auto_best:<ssl_dir>' -> best-probe milestone,
    resolved here at run time (the gwf workflow passes the token through
    unresolved so the selection honours a reprobe-refreshed CSV, not the winner
    at graph-build time). Otherwise an absolute path."""
    if spec is None or spec.lower() == 'none':
        return None
    if spec.startswith('auto_best:'):
        return select_best_ssl_checkpoint(spec.split(':', 1)[1])
    return os.path.abspath(os.path.expandvars(spec))


# ---------------------------------------------------------------------------
# Model, encoder load, optimizer  (the parts you are most likely to edit)
# ---------------------------------------------------------------------------

def build_model(arch):
    """One classifier. Default is DirectClassifierSmallRF (matches the small-RF
    ssl_58 encoders) reading the centre latent of the top transformer layer. Set
    `readout_layer` on the arch to read a middle layer instead -- a knob, not a
    treatment. To try a different head, edit here."""
    d, L, H, ctx = arch['d_model'], arch['n_layers'], arch['n_head'], arch['context']
    layer = arch.get('readout_layer')
    if layer is None:
        return DirectClassifierSmallRF(d, L, H, ctx)
    return DirectClassifierMidLayer(d, L, H, ctx, layer_idx=layer, cnn_variant='small_rf')


def load_encoder(model, checkpoint_path):
    """Load the encoder weights from an SSL milestone. The positional-encoding
    buffer is dropped when its shape differs (SSL trains at a longer context than
    the ctx=32 fine-tune), which is the only expected 'missing' key."""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    enc = ckpt['encoder_state_dict']
    enc = {k: v for k, v in enc.items()
           if not (k == 'pe.pe' and v.shape != model.encoder.pe.pe.shape)}
    missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
    print(f"  loaded encoder from {checkpoint_path}")
    if missing:
        print(f"    missing (expected for PE): {missing[:4]}{'...' if len(missing) > 4 else ''}")
    if unexpected:
        print(f"    unexpected: {unexpected[:4]}{'...' if len(unexpected) > 4 else ''}")
    return model


def _is_head_param(name):
    """Head params stay trainable under freeze_encoder and pick up head_lr.
    DirectClassifier* stores the head as `head`; the mid-layer read-out adds a
    pre-head LayerNorm at `head_ln`."""
    return name.startswith('head.') or name.startswith('head_ln.')


def build_optimizer(model, c, total_steps):
    """AdamW under one cosine schedule over the TRAINABLE parameters.

    What trains:
      - freeze_encoder: head only (linear probe).
      - train_top_blocks = k: head + the encoder's top k transformer blocks;
        embedding, CNN and the lower blocks stay frozen (partial fine-tune).
      - otherwise: everything.
    How it is grouped:
      - head_lr != encoder_lr: two param groups (the decoupled-LR recipe).
      - otherwise: one group at head_lr (== encoder_lr; both equal max_lr for
        every config that leaves them unset or ties all three).
    Returns (optimizer, scheduler, head_lr, encoder_lr) -- the last two for logging."""
    max_lr = float(c['max_lr'])
    head_lr = float(c['head_lr']) if c.get('head_lr') is not None else max_lr
    encoder_lr = float(c['encoder_lr']) if c.get('encoder_lr') is not None else max_lr
    wd = float(c['weight_decay'])
    pct_start = float(c['pct_start'])
    top_k = c.get('train_top_blocks')

    if c.get('freeze_encoder'):
        if top_k is not None:
            raise ValueError('train_top_blocks conflicts with freeze_encoder: set one of them')
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    elif top_k is not None:
        blocks = model.encoder.blocks
        top_k = int(top_k)
        if not 1 <= top_k <= len(blocks):
            raise ValueError(f'train_top_blocks={top_k} outside 1..{len(blocks)} for this arch')
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for block in blocks[len(blocks) - top_k:]:
            for p in block.parameters():
                p.requires_grad_(True)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    head_params = [p for n, p in trainable if _is_head_param(n)]
    enc_params = [p for n, p in trainable if not _is_head_param(n)]
    if c.get('freeze_encoder'):
        opt = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=wd)
        encoder_lr = 0.0
    elif head_lr != encoder_lr:
        opt = torch.optim.AdamW(
            [{'params': head_params, 'lr': head_lr},
             {'params': enc_params, 'lr': encoder_lr}],
            weight_decay=wd,
        )
    else:
        opt = torch.optim.AdamW(head_params + enc_params, lr=head_lr, weight_decay=wd)

    sched = get_cosine_schedule_with_warmup(opt, total_steps=total_steps, pct_start=pct_start)
    return opt, sched, head_lr, encoder_lr


def smooth_targets(target, label_smoothing):
    """{0,1} -> {ls/2, 1-ls/2}. label_smoothing <= 0 is the identity."""
    if label_smoothing <= 0.0:
        return target
    return target * (1.0 - label_smoothing) + 0.5 * label_smoothing


# ---------------------------------------------------------------------------
# Data + training loop
# ---------------------------------------------------------------------------

def prepare_data(config, train_size, device, tag, subset_offset=0):
    """Compute the train-derived norm, then preload balanced train/val to `device`.
    Returns (train_x, train_y, val_x, val_y, norm_fn); norm_fn's stats are bundled
    into the saved checkpoint so inference reproduces the exact normalisation.
    `subset_offset` shifts the train chunk (replicates); the norm is derived from
    the same chunk the replicate trains on. val2 is never offset."""
    norm_ds = LabeledMemmapDataset(
        config['pos_data_train'], config['neg_data_train'], limit=train_size,
        offset=subset_offset,
    )
    norm_fn = KineticsNorm(norm_ds, log_transform=True)
    del norm_ds
    print(f"{tag} KineticsNorm means={norm_fn.means.tolist()} stds={norm_fn.stds.tolist()}")

    train_ds = LabeledMemmapDataset(
        config['pos_data_train'], config['neg_data_train'],
        limit=train_size, norm_fn=norm_fn, balance=True, offset=subset_offset,
    )
    val_ds = LabeledMemmapDataset(
        config['pos_data_val'], config['neg_data_val'],
        limit=config['scaling']['val_limit'], norm_fn=norm_fn, balance=True,
    )
    train_x, train_y = preload_to_gpu(train_ds, device)
    val_x, val_y = preload_to_gpu(val_ds, device)
    print(f"{tag} preloaded -- train {tuple(train_x.shape)}, val {tuple(val_x.shape)}")
    del train_ds, val_ds
    return train_x, train_y, val_x, val_y, norm_fn


def finetune(model, optimizer, scheduler, criterion, metrics,
             train_x, train_y, val_x, val_y, plan, c, arch, init_name,
             out_dir, norm_fn, config, head_lr, encoder_lr, tag):
    """Step loop: sample-with-replacement batches, eval on the geomspace schedule,
    save the best-`select_metric` checkpoint. Returns the number of eval points."""
    total_steps = plan['total_steps']
    steps_per_epoch = plan['steps_per_epoch']
    eval_steps = set(plan['eval_steps'])
    n_evals = len(plan['eval_steps'])
    train_bs = plan['train_bs']
    eval_bs = c['batch_size']
    ls = float(c.get('label_smoothing', 0.0))
    select_metric = c.get('select_metric', 'accuracy')
    patience = int(config['scaling'].get('early_stop_patience', 0))
    min_evals = int(config['scaling'].get('early_stop_min_evals', 0))
    n_train = len(train_x)
    amp_dev = 'cuda' if train_x.is_cuda else 'cpu'
    amp_on = train_x.is_cuda

    # 'training_logs' (not 'tb') so the event files fall under .gitignore's
    # `training_logs/` rule -- keeps TensorBoard out of version control, matching
    # the SSL/ds_grid convention.
    writer = SummaryWriter(log_dir=os.path.join(out_dir, 'training_logs'))
    writer.add_text("config", f"```yaml\n{yaml.dump(config, indent=2)}\n```", 0)
    csv_file = open(os.path.join(out_dir, 'results.csv'), 'w', newline='')
    w = csv.writer(csv_file)
    w.writerow(CSV_HEADER)
    csv_file.flush()

    print(f"{tag} eval schedule ({n_evals} pts): {plan['eval_steps'][:5]}"
          f"{'...' if n_evals > 5 else ''}")

    def save_checkpoint(fname, sel_metric, sel_score, step, results):
        unwrapped = model._orig_mod if hasattr(model, '_orig_mod') else model
        torch.save({
            'model_state_dict': unwrapped.state_dict(),
            'encoder_state_dict': unwrapped.encoder.state_dict(),
            'config': config,
            'arch': arch,
            'arch_name': arch['name'],
            'init_name': init_name,
            'train_size': plan['train_size'],
            'rep': plan['rep'],
            'seed': plan['seed'],
            'subset_offset': plan['subset_offset'],
            'recipe': plan.get('recipe'),
            'recipe_overrides': plan.get('recipe_overrides') or {},
            'step': step,
            'select_metric': sel_metric,
            'best_score': sel_score,
            'best_val_accuracy': results['accuracy'],
            **norm_fn.save_stats(),
        }, os.path.join(out_dir, fname))

    best = float('-inf')
    best_auroc = float('-inf')
    best_val_loss, stale = float('inf'), 0
    interval_loss, since, eval_point = 0.0, 0, 0
    for step in range(1, total_steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (train_bs,), device=train_x.device)
        x, y = train_x[idx], train_y[idx]
        with torch.autocast(amp_dev, dtype=torch.bfloat16, enabled=amp_on):
            logits = model(x)
            loss = criterion(logits, smooth_targets(y.unsqueeze(1), ls))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        interval_loss += loss.item()
        since += 1
        if step % 100 == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)

        if step in eval_steps:
            eval_point += 1
            avg_train = interval_loss / max(since, 1)
            interval_loss, since = 0.0, 0
            results, avg_val = evaluate(model, val_x, val_y, eval_bs, metrics, criterion)
            epochs = step / max(steps_per_epoch, 1)

            writer.add_scalar("eval/loss", avg_val, step)
            for name, val in results.items():
                writer.add_scalar(f"eval/{name}", val, step)
            w.writerow([
                arch['name'], init_name, plan['train_size'], train_bs,
                c['max_lr'], head_lr, encoder_lr, ls,
                eval_point, step, f'{avg_train:.6f}', f'{avg_val:.6f}',
                f'{results["f1"]:.6f}', f'{results["auroc"]:.6f}',
                f'{results["auprc"]:.6f}', f'{results["accuracy"]:.6f}',
                f'{epochs:.2f}',
                plan['rep'], plan['seed'], plan['subset_offset'],
                plan.get('recipe') or '', c.get('pct_start', ''),
                '' if c.get('train_top_blocks') is None else c['train_top_blocks'],
            ])
            csv_file.flush()
            print(f"{tag} [{eval_point}/{n_evals}] step={step:,} loss={avg_train:.4f} "
                  f"val={avg_val:.4f} acc={results['accuracy']:.4f} auroc={results['auroc']:.4f}")

            score = -avg_val if select_metric == 'loss' else results[select_metric]
            if score > best:
                best = score
                save_checkpoint('best_ckpt.pt', select_metric, best, step, results)
            # AUROC-selected sibling: ft_eval scores it into the *_aurocsel
            # columns, so the replicate error bars can be checked against an
            # accuracy-selection artifact (costs 1-3pp AUROC at n=1k).
            if results['auroc'] > best_auroc:
                best_auroc = results['auroc']
                save_checkpoint('best_ckpt_auroc.pt', 'auroc', best_auroc, step, results)

            # Early stopping keys on val loss going stale; best-checkpoint
            # selection above stays on select_metric.
            if avg_val < best_val_loss:
                best_val_loss, stale = avg_val, 0
            else:
                stale += 1
            if patience > 0 and eval_point >= min_evals and stale >= patience:
                msg = (f"early stop at eval {eval_point}/{n_evals} (step {step:,}): "
                       f"no new best val loss for {stale} evals (best {best_val_loss:.6f})")
                print(f"{tag} {msg}")
                writer.add_text('early_stop', msg, step)
                break

    csv_file.close()
    writer.close()
    return eval_point


# ---------------------------------------------------------------------------
# Entry point (one combo)
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Fine-tune one CpG classifier combo.")
    ap.add_argument('--config', required=True, help='experiment config.yaml')
    ap.add_argument('--arch', required=True, help='architecture name (key in config.architectures)')
    ap.add_argument('--init', required=True, help='init name, e.g. random or ssl_58_best (labels output)')
    ap.add_argument('--checkpoint', required=True, help="path | none | auto_best:<ssl_exp_dir>")
    ap.add_argument('--train-size', type=int, required=True)
    ap.add_argument('--out-dir', required=True, help='where best_ckpt.pt + results.csv land')
    ap.add_argument('--gpu', type=int, default=0, help='cuda device index; -1 for CPU (smoke tests)')
    ap.add_argument('--rep', type=int, default=0,
                    help='replicate index; derives seed 42+rep and a disjoint train chunk '
                         'at per-class offset rep*train_size (rep 0 == the original run)')
    ap.add_argument('--seed', type=int, default=None,
                    help='override the rep-derived RNG seed (decomposition arms only)')
    ap.add_argument('--subset-offset', type=int, default=None,
                    help='override the rep-derived per-class train chunk offset (decomposition arms only)')
    ap.add_argument('--recipe', default=None,
                    help='recipe name (recipe_axes grids): labels the run in results.csv and the '
                         'checkpoint; the values themselves arrive via --override')
    ap.add_argument('--override', action='append', default=[], metavar='KEY=VALUE',
                    help='classifier-block override, repeatable (head_lr=0.0003, '
                         'train_top_blocks=2, ...); the workflow emits one per recipe axis')
    args = ap.parse_args()

    config = load_config(args.config)
    overrides = apply_overrides(config, args.override)
    config['recipe'] = args.recipe
    config['recipe_overrides'] = overrides
    arch = resolve_arch(config, args.arch)
    c = config['classifier']

    device = torch.device(f'cuda:{args.gpu}') if args.gpu >= 0 else torch.device('cpu')
    if args.gpu >= 0:
        torch.cuda.set_device(args.gpu)
    # The rep -> (seed, chunk) mapping lives here and only here; the workflow
    # just loops rep indices. The explicit flags exist so a decomposition arm
    # (fixed chunk, varied seed or vice versa) needs no new code.
    seed = args.seed if args.seed is not None else 42 + args.rep
    subset_offset = (args.subset_offset if args.subset_offset is not None
                     else args.rep * args.train_size)
    set_seed(seed)

    os.makedirs(args.out_dir, exist_ok=True)
    rep_suffix = '' if args.rep == 0 else f'_r{args.rep}'
    recipe_prefix = f'{args.recipe}/' if args.recipe else ''
    tag = f"[{recipe_prefix}{args.init}/{args.arch}/n{args.train_size:,}{rep_suffix}]"
    checkpoint = resolve_checkpoint(args.checkpoint)
    print(f"{tag} init={'random' if checkpoint is None else checkpoint}")
    print(f"{tag} rep={args.rep} seed={seed} subset_offset={subset_offset}")
    if args.recipe or overrides:
        print(f"{tag} recipe={args.recipe} overrides={overrides}")

    train_x, train_y, val_x, val_y, norm_fn = prepare_data(
        config, args.train_size, device, tag, subset_offset)
    n_train = len(train_x)
    if n_train != args.train_size:
        print(f"{tag} WARNING: loaded {n_train:,} train examples, requested "
              f"{args.train_size:,} (pos/neg shards exhausted)")

    train_bs = plan_batch_size(c, n_train)
    total_steps, steps_per_epoch, eval_steps = compute_step_budget(n_train, train_bs, config['scaling'])
    plan = {
        'train_size': args.train_size, 'train_bs': train_bs,
        'total_steps': total_steps, 'steps_per_epoch': steps_per_epoch,
        'eval_steps': eval_steps,
        'rep': args.rep, 'seed': seed, 'subset_offset': subset_offset,
        'recipe': args.recipe, 'recipe_overrides': overrides,
    }
    print(f"{tag} bs={train_bs} steps/epoch={steps_per_epoch} total_steps={total_steps:,} "
          f"epochs={total_steps / max(steps_per_epoch, 1):.1f}")

    model = build_model(arch)
    if checkpoint is not None:
        load_encoder(model, checkpoint)
    model = model.to(device)
    print(f"{tag} params={sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.BCEWithLogitsLoss()
    metrics = build_metrics(device)

    # Build the optimizer on the *uncompiled* model: torch.compile wraps params
    # under an `_orig_mod.` name prefix, which would break the head/encoder name
    # split. The compiled module shares the same Parameter objects, so grads
    # still flow to these groups after compiling.
    optimizer, scheduler, head_lr, encoder_lr = build_optimizer(model, c, total_steps)
    if c.get('freeze_encoder'):
        print(f"{tag} linear probe: encoder frozen, head-only optimisation")
    elif c.get('train_top_blocks') is not None:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{tag} partial fine-tune: top {c['train_top_blocks']} of "
              f"{len(model.encoder.blocks)} blocks + head trainable ({n_trainable:,} params)")

    if device.type == 'cuda':
        model = torch.compile(model)

    n_evals = finetune(
        model, optimizer, scheduler, criterion, metrics,
        train_x, train_y, val_x, val_y, plan, c, arch, args.init,
        args.out_dir, norm_fn, config, head_lr, encoder_lr, tag,
    )
    print(f"{tag} done. {n_evals} eval points, best_ckpt.pt in {args.out_dir}")


if __name__ == '__main__':
    main()
