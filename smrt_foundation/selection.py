"""The selection rules: which step, which milestone, which recipe. Pure functions of scores; no model, no file.

Every rule is a first maximum, so a tie goes to the earlier candidate. A score that is not a number
(a diverged run) counts as minus infinity and cannot win.
"""
import math

import torch
from sklearn.metrics import roc_auc_score


def _value(score):
    return -math.inf if math.isnan(score) else score


def select_step(records, budget, metric):
    """The step with the first maximum of the selection metric among the evaluation records of one
    nested budget, ties to the lower step."""
    rows = sorted((r for r in records if r['budget_rows'] == budget), key=lambda r: r['step'])
    return max(rows, key=lambda r: _value(r[f'sel_{metric}']))['step']


def last_step(records):
    return max(r['step'] for r in records)


def probe_auroc(f_train, y_train, f_select, y_select, l2=1e-3):
    """AUROC on the selection half of a logistic regression fitted on the training half: features
    standardised on the training half, fixed L2 on the weights, full-batch LBFGS from zero in float64.
    Nothing is tuned and nothing is random, so two runs on the same rows give the same score."""
    mean, std = f_train.double().mean(0), f_train.double().std(0) + 1e-8
    x, y = (f_train.double() - mean) / std, y_train.double()
    weight = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, device=x.device, requires_grad=True)
    solver = torch.optim.LBFGS([weight, bias], max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                               line_search_fn='strong_wolfe')

    def closure():
        solver.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ weight + bias, y) + l2 * weight.square().sum()
        loss.backward()
        return loss

    solver.step(closure)
    with torch.no_grad():
        logits = ((f_select.double() - mean) / std) @ weight + bias
    return float(roc_auc_score(y_select.cpu().numpy(), logits.cpu().numpy()))


def choose_milestone(scores):
    """{step: auroc} -> the step with the first maximum, ties to the lower step."""
    return max(sorted(scores), key=lambda step: _value(scores[step]))


def oracle_step(curve):
    """The step with the first maximum of probe_top1 over a frame with the columns step and probe_top1."""
    return choose_milestone(dict(zip(curve['step'].to_list(), curve['probe_top1'].to_list())))


def choose_recipe(scores):
    """{recipe: [selected AUROC of each search replicate]} -> the recipe with the highest mean, ties
    to the first in the dict's order (the grid's order)."""
    return max(scores, key=lambda recipe: _value(sum(scores[recipe]) / len(scores[recipe])))
