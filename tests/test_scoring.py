"""The metrics and the checkpoint format of smrt_foundation/scoring.py."""
import math
from dataclasses import asdict, replace

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from smrt_foundation import config, scoring, training

ARCH = config.Arch('d32_L2', 32, 2, 2, last_step=10_000)


def test_rank_metrics_rank_by_logit_where_a_float32_sigmoid_ties():
    labels, logits = np.array([0.0, 1.0, 0.0, 1.0]), np.array([17.0, 18.0, 19.0, 20.0])
    probabilities = torch.sigmoid(torch.tensor(logits, dtype=torch.float32)).numpy()
    assert (probabilities == 1.0).all() and roc_auc_score(labels, probabilities) == 0.5
    assert scoring.rank_metrics(labels, logits)['auroc'] == 0.75            # three of the four pairs are ordered


def test_rank_metrics_equal_the_pair_count():
    rng = np.random.default_rng(0)
    labels, logits = (rng.random(300) < 0.3).astype(np.float64), rng.normal(size=300)
    pos, neg = logits[labels == 1], logits[labels == 0]
    pairs = (pos[:, None] > neg[None, :]).mean()
    metrics = scoring.rank_metrics(labels, logits)
    assert math.isclose(metrics['auroc'], pairs) and math.isclose(metrics['auprc'], average_precision_score(labels, logits))
    logits[5] = np.nan
    assert all(math.isnan(value) for value in scoring.rank_metrics(labels, logits).values())


def test_threshold_metrics():
    rng = np.random.default_rng(1)
    labels, logits = (rng.random(200) < 0.5).astype(np.float64), rng.normal(scale=20, size=200)
    metrics = scoring.threshold_metrics(labels, logits)
    reference = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(logits), torch.tensor(labels))
    assert math.isclose(metrics['loss'], reference.item()) and math.isclose(metrics['accuracy'], ((logits > 0) == (labels == 1)).mean())


def raw_windows(n, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 32, 4), dtype=np.float16)
    x[..., 0], x[..., 1:3] = rng.integers(0, 4, (n, 32)), rng.integers(0, 60, (n, 32, 2))
    return x, np.r_[np.ones(n // 2), np.zeros(n - n // 2)]


def test_predict_normalises_a_copy_and_batches():
    torch.manual_seed(0)
    model = training.build_classifier(ARCH)
    x, _ = raw_windows(20, 0)
    norm = training.fit_norm(torch.from_numpy(x).float())
    before = x.copy()
    logits = scoring.predict(model, norm, x, batch_size=7)
    assert logits.dtype == np.float64 and logits.shape == (20,) and np.array_equal(x, before)
    with torch.no_grad():
        direct = model.eval()(norm(torch.from_numpy(x).float())).squeeze(1).double().numpy()
    assert np.allclose(logits, direct, atol=1e-6)
    assert np.allclose(scoring.predict(model, None, norm(torch.from_numpy(x).float())), direct, atol=1e-6)


def test_score_model_row():
    torch.manual_seed(0)
    model = training.build_classifier(ARCH)
    x, labels = raw_windows(30, 1)
    norm = training.fit_norm(torch.from_numpy(x).float())
    row = scoring.score_model(model, norm, x, labels, 'val3')
    assert list(row) == ['split', 'n_rows', 'n_pos', 'prevalence', 'auroc', 'auprc', 'accuracy', 'loss']
    assert (row['split'], row['n_rows'], row['n_pos'], row['prevalence']) == ('val3', 30, 15, 0.5)


def test_both_checkpoint_kinds_reload_to_the_same_logits(tmp_path):
    arch = replace(ARCH, encoder_dir=str(tmp_path))
    (tmp_path / 'checkpoints').mkdir()
    torch.manual_seed(1)
    model = training.build_classifier(arch)
    torch.save({'encoder_state_dict': model.encoder.state_dict()}, config.milestone_path(arch, 10_000))
    x, labels = raw_windows(20, 2)
    norm = training.fit_norm(torch.from_numpy(x).float())
    expected = scoring.predict(model, norm, x)
    common = {'arch': asdict(arch), 'norm': norm.save_stats(), 'step': 12, 'rule': 'selected', 'score': 0.5, 'identity': {}}
    torch.save({**common, 'state': model.state_dict(), 'milestone': None}, tmp_path / 'full.pt')
    torch.save({**common, 'state': model.head.state_dict(), 'milestone': config.milestone_path(arch, 10_000)}, tmp_path / 'head.pt')
    for name in ('full.pt', 'head.pt'):
        reloaded, reloaded_norm, meta = scoring.load_checkpoint(tmp_path / name)
        assert np.array_equal(scoring.predict(reloaded, reloaded_norm, x), expected)
        assert meta['rule'] == 'selected' and 'state' not in meta
        row = scoring.score(tmp_path / name, x, labels, 'val3')
        assert (row['rule'], row['step']) == ('selected', 12) and row['auroc'] == scoring.rank_metrics(labels, expected)['auroc']
