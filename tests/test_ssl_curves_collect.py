"""scripts/ssl_curves_collect.py: the TFRecord reader against files written by
torch's SummaryWriter (the writer behind accelerate's tracker), a resumed attempt
re-logging steps, the bucket and milestone means, the probe assertions, a
truncated tail and a corrupted record."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.ssl_curves_collect import (BUCKET, MILESTONE, bucket_means, collect,  # noqa: E402
                                        keep_last, read_events, read_run)


def _write_attempt(event_dir, epoch, steps, loss, probe_steps=()):
    """One event file named by `epoch`: train_loss = loss(step) at every step in `steps`,
    plus a learning_rate scalar per step (a record the reader must skip) and the two
    probe scalars at `probe_steps`."""
    w = SummaryWriter(log_dir=str(event_dir))
    for s in steps:
        w.add_scalar('train_loss', loss(s), s)
        w.add_scalar('learning_rate', 1e-4, s)
    for s in probe_steps:
        w.add_scalar('probe_top1', 0.5 + s / 1e6, s)
        w.add_scalar('probe_auroc', 0.6 + s / 1e6, s)
    w.close()
    written = max(event_dir.glob('events.out.tfevents.*'), key=os.path.getmtime)
    path = event_dir / f'events.out.tfevents.{epoch}.host.{epoch}.0'
    written.rename(path)
    return path


def _run(root, family, arch, exp_name):
    d = root / 'runs' / family / f'size_{arch}'
    d.mkdir(parents=True)
    (d / 'config.yaml').write_text(f'experiment_name: {exp_name}\n')
    return d


@pytest.fixture(scope='module')
def tree(tmp_path_factory):
    """Two families. ssl_a: one attempt of 25,000 steps, loss 1 / step. ssl_b: an attempt
    killed at step 23,500 and a resumed attempt from the checkpoint at 20,000 logging the
    steps 20,001 .. 31,000 again with the loss doubled, probes at 0, 10k, 20k, 30k."""
    root = tmp_path_factory.mktemp('curves')
    logs = {'ssl_a': root / 'logs_a', 'ssl_b': root / 'logs_b'}
    a = _run(root, 'ssl_a', 'd8', 'exp_a')
    _write_attempt(logs['ssl_a'] / 'exp_a', 1000, range(1, 25_001), lambda s: 1.0 / s, probe_steps=(0, 10_000, 20_000))
    b = _run(root, 'ssl_b', 'd8', 'exp_b')
    _write_attempt(logs['ssl_b'] / 'exp_b', 2000, range(1, 23_501), lambda s: 1.0, probe_steps=(0, 10_000, 20_000))
    _write_attempt(logs['ssl_b'] / 'exp_b', 2001, range(20_001, 31_001), lambda s: 2.0, probe_steps=(30_000,))
    return root, logs, a, b


def test_reader_matches_the_writer(tree):
    root, logs, a, _ = tree
    steps, losses, n_dup, probe, files = read_run(logs['ssl_a'] / 'exp_a')
    assert len(files) == 1 and n_dup == 0
    assert steps.tolist() == list(range(1, 25_001))
    np.testing.assert_allclose(losses, 1.0 / steps, rtol=1e-6)  # float32 on disk
    assert sorted(probe) == [0, 10_000, 20_000] and probe[10_000]['probe_top1'] == pytest.approx(0.51)


def test_resumed_attempt_keeps_the_later_value(tree):
    _, logs, _, _ = tree
    steps, losses, n_dup, probe, files = read_run(logs['ssl_b'] / 'exp_b')
    assert len(files) == 2 and n_dup == 3_500
    assert steps.tolist() == list(range(1, 31_001))
    assert losses[:20_000].tolist() == [1.0] * 20_000 and losses[20_000:].tolist() == [2.0] * 11_000
    assert sorted(probe) == [0, 10_000, 20_000, 30_000]


def test_keep_last_and_bucket_means():
    steps = np.array([3, 1, 2, 3, 2])
    values = np.array([30.0, 10.0, 20.0, 31.0, 21.0])
    s, v, n_dup = keep_last(steps, values)
    assert s.tolist() == [1, 2, 3] and v.tolist() == [10.0, 21.0, 31.0] and n_dup == 2
    steps = np.arange(1, 2_501)
    ends, means, counts = bucket_means(steps, steps.astype(float), BUCKET)
    assert ends.tolist() == [1_000, 2_000, 3_000] and counts.tolist() == [1_000, 1_000, 500]
    assert means.tolist() == [500.5, 1_500.5, 2_250.5]


def test_collect_tables(tree):
    root, logs, a, b = tree
    curves, milestones, probes = collect([('ssl_a', 'd8', a), ('ssl_b', 'd8', b)], logs, 'ssl_b')
    assert curves.filter(pl.col('family') == 'ssl_a')['bucket_end'].to_list() == list(range(BUCKET, 25_001, BUCKET))
    ma = milestones.filter(pl.col('family') == 'ssl_a')
    assert ma['step'].to_list() == [10_000, 20_000] and ma['n_steps'].to_list() == [MILESTONE] * 2  # 25,000 is incomplete
    assert ma['loss_mean'][0] == pytest.approx(np.mean(1.0 / np.arange(1, 10_001)), rel=1e-5)
    mb = milestones.filter(pl.col('family') == 'ssl_b')
    assert mb['step'].to_list() == [10_000, 20_000, 30_000] and mb['loss_mean'].to_list() == [1.0, 1.0, 2.0]
    assert probes['family'].unique().to_list() == ['ssl_b'] and probes['step'].to_list() == [0, 10_000, 20_000, 30_000]
    assert probes.columns == ['family', 'arch', 'run', 'step', 'probe_top1', 'probe_auroc']
    with pytest.raises(AssertionError, match='no run of family'):
        collect([('ssl_a', 'd8', a)], logs, 'ssl_b')


def test_probe_cadence_is_asserted(tmp_path):
    logs = {'ssl_c': tmp_path / 'logs'}
    c = _run(tmp_path, 'ssl_c', 'd8', 'exp_c')
    _write_attempt(logs['ssl_c'] / 'exp_c', 3000, range(1, 20_001), lambda s: 1.0, probe_steps=(0, 10_000, 15_000))
    with pytest.raises(AssertionError, match='probe steps'):
        collect([('ssl_c', 'd8', c)], logs, 'ssl_c')


def test_truncated_tail_and_corrupted_record(tree, tmp_path):
    _, logs, _, _ = tree
    src = next((logs['ssl_a'] / 'exp_a').glob('events.out.tfevents.*'))
    data = src.read_bytes()
    n_ok = sum(1 for _ in read_events(src))
    cut = tmp_path / src.name
    cut.write_bytes(data + b'\xff' * 20)  # a record header announcing more bytes than the file holds
    assert sum(1 for _ in read_events(cut)) == n_ok
    bad = tmp_path / 'bad' / src.name
    bad.parent.mkdir()
    i = data.index(b'train_loss') + len(b'train_loss') + 3  # inside the first record's value bytes
    bad.write_bytes(data[:i] + bytes([data[i] ^ 0xFF]) + data[i + 1:])
    with pytest.raises(AssertionError, match='checksum'):
        list(read_events(bad))
