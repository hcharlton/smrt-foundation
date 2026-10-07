"""Collect the pretraining loss curves of the ssl_58 and ssl_64 runs, and the in-training
probe of ssl_64, from their TensorBoard event files into three flat parquets.

  <out-curves>      one row per 1,000-step bucket: family, arch, run, bucket_end, loss_mean,
                    n_steps. bucket_end = 1000 holds steps 1 .. 1000; the curve of a run at one
                    point per 1,000 steps (the last bucket of a run still being written is partial,
                    n_steps says so).
  <out-milestones>  one row per 10,000-step milestone from 10,000 to the last logged step: family,
                    arch, run, step, loss_mean, n_steps. loss_mean is the mean of train_loss over
                    the 10,000 steps ending at the milestone (steps step - 9,999 .. step), the
                    training loss "at" the checkpoint saved there. Step 0 has no loss before it and
                    gets no row; a milestone whose window is not complete gets no row either, and
                    the count of those is printed.
  <out-probe>       one row per probe evaluation of the runs of --probe-family: family, arch, run,
                    step, probe_top1, probe_auroc, from the probe_top1 / probe_auroc scalars of the
                    event files (step 0, then every 10,000 steps; asserted). The ssl_58 runs are
                    left out on purpose: their in-training probe ran on the superseded two-way
                    split, and their record is the val1 reprobe in ssl_probe_curves.parquet
                    (scripts/ssl_collect.py).

train_loss is the masked reconstruction loss of the optimiser step, logged at EVERY step as a
scalar summary (about nine summaries per step, 50 bytes each; 2.7 GB for 5.7M steps). It is a
training loss on random crops: the corpus has no held-out split. A run may have several event
files (one per slurm attempt, named by the attempt's start epoch); they are read in time order and
a step logged twice keeps the later value (a resumed attempt re-logs the steps since its
checkpoint). Non-finite values are an error.

The event files are read with a plain TFRecord reader (read_events) rather than TensorBoard's
EventFileLoader: that loader checks every record's checksum in pure Python and needs about ten
minutes per gigabyte, this reader parses only the records that carry one of the wanted tags and
checks the checksum of those with tensorboard's own masked_crc32c, about 30 seconds per gigabyte.
On disk the summaries are legacy simple_value records; EventFileLoader migrates them to tensor
summaries on the fly, which is why TensorBoard shows them as tensors.

    python -m scripts.ssl_curves_collect \\
        --run ssl_58=d768_L8=scripts/experiments/ssl_58_autoencoder_grid/size_d768_L8_long \\
        --run ssl_64=d768_L8=scripts/experiments/ssl_64_autoencoder_indexed/size_d768_L8 \\
        --logs ssl_58=archive/training_logs/ssl --logs ssl_64=training_logs/ssl \\
        --probe-family ssl_64 \\
        --out-curves data/02_analysis/ssl_loss_curves.parquet \\
        --out-milestones data/02_analysis/ssl_loss_milestones.parquet \\
        --out-probe data/02_analysis/ssl64_probe_curves.parquet

The event directory of a run is <logs root of its family>/<experiment_name of its config.yaml>.
"""

import argparse
import mmap
import os
import struct
import sys
from array import array
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
from tensorboard.util.tensor_util import make_ndarray

BUCKET, MILESTONE = 1_000, 10_000
LOSS_TAG = 'train_loss'
PROBE_TAGS = ('probe_top1', 'probe_auroc')


def read_events(path):
    """The events of one TensorBoard file whose record names a wanted tag, in file order, each
    such record's checksum verified. TFRecord framing: uint64 length, uint32 masked crc of the
    length, the data, uint32 masked crc of the data. A trailing incomplete record (a file still
    being written) ends the read and is reported."""
    with open(path, 'rb') as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        size, pos = mm.size(), 0
        while pos + 12 <= size:
            (length,) = struct.unpack_from('<Q', mm, pos)
            end = pos + 12 + length
            if end + 4 > size:
                break
            data = mm[pos + 12:end]
            if b'train_loss' in data or b'probe_' in data:  # the tags of interest; exact match after parsing
                (crc,) = struct.unpack_from('<I', mm, end)
                assert masked_crc32c(data) == crc, f'{path}: checksum mismatch at byte {pos}'
                yield Event.FromString(data)
            pos = end + 4
        if pos != size:
            print(f'{path}: {size - pos} trailing bytes of an incomplete record skipped')


def scalar(value):
    """A summary value's number, from the legacy simple_value or a 0-d tensor."""
    return value.simple_value if value.HasField('simple_value') else float(make_ndarray(value.tensor))


def keep_last(steps, values):
    """Sort by step; of a step logged more than once keep the value logged last. Also the duplicate count."""
    uniq, idx = np.unique(steps[::-1], return_index=True)  # first occurrence in reversed order = last logged
    return uniq, values[::-1][idx], len(steps) - len(uniq)


def bucket_means(steps, values, width):
    """Mean of values per bucket of `width` steps; bucket k holds steps (k - 1) * width + 1 .. k * width.
    Returns the bucket ends, means and counts of the non-empty buckets."""
    idx = (steps - 1) // width
    n = np.bincount(idx)
    total = np.bincount(idx, weights=values)
    keep = n > 0
    return (np.arange(len(n))[keep] + 1) * width, total[keep] / n[keep], n[keep]


def read_run(event_dir):
    """Every train_loss of a run (step order, later attempts overriding) and its probe scalars.
    Returns steps, losses, the duplicate count, {step: {tag: value}} and the files read."""
    files = sorted(event_dir.glob('events.out.tfevents.*'), key=lambda p: int(p.name.split('.')[3]))
    assert files, f'{event_dir}: no event files'
    steps, losses, probe = array('q'), array('d'), {}
    for f in files:
        for ev in read_events(f):
            for v in ev.summary.value:
                if v.tag == LOSS_TAG:
                    steps.append(ev.step)
                    losses.append(scalar(v))
                elif v.tag in PROBE_TAGS:
                    probe.setdefault(ev.step, {})[v.tag] = scalar(v)
    assert len(steps), f'{event_dir}: no {LOSS_TAG} records'
    steps, losses, n_dup = keep_last(np.frombuffer(steps, dtype=np.int64), np.frombuffer(losses, dtype=np.float64))
    assert np.isfinite(losses).all(), f'{event_dir}: non-finite {LOSS_TAG}'
    assert steps[0] >= 1, f'{event_dir}: {LOSS_TAG} logged at step {steps[0]}'
    return steps, losses, n_dup, probe, files


def collect(specs, logs, probe_family):
    """specs: [(family, arch, run_dir)]; logs: {family: TensorBoard root}. Returns the three frames."""
    curves, milestones, probes = [], [], []
    for family, arch, d in specs:
        with open(d / 'config.yaml') as fh:
            exp_name = yaml.safe_load(fh)['experiment_name']
        steps, losses, n_dup, probe, files = read_run(logs[family] / exp_name)
        missing = int(steps[-1] - steps[0] + 1 - len(steps))
        key = {'family': family, 'arch': arch, 'run': d.name}
        ends, means, counts = bucket_means(steps, losses, BUCKET)
        curves.append(pl.DataFrame({**key, 'bucket_end': ends, 'loss_mean': means, 'n_steps': counts}))
        ends, means, counts = bucket_means(steps, losses, MILESTONE)
        full = counts == MILESTONE  # a milestone's mean covers its whole 10,000-step window
        milestones.append(pl.DataFrame({**key, 'step': ends[full], 'loss_mean': means[full], 'n_steps': counts[full]}))
        probe_steps = sorted(probe)
        n_probe = 0
        if family == probe_family:
            assert probe_steps == list(range(0, probe_steps[-1] + 1, MILESTONE)), f'{d.name}: probe steps {probe_steps}'
            assert all(set(probe[s]) == set(PROBE_TAGS) for s in probe_steps), f'{d.name}: a probe step lacks a tag'
            assert set(probe_steps[1:]) <= set(ends[full].tolist()), f'{d.name}: a probe milestone has no complete loss window'
            probes.append(pl.DataFrame({**key, 'step': probe_steps,
                                        **{t: [probe[s][t] for s in probe_steps] for t in PROBE_TAGS}}))
            n_probe = len(probe_steps)
        print(f'{family} {arch} {d.name}: {len(files)} event file(s), steps {steps[0]}..{steps[-1]}, '
              f'{len(steps)} values ({n_dup} re-logged, {missing} missing), {int(full.sum())} milestones '
              f'({int((~full).sum())} incomplete), {n_probe} probe rows, '
              f'loss {losses[:BUCKET].mean():.4f} (first 1k) -> {losses[-MILESTONE:].mean():.4f} (last 10k)')
    assert probes, f'no run of family {probe_family!r} given'
    return pl.concat(curves), pl.concat(milestones), pl.concat(probes)


def main():
    ap = argparse.ArgumentParser(description='Collect pretraining loss curves and the ssl_64 probe into flat parquets.')
    ap.add_argument('--run', action='append', required=True, metavar='FAMILY=ARCH=DIR',
                    help='family label, arch label and run dir (its config.yaml names the event directory)')
    ap.add_argument('--logs', action='append', required=True, metavar='FAMILY=ROOT',
                    help='TensorBoard root of a family, holding <experiment_name>/events.out.tfevents.*')
    ap.add_argument('--probe-family', required=True, help='the family whose in-training probe is written')
    ap.add_argument('--out-curves', required=True, help='one row per 1,000-step bucket')
    ap.add_argument('--out-milestones', required=True, help='one row per complete 10,000-step milestone')
    ap.add_argument('--out-probe', required=True, help='one row per probe evaluation of --probe-family')
    args = ap.parse_args()
    specs = []
    for spec in args.run:
        if spec.count('=') != 2:
            sys.exit(f'--run expects FAMILY=ARCH=DIR, got {spec!r}')
        family, arch, d = spec.split('=')
        specs.append((family, arch, Path(d)))
    logs = {}
    for spec in args.logs:
        if spec.count('=') != 1:
            sys.exit(f'--logs expects FAMILY=ROOT, got {spec!r}')
        family, root = spec.split('=')
        logs[family] = Path(root)
    unknown = sorted({f for f, _, _ in specs} - set(logs))
    if unknown:
        sys.exit(f'no --logs root for family {unknown}')
    curves, milestones, probes = collect(specs, logs, args.probe_family)
    for df, out in ((curves, args.out_curves), (milestones, args.out_milestones), (probes, args.out_probe)):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        df.write_parquet(out)
    print(f'{curves.height} buckets, {milestones.height} milestones, {probes.height} probe rows -> '
          f'{args.out_curves}, {args.out_milestones}, {args.out_probe}')


if __name__ == '__main__':
    main()
