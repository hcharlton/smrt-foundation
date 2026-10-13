"""Collector for supplement figure S12 (plot.py beside this script): the in-training linear probe of
every archived pretraining run behind the SSL family comparison, from the TensorBoard event files
into ONE parquet beside this script, report/supplement/ssl_families/probe.parquet. A figure's
intermediate lives in the figure's own folder (decided 2026-10-08), not under data/02_analysis.

One row per probe evaluation of one run:
  family              objective family key (RUNS): autoencoder, mae, inputmask, simclr_augment, simclr_neighbour
  experiment          ssl_54 .. ssl_59, from the run name
  run                 the event directory name under archive/training_logs/ssl (= experiment_name)
  arch                d<d_model>_L<n_layers>; d_model, n_layers
  ranks               GPUs (num_processes)
  batch_per_rank      samples per rank per optimiser step
  context             input positions per sample (the crop; 32 per SimCLR view)
  views               2 for the SimCLR families (two crops of one read per sample), 1 otherwise
  positions_per_step  batch_per_rank x ranks x context x views: the input positions the loss pipeline
                      processes per step, the budget unit of panel (b) of the figure
  corpus              ssl_dataset of the run (asserted yoran_raw.memmap for every run)
  git_hash            the commit the run was trained from (hparams.yaml)
  event_files, event_bytes   the files read for the run
  step, probe_top1, probe_auroc   the probe evaluation

The probe is the same object in every run, asserted from the `probe` block of hparams.yaml: a linear
layer on the frozen encoder's centre latent, 3 epochs of Adam 3e-3 at batch 512 on 500,000 CpG windows
of the earlier (v2) build of the 5mC store, scored on that build's validation split (the two-way split
that preceded the four-way split of 2026-05-12), top-1 at 0.5 and AUROC. These are not the S4 / ST2
values (the val1 reprobe of the ssl_58 encoders); they are the only probe every family shares. ssl_58
and ssl_59 logged the probe at step 0 as well (the randomly initialised encoder); the contrastive
families start at step 10,000.

RUNS lists every run of the five families that was pretrained on the Revio chimp corpus under the
step-based harness (probe every 10,000 steps): ssl_54 and ssl_55 (SimCLR, augmentation invariance,
before and after the LayerNorm projection head), ssl_56 (SimCLR, neighbour invariance, d128 only),
ssl_57 (contrastive masked prediction: the 300k grid and its five 1M variants), ssl_58 (in-place masked
autoencoder: the 48 h grid and the 96 h `_long` runs the report's encoders come from) and ssl_59
(masked autoencoder with the sparse encoder). Left out: the ssl_58 ctx4096 arm, the d1024 width, the
H200 pilots and the GenomeDK tail of d768_long (a separate experiment name with its own step count),
ssl_60 to ssl_62 (crop and corpus arms of the kept design), and the March runs on the ob007 corpus
under the epoch-based harness (tracking/ssl_lineage.md: not comparable).

The event files are read with a plain TFRecord reader that parses only the records naming a probe tag
and checks those records' checksums (the pattern of scripts/ssl_curves_collect.py; TensorBoard's own
loader needs about ten minutes per gigabyte, this about a minute). A run with several event files (one
per slurm attempt) is read in time order and a step logged twice keeps the later value. About 20 GB in
all. workflow.py imports RUNS and LOGS from this file for the gwf target's inputs, so the list exists
once; the tensorboard imports sit inside the reader because the environment that evaluates workflow.py
has no tensorboard.

    python report/supplement/ssl_families/collect.py
"""

import mmap
import struct
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LOGS = ROOT / "archive/training_logs/ssl"
PROBE_TAGS = ("probe_top1", "probe_auroc")
CADENCE = 10_000
CORPUS = "yoran_raw.memmap"
WIDTHS = ("d128_L4", "d256_L8", "d512_L8", "d768_L8")
RUNS = (
    [("autoencoder", f"58_autoencoder_grid_{a}{v}") for a in WIDTHS for v in ("", "_long")]
    + [("mae", "59_mae_d512_L8")]
    + [("inputmask", f"57_inputmask_grid_lnhead_{a}{v}") for a in WIDTHS
       for v in ("", "_1m", "_1m_v2", "_1m_v3", "_1m_v4", "_1m_v5")]
    + [("simclr_augment", f"54_simclr_grid_yoran_{a}") for a in WIDTHS]
    + [("simclr_augment", f"55_simclr_grid_lnhead_{a}") for a in WIDTHS]
    + [("simclr_neighbour", f"56_simclr_neighbor_invariance_gap{g}") for g in (16, 32, 64, 128)]
)


def read_probe_events(path):
    """The events of one TensorBoard file whose record names a probe tag, in file order, each such
    record's checksum verified. TFRecord framing: uint64 length, uint32 masked crc of the length, the
    data, uint32 masked crc of the data. A trailing incomplete record ends the read and is reported."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        size, pos = mm.size(), 0
        while pos + 12 <= size:
            (length,) = struct.unpack_from("<Q", mm, pos)
            end = pos + 12 + length
            if end + 4 > size:
                print(f"{path.name}: {size - pos} trailing bytes of an incomplete record skipped")
                break
            if mm.find(b"probe_", pos + 12, end) != -1:  # the tags of interest; exact match after parsing
                data = mm[pos + 12:end]
                (crc,) = struct.unpack_from("<I", mm, end)
                assert masked_crc32c(data) == crc, f"{path}: checksum mismatch at byte {pos}"
                yield Event.FromString(data)
            pos = end + 4


def scalar(value):
    """A summary value's number, from the legacy simple_value or a 0-d tensor."""
    from tensorboard.util.tensor_util import make_ndarray
    return value.simple_value if value.HasField("simple_value") else float(make_ndarray(value.tensor))


def read_run(run):
    """hparams, the event files and {step: {tag: value}} of one run, later attempts overriding."""
    d = LOGS / run
    with open(d / "hparams.yaml") as fh:
        hparams = yaml.safe_load(fh)
    files = sorted(d.glob("events.out.tfevents.*"), key=lambda p: int(p.name.split(".")[3]))
    assert files, f"{d}: no event files"
    probe = {}
    for f in files:
        for ev in read_probe_events(f):
            for v in ev.summary.value:
                if v.tag in PROBE_TAGS:
                    probe.setdefault(ev.step, {})[v.tag] = scalar(v)
    steps = sorted(probe)
    assert steps, f"{run}: no probe records"
    assert all(s % CADENCE == 0 for s in steps), f"{run}: probe steps off the {CADENCE:,} cadence: {steps[:5]}"
    assert all(set(probe[s]) == set(PROBE_TAGS) for s in steps), f"{run}: a probe step lacks a tag"
    return hparams, files, steps, probe


def run_facts(run, hparams):
    """The provenance columns of a run from its hparams.yaml."""
    contrastive_views = "simclr" in hparams
    model = hparams["simclr"] if contrastive_views else hparams["smrt2vec"]
    ranks = hparams["resources"]["num_processes"]
    views = 2 if contrastive_views else 1
    assert model["probe_every_steps"] == CADENCE, f"{run}: probe cadence {model['probe_every_steps']}"
    assert hparams["ssl_dataset"] == CORPUS, f"{run}: corpus {hparams['ssl_dataset']}"
    return {
        "experiment": "ssl_" + run.split("_")[0], "arch": f"d{model['d_model']}_L{model['n_layers']}",
        "d_model": model["d_model"], "n_layers": model["n_layers"], "ranks": ranks,
        "batch_per_rank": model["batch_size"], "context": model["context"], "views": views,
        "positions_per_step": model["batch_size"] * ranks * model["context"] * views,
        "corpus": hparams["ssl_dataset"], "git_hash": hparams["git_hash"],
    }


def main():
    frames, reference_probe = [], None
    for family, run in RUNS:
        hparams, files, steps, probe = read_run(run)
        facts = run_facts(run, hparams)
        if reference_probe is None:
            reference_probe = hparams["probe"]
        assert hparams["probe"] == reference_probe, f"{run}: probe settings differ from {RUNS[0][1]}: {hparams['probe']}"
        top1 = [probe[s]["probe_top1"] for s in steps]
        missing = (steps[-1] - steps[0]) // CADENCE + 1 - len(steps)
        frames.append(pl.DataFrame({
            "family": family, "run": run, **facts, "event_files": len(files),
            "event_bytes": sum(f.stat().st_size for f in files), "step": steps,
            "probe_top1": top1, "probe_auroc": [probe[s]["probe_auroc"] for s in steps]},
            schema_overrides={"event_bytes": pl.Int64}))  # a broadcast scalar int is Int32 below 2^31; one run exceeds 2.1 GB
        i = max(range(len(top1)), key=top1.__getitem__)
        print(f"{family} {facts['arch']} {run}: {len(files)} file(s), {len(steps)} probe rows, steps "
              f"{steps[0]:,}..{steps[-1]:,}{f' ({missing} missing)' if missing else ''}; top-1 first {top1[0]:.4f}, "
              f"best {top1[i]:.4f} at {steps[i]:,}, last {top1[-1]:.4f}; {facts['positions_per_step']:,} positions per step")
    df = pl.concat(frames).sort("family", "run", "step")
    df.write_parquet(OUT / "probe.parquet")
    print(f"{df.height} rows from {len(RUNS)} runs -> {OUT / 'probe.parquet'}; probe settings {reference_probe}")


if __name__ == "__main__":
    main()
