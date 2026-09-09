"""Supplementary Table 3: the three datasets, read from the data itself.

Pretraining corpus: BAM header (instrument, movie, library, kits), memmap
schema and shard shapes (segments on disk now), and the segment count logged at
job start (report/pretraining_runs). 5mC benchmark: BAM headers, zarr stores
(reads, bases), memmap schema (split scheme) and shard shapes (rows per split
and class). m6A benchmark: memmap schema (chemistry, window geometry, label
provenance, split scheme), shard shapes, partition.csv (fibers per split) and
the label-noise stats. Species and library preparation are not in any artifact
and are left to the text. Shard shapes are read from the .npy headers only.
Outputs st3_datasets.md, st3_datasets.csv and provenance.json beside this script.

  python report/datasets/make_table.py
"""

import glob
import json
from pathlib import Path

import numpy as np
import polars as pl
import pysam
import zarr

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RAW = ROOT / "data/00_raw"
SETS = ROOT / "data/01_processed/val_sets"
SSL = ROOT / "data/01_processed/ssl_sets"
PRETRAIN_CSV = ROOT / "report/pretraining_runs/st2_pretraining_runs.csv"
NOISE = json.loads((ROOT / "analysis/m6a_label_noise/stats.json").read_text())["datasets"]["m6a_2_2 (train cell)"]
SPLITS = ["train", "val1", "val2", "val3"]
LADDER = [1000, 5000, 10000, 100000, 8000000]


def rows_in(d, uniform=False):
    """Rows across a shard directory from the .npy headers. With uniform=True (the
    pretraining store: thousands of equal shards, one partial tail) only the first,
    second and last headers are read, after checking the first two agree."""
    files = sorted(glob.glob(f"{d}/shard_*.npy"))
    if not uniform:
        return sum(np.load(f, mmap_mode="r").shape[0] for f in files)
    first, second, last = (np.load(files[i], mmap_mode="r").shape[0] for i in (0, 1, -1))
    assert first == second, f"{d}: shards are not uniform"
    return first * (len(files) - 1) + last


def bam_header(path):
    rg = pysam.AlignmentFile(str(path), "rb", check_sq=False).header.to_dict()["RG"][0]
    kits = dict(kv.split("=") for kv in rg["DS"].split(";") if "=" in kv)
    return {"instrument": rg.get("PM"), "movie": rg.get("PU"), "library": rg.get("LB"), "sample": rg.get("SM"),
            "binding kit": kits.get("BINDINGKIT"), "sequencing kit": kits.get("SEQUENCINGKIT"), "read type": kits.get("READTYPE")}


# ---------------------------------------------------------------- pretraining corpus
ssl_schema = json.loads((SSL / "yoran_raw.memmap/schema.json").read_text())
ssl_bam = bam_header(RAW / "unlabeled/yoran_kinetics_diploid.bam")
logged = int(pl.read_csv(PRETRAIN_CSV).filter(pl.col("arch") == "d768_L8")["training rows (4096-base segments, fwd + revcomp, as logged)"][0])
corpus = {
    "source BAM": "yoran_kinetics_diploid.bam", **ssl_bam,
    "segment length (bases)": ssl_schema["output_shape"][1],
    "views per tile": "forward and reverse-complement" if ssl_schema["reverse_complement"] else "forward",
    "channels": ", ".join(ssl_schema["features"]),
    "segments used in pretraining (logged at job start)": f"{logged:,}",
    "segments on disk now": f"{rows_in(SSL / 'yoran_raw.memmap', uniform=True):,}",
    "labels": "none",
}

# ---------------------------------------------------------------- 5mC
cpg_schema = json.loads((SETS / "cpg_pos_v2.memmap/train/schema.json").read_text())
cpg = {}
for cls, bam in (("pos", "methylated_hifi_reads.bam"), ("neg", "unmethylated_hifi_reads.bam")):
    z = zarr.open(str(SSL / f"cpg_{cls}.zarr"), mode="r")
    n_reads, n_bases = z["indptr"].shape[0] - 1, int(z["data"].shape[0])
    per_split = {s: rows_in(SETS / f"cpg_{cls}_v2.memmap" / s) for s in SPLITS}
    cpg[cls] = {"bam": bam_header(RAW / "labeled" / bam), "reads": n_reads, "bases": n_bases, "rows": per_split, "rows_total": sum(per_split.values())}
tot = cpg["pos"]["rows_total"] + cpg["neg"]["rows_total"]
rows_per_read = {c: cpg[c]["rows_total"] / cpg[c]["reads"] for c in cpg}
cpg_table = {
    "source BAMs": "methylated_hifi_reads.bam (positive class), unmethylated_hifi_reads.bam (negative class)",
    "instrument / movies": f"{cpg['pos']['bam']['instrument']}; {cpg['pos']['bam']['movie']} (pos), {cpg['neg']['bam']['movie']} (neg); one SMRT cell each",
    "kits (binding / sequencing)": f"{cpg['pos']['bam']['binding kit']} / {cpg['pos']['bam']['sequencing kit']}",
    "reads (pos / neg)": f"{cpg['pos']['reads']:,} / {cpg['neg']['reads']:,}",
    "mean read length (pos / neg)": f"{cpg['pos']['bases'] / cpg['pos']['reads']:,.0f} / {cpg['neg']['bases'] / cpg['neg']['reads']:,.0f} bases",
    "label": "the library's methylation status, assigned to every window of every read",
    "window": f"{cpg_schema['context']} bases centred on each CpG; two rows per site (forward view with {'/'.join(cpg_schema['fwd_kinetics'])}, reverse view with {'/'.join(cpg_schema['rev_kinetics'])} re-indexed to the reverse complement)",
    "channels": ", ".join(cpg_schema["features"]),
    "windows (pos / neg / total)": f"{cpg['pos']['rows_total']:,} / {cpg['neg']['rows_total']:,} / {tot:,}",
    "CpG sites (windows / 2)": f"{tot // 2:,}",
    "natural positive fraction": f"{cpg['pos']['rows_total'] / tot:.3f} (every training and evaluation set is drawn class-balanced)",
    "windows per read (pos / neg)": f"{rows_per_read['pos']:.0f} / {rows_per_read['neg']:.0f}",
    "split": f"by read, seed {cpg_schema['splits']['seed']}, scheme {cpg_schema['splits']['scheme']}, "
             + " / ".join(f"{s} {cpg_schema['splits'][s + '_pct']:.2f}" for s in SPLITS),
    "rows per split (pos / neg)": "; ".join(f"{s} {cpg['pos']['rows'][s]:,} / {cpg['neg']['rows'][s]:,}" for s in SPLITS),
    "approx. molecules per class in a training block": ", ".join(f"{n // 1000 if n < 1e6 else '8M'}{'k' if n < 1e6 else ''}: {n / 2 / np.mean(list(rows_per_read.values())):,.0f}" for n in LADDER)
                                                      + " (first-n rows per class in stored read order; exact counts in the text)",
}

# ---------------------------------------------------------------- m6A
m_schema = json.loads((SETS / "m6a_2_2.memmap/pos/train/schema.json").read_text())
m_rows = {cls: {s: rows_in(SETS / f"m6a_2_2.memmap/{cls}/{s}") for s in SPLITS} for cls in ("pos", "neg")}
fibers = pl.read_csv(SETS / "m6a_2_2.memmap/partition.csv").group_by("split").len().sort("split")
fib = dict(fibers.rows())
noise = {r["split"]: r for r in NOISE["suspect_rates"]}
m_tot = sum(m_rows["pos"].values()) + sum(m_rows["neg"].values())
m6a_table = {
    "source": f"fibertools training data, {Path(m_schema['source_dir']).name}; chemistry {m_schema['chemistry']}",
    "label provenance": m_schema["label_provenance"],
    "window": f"{m_schema['window']} bases in the source, placed at offsets {m_schema['window_offset']}-{m_schema['window_offset'] + m_schema['window'] - 1} of a {m_schema['context']}-base row "
              f"(centre {m_schema['center_base']} at index {m_schema['center_index']}); {m_schema['context'] - m_schema['window']} of {m_schema['context']} positions padded and flagged in the mask channel",
    "frame": m_schema["frame_note"],
    "kinetics": m_schema["kinetics_note"],
    "windows (pos / neg / total)": f"{sum(m_rows['pos'].values()):,} / {sum(m_rows['neg'].values()):,} / {m_tot:,}",
    "natural positive fraction": f"{sum(m_rows['pos'].values()) / m_tot:.4f}",
    "fibers": f"{m_schema['splits']['n_fibers']:,}",
    "split": f"by {m_schema['splits']['unit']}, seed {m_schema['splits']['seed']}, scheme {m_schema['splits']['scheme']}, "
             + " / ".join(f"{s} {m_schema['splits']['fractions'][s]:.2f}" for s in SPLITS),
    "rows per split (pos / neg)": "; ".join(f"{s} {m_rows['pos'][s]:,} / {m_rows['neg'][s]:,}" for s in SPLITS),
    "fibers per split": "; ".join(f"{s} {fib[s]:,}" for s in SPLITS),
    "suspect positives at the reference CNN's t95": f"t95 = {NOISE['t95']:.4f}; " + "; ".join(f"{s} {noise[s]['suspect_pos_rate']:.1%}" for s in SPLITS) + " (negatives below 0.6% in every split)",
}

# ---------------------------------------------------------------- write
def md_table(title, d):
    return [f"## {title}", "", "| item | value |", "|---|---|", *[f"| {k} | {v} |" for k, v in d.items()], ""]

md = ["# Datasets", "", *md_table("Pretraining corpus", corpus), *md_table("5mC benchmark", cpg_table), *md_table("m6A benchmark", m6a_table),
      "Sources: BAM headers (@RG PM / PU / LB / SM / DS) via pysam; memmap schema.json files; .npy shard headers for row counts; "
      "zarr indptr and data shapes for reads and bases; m6a_2_2.memmap/partition.csv; analysis/m6a_label_noise/stats.json; "
      "report/pretraining_runs/st2_pretraining_runs.csv for the logged segment count. Species and library preparation are not recorded in these artifacts."]
(OUT / "st3_datasets.md").write_text("\n".join(md) + "\n")
pl.DataFrame([{"dataset": n, "item": k, "value": str(v)} for n, d in (("pretraining", corpus), ("5mC", cpg_table), ("m6A", m6a_table)) for k, v in d.items()]).write_csv(OUT / "st3_datasets.csv")
(OUT / "provenance.json").write_text(json.dumps({
    "bam_headers": {"yoran_kinetics_diploid.bam": ssl_bam, "methylated_hifi_reads.bam": cpg["pos"]["bam"], "unmethylated_hifi_reads.bam": cpg["neg"]["bam"]},
    "memmaps": {"pretraining": str((SSL / "yoran_raw.memmap").relative_to(ROOT)), "5mC": [str((SETS / f"cpg_{c}_v2.memmap").relative_to(ROOT)) for c in ("pos", "neg")],
                "m6A": str((SETS / "m6a_2_2.memmap").relative_to(ROOT))},
    "zarr": [str((SSL / f"cpg_{c}.zarr").relative_to(ROOT)) for c in ("pos", "neg")],
    "label_noise": "analysis/m6a_label_noise/stats.json", "logged_segments_from": str(PRETRAIN_CSV.relative_to(ROOT))}, indent=2))
print("\n".join(md))
