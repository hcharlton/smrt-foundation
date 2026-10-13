"""Supplementary Table 3: the three datasets, read from the data itself.

Pretraining corpus: BAM header (instrument, movie, library, kits), memmap
schema and shard shapes (segments on disk now), and the segment count logged at
job start (the ssl_58 d768 run). 5mC benchmark: BAM headers, zarr stores
(reads, bases), memmap schema (split scheme) and shard shapes (rows per split
and class). m6A benchmark: memmap schema (chemistry, window geometry, label
provenance, split scheme), shard shapes, partition.csv (fibers per split) and
the label-noise stats. Species and library preparation are not in any artifact
and are left to the text. The raw reads (pysam headers, schema.json files,
.npy shard headers, zarr shapes, partition.csv) happen once in
scripts/dataset_inventory.py; this script reads its long-format parquet
data/02_analysis/datasets.parquet (dataset, item, JSON value, dtype, source),
the logged segment count from data/02_analysis/ssl_runs.parquet and
analysis/m6a_label_noise/stats.json. Outputs st3_datasets.md, st3_datasets.csv
and provenance.json beside this script.

  python report/datasets/make_table.py
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FACTS = ROOT / "data/02_analysis/datasets.parquet"
SSL_RUNS = ROOT / "data/02_analysis/ssl_runs.parquet"
NOISE = json.loads((ROOT / "analysis/m6a_label_noise/stats.json").read_text())["datasets"]["m6a_2_2 (train cell)"]
SPLITS = ["train", "val1", "val2", "val3"]
LADDER = [1000, 5000, 10000, 100000, 8000000]
BAM_FIELDS = {"instrument": "instrument", "movie": "movie", "library": "library", "sample": "sample",
              "binding_kit": "binding kit", "sequencing_kit": "sequencing kit", "read_type": "read type"}

inventory = pl.read_parquet(FACTS)
facts = {(r["dataset"], r["item"]): json.loads(r["value"]) for r in inventory.iter_rows(named=True)}


def fact(dataset, item):
    return facts[(dataset, item)]


def nested(dataset, prefix):
    """The facts below `prefix.` rebuilt as the nested dict the schema.json held."""
    out = {}
    for (d, item), v in facts.items():
        if d == dataset and item.startswith(prefix + "."):
            *path, last = item[len(prefix) + 1:].split(".")
            node = out
            for p in path:
                node = node.setdefault(p, {})
            node[last] = v
    return out


def bam_header(dataset, cls=None):
    prefix = "bam" + (f".{cls}" if cls else "")
    return {label: fact(dataset, f"{prefix}.{k}") for k, label in BAM_FIELDS.items()}


# ---------------------------------------------------------------- pretraining corpus
ssl_schema = nested("pretraining", "schema")
ssl_bam = bam_header("pretraining")
logged = int(pl.read_parquet(SSL_RUNS).filter(pl.col("arch") == "d768_L8").sort("segment").row(-1, named=True)["rows_logged"])
corpus = {
    "source BAM": fact("pretraining", "bam.file"), **ssl_bam,
    "segment length (bases)": ssl_schema["output_shape"][1],
    "views per tile": "forward and reverse-complement" if ssl_schema["reverse_complement"] else "forward",
    "channels": ", ".join(ssl_schema["features"]),
    "segments used in pretraining (logged at job start)": f"{logged:,}",
    "segments on disk now": f"{fact('pretraining', 'rows'):,}",
    "labels": "none",
}

# ---------------------------------------------------------------- 5mC
cpg_schema = nested("5mC", "schema.pos.train")
cpg = {}
for cls in ("pos", "neg"):
    per_split = {s: fact("5mC", f"rows.{cls}.{s}") for s in SPLITS}
    cpg[cls] = {"bam": bam_header("5mC", cls), "file": fact("5mC", f"bam.{cls}.file"),
                "reads": fact("5mC", f"zarr.{cls}.reads"), "bases": fact("5mC", f"zarr.{cls}.bases"),
                "rows": per_split, "rows_total": sum(per_split.values())}
tot = cpg["pos"]["rows_total"] + cpg["neg"]["rows_total"]
rows_per_read = {c: cpg[c]["rows_total"] / cpg[c]["reads"] for c in cpg}
cpg_table = {
    "source BAMs": f"{cpg['pos']['file']} (positive class), {cpg['neg']['file']} (negative class)",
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
m_schema = nested("m6A", "schema.pos.train")
m_rows = {cls: {s: fact("m6A", f"rows.{cls}.{s}") for s in SPLITS} for cls in ("pos", "neg")}
fib = {s: fact("m6A", f"fibers.{s}") for s in SPLITS}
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
      "Sources (collected by scripts/dataset_inventory.py into data/02_analysis/datasets.parquet): BAM headers (@RG PM / PU / LB / SM / DS) via pysam; "
      "memmap schema.json files; .npy shard headers for row counts; zarr indptr and data shapes for reads and bases; m6a_2_2.memmap/partition.csv; "
      "analysis/m6a_label_noise/stats.json; data/02_analysis/ssl_runs.parquet for the logged segment count. Species and library preparation are not recorded in these artifacts."]
(OUT / "st3_datasets.md").write_text("\n".join(md) + "\n")
pl.DataFrame([{"dataset": n, "item": k, "value": str(v)} for n, d in (("pretraining", corpus), ("5mC", cpg_table), ("m6A", m6a_table)) for k, v in d.items()]).write_csv(OUT / "st3_datasets.csv")
(OUT / "provenance.json").write_text(json.dumps({
    "facts": str(FACTS.relative_to(ROOT)),
    "bam_headers": {fact("pretraining", "bam.file"): ssl_bam, cpg["pos"]["file"]: cpg["pos"]["bam"], cpg["neg"]["file"]: cpg["neg"]["bam"]},
    "artifacts": sorted(inventory["source"].unique().to_list()),
    "label_noise": "analysis/m6a_label_noise/stats.json", "logged_segments_from": str(SSL_RUNS.relative_to(ROOT))}, indent=2))
print("\n".join(md))
