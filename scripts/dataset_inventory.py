"""Inventory the datasets behind the manuscript into one long-format parquet:
one row per fact (dataset, item, value, dtype, source) read from BAM headers,
memmap schema files and shard headers, zarr stores and the m6A fiber
partition.

    python -m scripts.dataset_inventory \
        --bam pretraining=data/00_raw/unlabeled/yoran_kinetics_diploid.bam \
        --bam 5mC.pos=data/00_raw/labeled/methylated_hifi_reads.bam \
        --bam 5mC.neg=data/00_raw/labeled/unmethylated_hifi_reads.bam \
        --memmap pretraining=data/01_processed/ssl_sets/yoran_raw.memmap --uniform pretraining \
        --memmap 5mC.pos=data/01_processed/val_sets/cpg_pos_v2.memmap \
        --memmap 5mC.neg=data/01_processed/val_sets/cpg_neg_v2.memmap \
        --memmap m6A=data/01_processed/val_sets/m6a_2_2.memmap \
        --zarr 5mC.pos=data/01_processed/ssl_sets/cpg_pos.zarr \
        --zarr 5mC.neg=data/01_processed/ssl_sets/cpg_neg.zarr \
        --partition m6A=data/01_processed/val_sets/m6a_2_2.memmap/partition.csv \
        --out data/02_analysis/datasets.parquet

The raw reads that report/datasets used to do itself, done once with
provenance so the table (and any later figure) reads a parquet at a fixed
path. NAME is `<dataset>[.<class>]`. Items are dotted: the section, the class
from NAME if any, the artifact's directory relative to the root if any, then
the key, so the three memmap layouts (pretraining store: shards at the root;
5mC: `<split>/`; m6A: `<class>/<split>/`) need no per-dataset code:

  bam[.<class>].{file,instrument,movie,library,sample,binding_kit,sequencing_kit,read_type}
      @RG PM / PU / LB / SM and the DS key=value list (pysam, check_sq=False)
  schema[.<class>][.<subdir>].<key>[.<subkey>]
      every schema.json under a memmap root, nested dicts flattened
  rows[.<class>][.<subdir>], n_shards[.<class>][.<subdir>]
      per directory holding shard_*.npy, from the .npy headers only
  zarr.<class>.{reads,bases}
      indptr and data shapes
  fibers.<split>
      partition.csv

`--uniform NAME` counts a store of equal shards (one partial tail) from the
first, second and last headers, asserting the first two agree. Values are
JSON-encoded so None, bools, ints, floats and lists round-trip with a single
json.loads; `dtype` names the original type.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pysam
import zarr

ROOT = Path(__file__).resolve().parents[1]
BAM_TAGS = {'PM': 'instrument', 'PU': 'movie', 'LB': 'library', 'SM': 'sample'}
DS_KEYS = {'BINDINGKIT': 'binding_kit', 'SEQUENCINGKIT': 'sequencing_kit', 'READTYPE': 'read_type'}


def rel(p):
    """Repo-relative path string, symlinks kept as given (the raw BAMs are links
    into DerivedData); absolute when the path is outside the repo."""
    for q in (Path(os.path.abspath(p)), Path(p).resolve()):
        try:
            return str(q.relative_to(ROOT))
        except ValueError:
            continue
    return os.path.abspath(p)


def encode(v):
    """(json text, dtype name) for one fact value."""
    if hasattr(v, 'item'):
        v = v.item()
    if v is None:
        dtype = 'null'
    elif isinstance(v, bool):
        dtype = 'bool'
    elif isinstance(v, int):
        dtype = 'int'
    elif isinstance(v, float):
        dtype = 'float'
    elif isinstance(v, str):
        dtype = 'str'
    elif isinstance(v, (list, tuple)):
        dtype = 'list'
        v = list(v)
    else:
        raise TypeError(f'unsupported fact value {v!r}')
    return json.dumps(v), dtype


def flatten(d, prefix=''):
    for k, v in d.items():
        key = f'{prefix}.{k}' if prefix else str(k)
        if isinstance(v, dict):
            yield from flatten(v, key)
        else:
            yield key, v


def split_name(name):
    """'<dataset>[.<class>]' -> (dataset, class or None)."""
    ds, _, cls = name.partition('.')
    if not ds:
        sys.exit(f'NAME must be <dataset>[.<class>], got {name!r}')
    return ds, cls or None


def item(*parts):
    return '.'.join(str(p) for p in parts if p)


def fact(dataset, key, value, source):
    text, dtype = encode(value)
    return {'dataset': dataset, 'item': key, 'value': text, 'dtype': dtype, 'source': rel(source)}


def rows_in(files, uniform=False):
    """Rows across shard files from the .npy headers (mmap_mode never touches the data)."""
    if not uniform:
        return sum(int(np.load(f, mmap_mode='r').shape[0]) for f in files)
    assert len(files) >= 2, f'{files[0].parent}: the uniform fast path needs at least two shards'
    first, second, last = (int(np.load(files[i], mmap_mode='r').shape[0]) for i in (0, 1, -1))
    assert first == second, f'{files[0].parent}: shards are not uniform'
    return first * (len(files) - 1) + last


def bam_facts(name, path):
    ds, cls = split_name(name)
    rg = pysam.AlignmentFile(str(path), 'rb', check_sq=False).header.to_dict()['RG'][0]
    kits = dict(kv.split('=', 1) for kv in rg.get('DS', '').split(';') if '=' in kv)
    values = {'file': Path(path).name, **{v: rg.get(k) for k, v in BAM_TAGS.items()},
              **{v: kits.get(k) for k, v in DS_KEYS.items()}}
    return [fact(ds, item('bam', cls, k), v, path) for k, v in values.items()]


def memmap_facts(name, root, uniform=False):
    ds, cls = split_name(name)
    root = Path(root)
    out = []
    for schema in sorted(root.rglob('schema.json')):
        sub = schema.parent.relative_to(root).parts
        for k, v in flatten(json.loads(schema.read_text())):
            out.append(fact(ds, item('schema', cls, *sub, k), v, schema))
    shard_dirs = sorted({f.parent for f in root.rglob('shard_*.npy')})
    if not out and not shard_dirs:
        sys.exit(f'{root}: no schema.json or shard_*.npy below it')
    for d in shard_dirs:
        sub = d.relative_to(root).parts
        files = sorted(d.glob('shard_*.npy'))
        out.append(fact(ds, item('n_shards', cls, *sub), len(files), d))
        out.append(fact(ds, item('rows', cls, *sub), rows_in(files, uniform), d))
    return out


def zarr_facts(name, path):
    ds, cls = split_name(name)
    z = zarr.open(str(path), mode='r')
    return [fact(ds, item('zarr', cls, 'reads'), int(z['indptr'].shape[0]) - 1, path),
            fact(ds, item('zarr', cls, 'bases'), int(z['data'].shape[0]), path)]


def partition_facts(name, path):
    ds, cls = split_name(name)
    counts = pl.read_csv(path).group_by('split').len().sort('split')
    return [fact(ds, item('fibers', cls, s), int(n), path) for s, n in counts.rows()]


def collect(bams=(), memmaps=(), uniform=(), zarrs=(), partitions=()):
    """Each argument is [(NAME, path)]; uniform lists the memmap NAMEs with equal shards."""
    rows = []
    for name, p in bams:
        rows += bam_facts(name, p)
    for name, p in memmaps:
        rows += memmap_facts(name, p, uniform=name in uniform)
    for name, p in zarrs:
        rows += zarr_facts(name, p)
    for name, p in partitions:
        rows += partition_facts(name, p)
    if not rows:
        sys.exit('nothing to inventory: give --bam, --memmap, --zarr or --partition')
    return pl.DataFrame(rows, schema={'dataset': pl.Utf8, 'item': pl.Utf8, 'value': pl.Utf8,
                                      'dtype': pl.Utf8, 'source': pl.Utf8})


def _pairs(specs, flag):
    out = []
    for spec in specs or []:
        if '=' not in spec:
            sys.exit(f'{flag} expects NAME=PATH, got {spec!r}')
        name, p = spec.split('=', 1)
        out.append((name, Path(p)))
    return out


def main():
    ap = argparse.ArgumentParser(description='Inventory dataset facts into one long-format parquet.')
    ap.add_argument('--bam', action='append', metavar='NAME=PATH', help='BAM whose @RG header is read (repeatable)')
    ap.add_argument('--memmap', action='append', metavar='NAME=ROOT', help='memmap root walked for schema.json and shard_*.npy')
    ap.add_argument('--uniform', action='append', default=[], metavar='NAME', help='memmap NAME whose shards are equal (fast count)')
    ap.add_argument('--zarr', action='append', metavar='NAME=PATH', help='zarr store with indptr and data arrays')
    ap.add_argument('--partition', action='append', metavar='NAME=CSV', help='partition.csv with a split column')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    df = collect(bams=_pairs(args.bam, '--bam'), memmaps=_pairs(args.memmap, '--memmap'), uniform=set(args.uniform),
                 zarrs=_pairs(args.zarr, '--zarr'), partitions=_pairs(args.partition, '--partition'))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.write_parquet(args.out)
    print(f'{df.height} facts -> {args.out}')
    print(df.group_by('dataset', maintain_order=True).agg(pl.len().alias('facts'),
                                                          pl.col('item').str.split('.').list.first().n_unique().alias('sections')))


if __name__ == '__main__':
    main()
