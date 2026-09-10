"""scripts/dataset_inventory.py: BAM header, memmap schema and shard-header,
zarr and partition facts in long format from synthetic artifacts; the JSON
value round trip; the uniform fast path and its assertion; the empty case."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pysam
import pytest
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.dataset_inventory import collect, encode, flatten, memmap_facts, rows_in  # noqa: E402


def _bam(path, pm='m84108', pu='m84108_250101_000000_s1', lb='lib1', sm='sample1',
         ds='BINDINGKIT=103-426-500;SEQUENCINGKIT=103-426-500;READTYPE=CCS'):
    rg = {'ID': 'rg1', 'PL': 'PACBIO', 'PM': pm, 'PU': pu, 'DS': ds}
    if lb is not None:
        rg['LB'] = lb
    if sm is not None:
        rg['SM'] = sm
    pysam.AlignmentFile(str(path), 'wb', header={'HD': {'VN': '1.6'}, 'RG': [rg]}).close()
    return path


def _memmap(root, layout, schema, shard_rows):
    """layout: () for shards at the root, ('train',) or ('pos', 'train') for nested dirs;
    shard_rows: {layout parts: [rows per shard]}."""
    for parts, sizes in shard_rows.items():
        d = root.joinpath(*parts)
        d.mkdir(parents=True, exist_ok=True)
        (d / 'schema.json').write_text(json.dumps({**schema, 'split': parts[-1] if parts else 'all'}))
        for i, n in enumerate(sizes):
            np.save(d / f'shard_{i:05d}.npy', np.zeros((n, 4, 3), dtype=np.float16))
    return root


def _zarr(path, indptr, n_bases):
    g = zarr.open_group(str(path), mode='w')
    g.create_array('indptr', data=np.asarray(indptr, dtype=np.int64))
    g.create_array('data', data=np.zeros((n_bases, 3), dtype=np.uint8))
    return path


def _facts(df, dataset):
    return {r['item']: json.loads(r['value']) for r in df.filter(pl.col('dataset') == dataset).iter_rows(named=True)}


class TestDatasetInventory:
    def test_encode_round_trip_and_flatten(self):
        assert encode(None) == ('null', 'null') and encode(True) == ('true', 'bool')
        assert encode(np.int64(7)) == ('7', 'int') and encode(np.float64(0.7000000000000001)) == ('0.7000000000000001', 'float')
        assert encode(['Batch', 4096, 4]) == ('["Batch", 4096, 4]', 'list') and encode('x') == ('"x"', 'str')
        assert json.loads(encode(0.1 + 0.2)[0]) == 0.1 + 0.2
        assert dict(flatten({'a': 1, 'splits': {'seed': 42, 'fractions': {'train': 0.7}}})) == {
            'a': 1, 'splits.seed': 42, 'splits.fractions.train': 0.7}

    def test_bam_facts(self, tmp_path):
        df = collect(bams=[('pretraining', _bam(tmp_path / 'a.bam')),
                           ('5mC.pos', _bam(tmp_path / 'b.bam', pm='m64168', pu='m64168_200823', lb=None, sm=None,
                                            ds='READTYPE=CCS;BINDINGKIT=101-820-500;SEQUENCINGKIT=101-826-100'))])
        a, b = _facts(df, 'pretraining'), _facts(df, '5mC')
        assert a == {'bam.file': 'a.bam', 'bam.instrument': 'm84108', 'bam.movie': 'm84108_250101_000000_s1',
                     'bam.library': 'lib1', 'bam.sample': 'sample1', 'bam.binding_kit': '103-426-500',
                     'bam.sequencing_kit': '103-426-500', 'bam.read_type': 'CCS'}
        assert b['bam.pos.instrument'] == 'm64168' and b['bam.pos.library'] is None and b['bam.pos.sample'] is None
        assert b['bam.pos.binding_kit'] == '101-820-500' and b['bam.pos.sequencing_kit'] == '101-826-100'
        assert df.filter(pl.col('item') == 'bam.pos.library')['dtype'][0] == 'null'
        assert df['source'].str.ends_with('.bam').all()
        assert set(df.columns) == {'dataset', 'item', 'value', 'dtype', 'source'}

    def test_memmap_layouts_rows_and_schema(self, tmp_path):
        ssl = _memmap(tmp_path / 'ssl.memmap', (), {'output_shape': ['Batch', 4096, 4], 'features': ['seq', 'fi', 'fp', 'mask'],
                                                    'reverse_complement': True}, {(): [10, 10, 10, 3]})
        cpg = _memmap(tmp_path / 'cpg_pos.memmap', ('train',), {'context': 32, 'splits': {'train_pct': 0.7000000000000001, 'seed': 42}},
                      {('train',): [5, 6], ('val1',): [2]})
        m6a = _memmap(tmp_path / 'm6a.memmap', ('pos', 'train'), {'context': 32, 'splits': {'fractions': {'train': 0.7}, 'n_fibers': 9}},
                      {('pos', 'train'): [4, 4], ('neg', 'train'): [7], ('neg', 'val3'): [1, 1, 1]})
        df = collect(memmaps=[('pretraining', ssl), ('5mC.pos', cpg), ('m6A', m6a)], uniform={'pretraining'})
        p, c, m = _facts(df, 'pretraining'), _facts(df, '5mC'), _facts(df, 'm6A')
        assert p['rows'] == 33 and p['n_shards'] == 4 and p['schema.output_shape'] == ['Batch', 4096, 4]
        assert p['schema.reverse_complement'] is True and p['schema.features'] == ['seq', 'fi', 'fp', 'mask']
        assert c['rows.pos.train'] == 11 and c['rows.pos.val1'] == 2 and c['n_shards.pos.train'] == 2
        assert c['schema.pos.train.splits.train_pct'] == 0.7000000000000001 and c['schema.pos.train.splits.seed'] == 42
        assert c['schema.pos.val1.split'] == 'val1' and c['schema.pos.train.context'] == 32
        assert m['rows.pos.train'] == 8 and m['rows.neg.train'] == 7 and m['rows.neg.val3'] == 3
        assert m['schema.pos.train.splits.fractions.train'] == 0.7 and m['schema.neg.val3.splits.n_fibers'] == 9
        assert df.filter(pl.col('item') == 'rows.pos.train')['dtype'].to_list() == ['int', 'int']
        assert df.filter(pl.col('item') == 'schema.pos.train.context')['source'].str.ends_with('train/schema.json').all()

    def test_uniform_fast_path_assertion(self, tmp_path):
        ragged = _memmap(tmp_path / 'ragged.memmap', (), {'a': 1}, {(): [10, 9, 9]})
        with pytest.raises(AssertionError, match='not uniform'):
            memmap_facts('x', ragged, uniform=True)
        files = sorted((ragged).glob('shard_*.npy'))
        assert rows_in(files) == 28
        with pytest.raises(AssertionError, match='at least two'):
            rows_in(files[:1], uniform=True)

    def test_zarr_and_partition(self, tmp_path):
        z = _zarr(tmp_path / 'cpg_pos.zarr', [0, 5, 12, 20], 20)
        (tmp_path / 'partition.csv').write_text('fiber,split\nf1,train\nf2,train\nf3,val1\nf4,val3\n')
        df = collect(zarrs=[('5mC.pos', z)], partitions=[('m6A', tmp_path / 'partition.csv')])
        assert _facts(df, '5mC') == {'zarr.pos.reads': 3, 'zarr.pos.bases': 20}
        assert _facts(df, 'm6A') == {'fibers.train': 2, 'fibers.val1': 1, 'fibers.val3': 1}

    def test_nothing_given_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            collect()
        (tmp_path / 'empty.memmap').mkdir()
        with pytest.raises(SystemExit):
            collect(memmaps=[('x', tmp_path / 'empty.memmap')])
