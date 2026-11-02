"""scripts/utils/report_items.py: the report registry is complete and layered.
Every path literal a renderer reads is a declared input or output, every
declared input exists and is referenced, every declared output is written by
its script, no renderer reads a run directory, a fine-tune checkpoint, a dump
or another item's output; memmap shards and a pretraining checkpoint only as
declared inputs. Plus scripts/report_manifest.py on a synthetic registry."""
from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.report_manifest import build_manifest, check_manifest  # noqa: E402
from scripts.utils.report_items import MANIFEST, POLISHED_ITEMS, REPORT_ITEMS, all_outputs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ITEMS = {**REPORT_ITEMS, **{f'{k}_polished': v for k, v in POLISHED_ITEMS.items()}}  # the flat rewrite's mirror under report_polished/ obeys the same rules
PATH_LITERAL = re.compile(r'"([A-Za-z0-9_./-]+\.(?:parquet|json|yaml|csv|svg|png|md|npy|pt))"')
# Raw-artifact reads a renderer must not make: path literals naming run-dir
# files, and the calls that walk them. Applied to code only (module docstring
# and comments stripped), so prose about the sources is allowed. Since
# 2026-10-06 a figure may load memmap shards and a pretraining checkpoint and
# compute in memory: np.load and torch are allowed, and PATH_LITERAL makes
# every shard or checkpoint path written out in a script a declared input.
RAW_PATH = re.compile(r'"[A-Za-z0-9_./-]*(?:results\.csv|best_ckpt\.pt|preds_[a-z0-9]+\.parquet|probe_history[A-Za-z0-9_]*\.csv|'
                      r'inter_ssl_eval\.csv|\.out|events\.out\.tfevents)[A-Za-z0-9_./*-]*"')
RAW_CALL = re.compile(r'\.glob\(|rglob\(|os\.walk\(|iterdir\(|read_csv\(|^import (?:pysam|zarr)\b|'
                      r'^from (?:pysam|zarr)\b|pysam\.|zarr\.open', re.M)
ALLOWED_INPUT = re.compile(r'^(data/02_analysis/[A-Za-z0-9_]+\.parquet|analysis/[A-Za-z0-9_]+/stats\.json|'
                           r'scripts/experiments/[A-Za-z0-9_]+/config\.yaml|data/01_processed/.+/schema\.json|'
                           r'data/01_processed/.+/shard_\d+\.npy|'
                           r'scripts/experiments/[A-Za-z0-9_]+/[A-Za-z0-9_]+/checkpoints/step_\d+\.pt|'
                           r'report/supplement/[A-Za-z0-9_]+/[A-Za-z0-9_]+\.parquet)$')  # the last: a collect.py's parquet in the figure's own folder (2026-10-08)


def _source(item):
    return (ROOT / item['script']).read_text()


def _code(item):
    """The script without its module docstring and comments."""
    src = _source(item)
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], 'value', None), ast.Constant) \
            and isinstance(tree.body[0].value.value, str):
        lines = lines[tree.body[0].end_lineno:]
    toks = [t for t in tokenize.generate_tokens(io.StringIO(''.join(lines)).readline) if t.type != tokenize.COMMENT]
    return tokenize.untokenize(toks)


class TestReportRegistry:
    def test_scripts_inputs_and_outputs_exist(self):
        for name, item in ITEMS.items():
            assert (ROOT / item['script']).is_file(), f'{name}: script missing'
            missing = [p for p in item['inputs'] if not (ROOT / p).exists()]
            assert not missing, f'{name}: declared inputs missing on disk: {missing}'
            for out in item['outputs']:
                assert Path(out).parent == Path(item['script']).parent, f'{name}: {out} is not beside its script'

    def test_every_path_literal_is_declared(self):
        for name, item in ITEMS.items():
            folder = Path(item['script']).parent
            declared = set(item['inputs']) | set(item['outputs'])
            basenames = {Path(p).name for p in declared}
            for lit in PATH_LITERAL.findall(_source(item)):
                if '/' in lit:
                    assert lit in declared, f'{name}: reads or writes {lit!r}, not declared'
                else:
                    assert str(folder / lit) in declared or lit in basenames, f'{name}: {lit!r} is neither an output beside the script nor a declared input'

    def test_declared_inputs_are_referenced_and_allowed(self):
        for name, item in ITEMS.items():
            src = _source(item)
            for p in item['inputs']:
                assert ALLOWED_INPUT.match(p), f'{name}: {p} is not a parquet, anchor stats, config, schema, shard or pretraining checkpoint'
                if p.startswith('report/'):  # a figure's own collected parquet: beside its script, nowhere else (a report_polished/ script reads it from its mirror folder under report/)
                    home = Path(item['script']).parent
                    assert Path(p).parent in (home, Path(str(home).replace('report_polished/', 'report/', 1))), f'{name}: {p} is a parquet of another folder'
                assert p in src or Path(p).parent.name in src, f'{name}: declared input {p} is never referenced'

    def test_outputs_written_and_unique(self):
        outs = all_outputs() + [o for item in POLISHED_ITEMS.values() for o in item['outputs']]
        assert len(outs) == len(set(outs)), 'an output is claimed by two items'
        for name, item in ITEMS.items():
            src = _source(item)
            for out in item['outputs']:
                assert Path(out).name in src, f'{name}: never writes {out}'
        assert MANIFEST not in outs

    def test_layer_rule(self):
        outs = set(all_outputs())
        for name, item in ITEMS.items():
            code = _code(item)
            hit = RAW_PATH.search(code) or RAW_CALL.search(code)
            assert hit is None, f'{name}: reads raw artifacts ({hit.group(0)!r})'
            leaks = [p for p in item['inputs'] if p in outs]
            assert not leaks, f'{name}: reads another renderer\'s output {leaks}'
            assert 'import scripts' not in code and 'from scripts' not in code, f'{name}: imports the repo'

    def test_manifest_build_and_check(self, tmp_path):
        (tmp_path / 'report/x').mkdir(parents=True)
        (tmp_path / 'data').mkdir()
        (tmp_path / 'report/x/plot.py').write_text('print(1)\n')
        (tmp_path / 'data/in.parquet').write_bytes(b'abc')
        (tmp_path / 'report/x/out.svg').write_bytes(b'<svg/>')
        items = {'x': {'script': 'report/x/plot.py', 'inputs': ['data/in.parquet'], 'outputs': ['report/x/out.svg']}}
        m = build_manifest(items, tmp_path)
        assert m['items']['x']['outputs']['report/x/out.svg']['size'] == 6
        assert m['items']['x']['inputs']['data/in.parquet'] == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
        assert check_manifest(items, tmp_path, m) == []
        json.dumps(m)  # serialisable (git may be None outside a checkout)
        (tmp_path / 'data/in.parquet').write_bytes(b'abd')
        problems = check_manifest(items, tmp_path, m)
        assert len(problems) == 1 and 'rendered from other content' in problems[0] and 'data/in.parquet' in problems[0]
        (tmp_path / 'report/x/out.svg').write_bytes(b'<svg>2</svg>')
        assert 're-rendered' in check_manifest(items, tmp_path, m)[0]
        assert 'registered but not in the manifest' in check_manifest({**items, 'y': items['x']}, tmp_path, m)[1]
        assert check_manifest({}, tmp_path, m) == ['x: in the manifest but not registered']
        (tmp_path / 'report/x/out.svg').unlink()
        assert check_manifest(items, tmp_path, m) == ["x: outputs missing: ['report/x/out.svg']"]
