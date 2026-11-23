"""scripts/utils/report_items.py: the report registry is complete and layered.
Every path literal a renderer reads is a declared input or output, every
declared input exists (or is written by a collect.py beside the renderer) and
is referenced, every declared output is written by its script, no renderer
reads a run folder, a fine-tune checkpoint or another item's output; memmap
shards and a pretraining checkpoint only as declared inputs; a figure script
writes a figure and nothing else. Plus scripts/report_manifest.py on a
synthetic registry."""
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
from scripts.utils.report_items import MANIFEST, REPORT_ITEMS, all_outputs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PATH_LITERAL = re.compile(r'"([A-Za-z0-9_./-]+\.(?:parquet|json|yaml|csv|svg|png|md|npy|pt))"')
# Raw-artifact reads a renderer must not make: path literals naming a run folder or its files, and the
# calls that walk directories. Applied to code only (module docstring and comments stripped), so prose
# about the sources is allowed. A figure may load memmap shards and a pretraining checkpoint and compute
# in memory: np.load and torch are allowed, and PATH_LITERAL makes every shard or checkpoint path written
# out in a script a declared input.
RAW_PATH = re.compile(r'"[A-Za-z0-9_./*-]*(?:data/03_runs|/(?:records|run|result|probe)\.parquet|ckpt_[a-z]+\.pt|run\.json|'
                      r'\.out|events\.out\.tfevents)[A-Za-z0-9_./*-]*"')
RAW_CALL = re.compile(r'\.glob\(|rglob\(|os\.walk\(|iterdir\(|read_csv\(|^import (?:pysam|zarr)\b|'
                      r'^from (?:pysam|zarr)\b|pysam\.|zarr\.open', re.M)
ALLOWED_INPUT = re.compile(r'^(data/02_analysis/[A-Za-z0-9_]+\.parquet|data/02_analysis/encoder_oracle\.json|'
                           r'analysis/[A-Za-z0-9_]+/stats\.json|smrt_foundation/config\.py|'
                           r'data/01_processed/.+/schema\.json|data/01_processed/.+/shard_\d+\.npy|'
                           r'scripts/experiments/[A-Za-z0-9_]+/[A-Za-z0-9_]+/checkpoints/step_\d+\.pt|'
                           r'report/supplement/[A-Za-z0-9_]+/[A-Za-z0-9_]+\.parquet)$')  # the last: a collect.py's parquet in the figure's own folder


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


def _own_collector(item, path):
    """True where a declared input is the item's own intermediate: a parquet beside the script, written by a collect.py there."""
    return path.startswith('report/') and Path(path).parent == Path(item['script']).parent and (ROOT / Path(path).parent / 'collect.py').is_file()


class TestReportRegistry:
    def test_the_items(self):
        assert len(REPORT_ITEMS) == 24
        assert {name for name in REPORT_ITEMS if name.startswith('fig')} == {'fig1c_5mc_ladder', 'fig2_5mc_lift', 'fig3_m6a_label_efficiency'}
        assert not any(name.startswith(('s3_', 's12')) for name in REPORT_ITEMS)   # left the report with the protocol they belonged to

    def test_scripts_exist_and_outputs_lie_beside_them(self):
        for name, item in REPORT_ITEMS.items():
            assert (ROOT / item['script']).is_file(), f'{name}: script missing'
            for out in item['outputs']:
                assert Path(out).parent == Path(item['script']).parent, f'{name}: {out} is not beside its script'

    def test_declared_inputs_exist(self):
        if not (ROOT / 'data/02_analysis/ft_results.parquet').is_file():
            pytest.skip('the collected tables are not on this machine')
        for name, item in REPORT_ITEMS.items():
            missing = [p for p in item['inputs'] if not (ROOT / p).exists() and not _own_collector(item, p)]
            assert not missing, f'{name}: declared inputs missing on disk: {missing}'

    def test_every_path_literal_is_declared(self):
        for name, item in REPORT_ITEMS.items():
            folder = Path(item['script']).parent
            declared = set(item['inputs']) | set(item['outputs'])
            basenames = {Path(p).name for p in declared}
            for lit in PATH_LITERAL.findall(_source(item)):
                if '/' in lit:
                    assert lit in declared, f'{name}: reads or writes {lit!r}, not declared'
                else:
                    assert str(folder / lit) in declared or lit in basenames, f'{name}: {lit!r} is neither an output beside the script nor a declared input'

    def test_declared_inputs_are_referenced_and_allowed(self):
        for name, item in REPORT_ITEMS.items():
            src = _source(item)
            for p in item['inputs']:
                assert ALLOWED_INPUT.match(p), f'{name}: {p} is not a parquet, anchor stats, registry module, schema, shard or pretraining checkpoint'
                if p.startswith('report/'):   # a figure's own collected parquet: beside its script, written by a collect.py there
                    assert _own_collector(item, p), f'{name}: {p} is not the parquet of a collect.py in the item\'s folder'
                assert p in src or Path(p).parent.name in src, f'{name}: declared input {p} is never referenced'

    def test_outputs_written_and_unique(self):
        outs = all_outputs()
        assert len(outs) == len(set(outs)), 'an output is claimed by two items'
        for name, item in REPORT_ITEMS.items():
            src = _source(item)
            for out in item['outputs']:
                assert Path(out).name in src, f'{name}: never writes {out}'
        assert MANIFEST not in outs

    def test_layer_rule(self):
        outs = set(all_outputs())
        for name, item in REPORT_ITEMS.items():
            code = _code(item)
            hit = RAW_PATH.search(code) or RAW_CALL.search(code)
            assert hit is None, f'{name}: reads raw artifacts ({hit.group(0)!r})'
            leaks = [p for p in item['inputs'] if p in outs]
            assert not leaks, f'{name}: reads another renderer\'s output {leaks}'
            assert 'import scripts' not in code and 'from scripts' not in code, f'{name}: imports the scripts package'

    def test_a_figure_script_writes_a_figure_and_nothing_else(self):
        for name, item in REPORT_ITEMS.items():
            if not Path(item['script']).name.startswith('plot'):
                continue
            assert sorted(Path(out).suffix for out in item['outputs']) == ['.png', '.svg'], f'{name}: a figure script writes one svg and one png'
            docstring = ast.get_docstring(ast.parse(_source(item)))
            assert docstring and len(docstring.splitlines()) <= 4, f'{name}: the docstring of a figure script is at most four lines'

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
