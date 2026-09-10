"""Write report/MANIFEST.json, the content record of the manuscript's figure and
table set, or check the rendered outputs against it.

    python -m scripts.report_manifest --out report/MANIFEST.json
    python -m scripts.report_manifest --out report/MANIFEST.json --check

One entry per item of scripts/utils/report_items.py: sha256 and size of every
declared output, sha256 of the script and of every declared input, and the git
commit (with a dirty flag) at render time. The `report` gwf target runs the
first form after every stale renderer, so a committed MANIFEST.json is the
figure freeze: it says which input content each figure was rendered from.

gwf marks an item fresh when its outputs are newer than its inputs by mtime. A
checkout can make a committed output newer than an input whose content
changed, so `--check` recomputes the hashes and exits 1 listing every item
whose outputs still match the manifest while an input or the script does not
(rendered from other content), or whose outputs no longer match it
(re-rendered without rewriting the manifest), or which is missing on either
side.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.utils.report_items import MANIFEST, REPORT_ITEMS

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_state(root):
    """{'commit', 'dirty'} of the checkout, or None outside git."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip() != ''
    except (OSError, subprocess.CalledProcessError):
        return None
    return {'commit': commit, 'dirty': dirty}


def build_manifest(items, root):
    root = Path(root)
    out = {'generated_by': 'scripts/report_manifest.py', 'git': git_state(root), 'items': {}}
    for name, item in items.items():
        out['items'][name] = {
            'script': {'path': item['script'], 'sha256': sha256(root / item['script'])},
            'inputs': {p: sha256(root / p) for p in item['inputs']},
            'outputs': {p: {'size': (root / p).stat().st_size, 'sha256': sha256(root / p)} for p in item['outputs']},
        }
    return out


def check_manifest(items, root, manifest):
    """Problems (list of strings) between the registry's files on disk and the manifest."""
    root = Path(root)
    problems = []
    recorded = manifest.get('items', {})
    for name in recorded:
        if name not in items:
            problems.append(f'{name}: in the manifest but not registered')
    for name, item in items.items():
        rec = recorded.get(name)
        if rec is None:
            problems.append(f'{name}: registered but not in the manifest')
            continue
        missing = [p for p in item['outputs'] if not (root / p).exists()]
        if missing:
            problems.append(f'{name}: outputs missing: {missing}')
            continue
        out_changed = [p for p in item['outputs']
                       if p not in rec['outputs'] or sha256(root / p) != rec['outputs'][p]['sha256']]
        in_changed = [p for p in item['inputs']
                      if p not in rec['inputs'] or not (root / p).exists() or sha256(root / p) != rec['inputs'][p]]
        if sha256(root / item['script']) != rec['script']['sha256']:
            in_changed.append(item['script'])
        if out_changed:
            problems.append(f'{name}: outputs differ from the manifest (re-rendered, manifest not rewritten): {out_changed}')
        elif in_changed:
            problems.append(f'{name}: outputs match the manifest but were rendered from other content: {in_changed}')
    return problems


def main():
    ap = argparse.ArgumentParser(description='Write or check the report MANIFEST.json.')
    ap.add_argument('--out', default=MANIFEST, help=f'manifest path (default {MANIFEST})')
    ap.add_argument('--check', action='store_true', help='compare disk against the manifest instead of writing it')
    args = ap.parse_args()
    out = Path(args.out) if os.path.isabs(args.out) else ROOT / args.out
    if args.check:
        if not out.exists():
            sys.exit(f'no manifest at {out}')
        problems = check_manifest(REPORT_ITEMS, ROOT, json.loads(out.read_text()))
        if problems:
            print('\n'.join(problems))
            sys.exit(1)
        print(f'{out}: {len(REPORT_ITEMS)} items match their recorded inputs and outputs')
        return
    manifest = build_manifest(REPORT_ITEMS, ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    n_files = sum(len(i['outputs']) for i in manifest['items'].values())
    print(f'{len(manifest["items"])} items, {n_files} output files -> {out}')


if __name__ == '__main__':
    main()
