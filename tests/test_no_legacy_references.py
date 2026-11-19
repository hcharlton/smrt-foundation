"""No tracked file of the live tree names the damaged data generation or the replaced evaluation layer.

The stores built before the strand-view fix, the encoders pretrained on them, the arms fine-tuned from
those encoders and the scripts that trained, scored and collected them were removed to archive/ in
2026-11. This test keeps them out: it reads every text file git tracks or would track outside archive/
and fails with every file:line that holds one of the names below, in code, configs, docstrings and
comments alike; a path that holds one is reported as line 0. The names are assembled from fragments so
that this file passes its own check.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# directories that are not the live tree (tracking/, data/ and training_logs/ are untracked as well)
EXCLUDED = ('archive/', 'tracking/', 'data/', 'training_logs/', '.venv/', '.git/', '.gwf/')
EXCLUDED_FILES = ('CLAUDE.md',)

FRAGMENTS = [
    # stores of the damaged generation and the writers that built them
    ('yoran_raw', r'\.memmap'), ('yoran', r'\.zarr'), ('cpg_pos', '_v2'), ('cpg_neg', '_v2'), ('_v2', r'\.memmap'),
    ('two', 'way'), ('ob', '007'), ('(?<![0-9A-Za-z])da', '1(?!_subset_10k)'), ('instance', 'Norm'), ('fwd', 'rev'),
    ('zarr_to_methyl_memmap', '_v2'),
    # the encoders pretrained on them
    ('ssl', '_58'), ('ssl', '58'), ('size_d768_L8', '_long'), ('size_', 'd1024'), ('archive/', 'training_logs'),
    # the retired trainers, configs and report generation
    ('ds', '_grid'), ('report', '_v2'), ('supervised', r'\.yaml'), ('supervised', '_53'), ('supervised', '_54'),
    # the retired fine-tuning experiments
    ('finetune', '_example'), ('finetune', '_lown'), ('finetune', '_recipe_grid'), ('m6a', '_grid_2_2'),
    ('finetune', '_frozen_full'), ('finetune', '_stable_joint'), ('finetune', '_scratch_search_cpgv3'),
    ('finetune', '_scratch_tuned_cpgv3'), ('m6a', '_frozen_full'), ('m6a', '_stable_joint'),
    # the replaced evaluators, collectors and checkpoint name
    ('ft', '_eval'), ('grid', '_collect'), ('pred', '_collect'), ('best', '_ckpt'),
]
FORBIDDEN = re.compile('|'.join(a + b for a, b in FRAGMENTS))


def tracked_files():
    """Tracked files and untracked ones that are not ignored, so a file is checked before its first commit."""
    names = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    return [n for n in names if not n.startswith(EXCLUDED) and n not in EXCLUDED_FILES and (ROOT / n).is_file()]


def hits(path):
    """(line number, matched name, line) for every forbidden name in a path (line 0) and in its text;
    a binary file has no text."""
    found = [(0, m.group(0), path) for m in FORBIDDEN.finditer(path)]
    try:
        text = (ROOT / path).read_text()
    except UnicodeDecodeError:
        return found
    return found + [(i, m.group(0), line.strip()) for i, line in enumerate(text.splitlines(), 1) for m in FORBIDDEN.finditer(line)]


def test_pattern_matches_what_it_should():
    names = ['yoran_raw' + '.memmap', 'cpg_pos' + '_v2' + '.memmap', 'ssl' + '_58_autoencoder_grid', 'da' + '1.zarr',
             'ssl_62_da' + '1_d128_L4', 'scripts/ft' + '_eval.py', 'best' + '_ckpt.pt', 'finetune' + '_stable_joint_cpgv3']
    assert all(FORBIDDEN.search(n) for n in names)
    kept = ['yoran_raw_v3.memmap', 'yoran_v3.zarr', 'cpg_pos_v3.memmap', 'da1_subset_10k.bam', 'ssl_64_autoencoder_indexed',
            'size_d768_L8', 'cpg_finetune', 'm6a_frozen', 'cpg_scratch_search', 'ft_collect', 'ft_results.parquet',
            'ckpt_selected.pt', 'zarr_to_methyl_memmap_v3', '3fda' + '1b9']    # the last: a hash, not the library
    assert not any(FORBIDDEN.search(n) for n in kept)


def test_no_legacy_reference_in_the_tracked_tree():
    files = tracked_files()
    assert len(files) > 50, 'git ls-files returned too few files to be the tree'
    found = [f'{path}:{line}: {name}    {text[:120]}' for path in files for line, name, text in hits(path)]
    assert not found, f'{len(found)} forbidden names in the live tree:\n' + '\n'.join(found)
