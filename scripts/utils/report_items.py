"""The manuscript report registry: one entry per figure or table under report/,
naming the script, the files it reads and the files it writes (repo-relative).

Empty since 2026-11-19: the figures and tables of the earlier protocol left the
tree with their scripts, and the report scripts of the 2n protocol are written
fresh against the collected run tables (data/02_analysis/ft_results.parquet and
its three siblings). Each then gets one entry here,

    '<item>': {'script': 'report/<folder>/plot.py', 'inputs': [...], 'outputs': [...]},

and workflow.py registers one target per entry plus the `report` manifest target.

Torch-free and gwf-free so three consumers share one definition: workflow.py,
scripts/report_manifest.py (MANIFEST.json and --check) and
tests/test_report_registry.py.
"""

REPORT_ITEMS = {}

MANIFEST = 'report/MANIFEST.json'


def all_outputs():
    """Every renderer output, in registry order: the `report` target's inputs."""
    return [o for item in REPORT_ITEMS.values() for o in item['outputs']]
