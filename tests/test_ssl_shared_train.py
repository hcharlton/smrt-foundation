"""
Static analysis tests for the live SSL harness
(scripts/experiments/ssl_64_autoencoder_indexed/_shared_train.py).

The linear probe must run on ALL ranks: gating it behind is_main_process
desynchronizes RNG state across ranks and hangs NCCL at the next collective
(see docs/negative_results.md and the ssl_21-era incident these checks were
written for). A wait_for_everyone() barrier must follow the probe before
training resumes. Ported 2026-08-25 from tests/test_ssl_21_train.py, which
asserted the same invariants on the (now archived, frozen) ssl_21 script.
"""

import ast
import os

import pytest


TRAIN_SCRIPT = os.path.join(
    os.path.dirname(__file__), '..', 'scripts', 'experiments',
    'ssl_64_autoencoder_indexed', '_shared_train.py'
)

PROBE_NAME = 'linear_probe_eval'


@pytest.fixture(scope="module")
def train_source():
    with open(TRAIN_SCRIPT) as f:
        return f.read()


@pytest.fixture(scope="module")
def train_tree(train_source):
    return ast.parse(train_source)


def _probe_calls(tree):
    """All Call nodes invoking the probe (excluding its own def)."""
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, 'id', None) or getattr(func, 'attr', None)
            if name == PROBE_NAME:
                calls.append(node)
    return calls


def _parent_map(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


class TestLinearProbeNotRankGated:
    """Every probe call site must be reachable by all ranks."""

    def test_probe_calls_exist(self, train_tree):
        assert _probe_calls(train_tree), (
            f"No {PROBE_NAME} call found in {TRAIN_SCRIPT}; if the probe was "
            f"renamed, update PROBE_NAME so these invariants keep guarding it."
        )

    def test_no_probe_call_inside_is_main_process_guard(self, train_tree):
        parents = _parent_map(train_tree)
        for call in _probe_calls(train_tree):
            node = call
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.If) and 'is_main_process' in ast.unparse(node.test):
                    pytest.fail(
                        f"{PROBE_NAME} call at line {call.lineno} is inside an "
                        f"is_main_process guard (if at line {node.lineno}). "
                        f"Running the probe on one rank desynchronizes RNG "
                        f"state and hangs NCCL at the next collective."
                    )


class TestBarrierAfterProbe:
    """wait_for_everyone() must fall between each probe and the next
    model.train() so all ranks resynchronize before training resumes."""

    def test_wait_for_everyone_after_each_probe(self, train_source):
        lines = train_source.splitlines()
        probe_lines = [
            i for i, line in enumerate(lines)
            if f'{PROBE_NAME}(' in line
            and not line.lstrip().startswith('#')
            and not line.lstrip().startswith('def ')
        ]
        assert probe_lines, f"{PROBE_NAME} call not found"

        for probe_idx in probe_lines:
            train_idx = next(
                (i for i in range(probe_idx + 1, len(lines))
                 if 'model.train()' in lines[i]), None)
            assert train_idx is not None, (
                f"No model.train() after the probe at line {probe_idx + 1}"
            )
            barrier = any('wait_for_everyone' in lines[i]
                          for i in range(probe_idx + 1, train_idx))
            assert barrier, (
                f"No wait_for_everyone() between {PROBE_NAME} (line "
                f"{probe_idx + 1}) and model.train() (line {train_idx + 1}). "
                f"A barrier is needed to resynchronize ranks."
            )
