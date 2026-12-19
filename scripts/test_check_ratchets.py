"""The example matrix and the coverage declaration only shrink their gaps.

python3 -m unittest scripts/test_check_ratchets.py
"""

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


matrix = load("check_example_matrix")
coverage = load("check_binding_coverage")

OPS = {"open": "", "search": ""}


def row(examples, missing):
    return {
        "workflow": "x.yml",
        "examples": [{"path": p, "step": "s", "ops": ops} for p, ops in examples],
        "missing": missing,
    }


class ExampleMatrix(unittest.TestCase):
    BASE = {
        "operations": OPS,
        "bindings": {"go": row([("examples/go/01", ["open", "search"])], {})},
    }

    def test_an_example_replaced_by_a_missing_entry_fails(self):
        now = {
            "operations": OPS,
            "bindings": {"go": row([("examples/go/01", ["open"])], {"search": "No example yet."})},
        }
        failures = matrix.ratchet(self.BASE, now)
        self.assertTrue(any("go" in f and "search" in f for f in failures), failures)

    def test_a_dropped_operation_fails(self):
        now = {
            "operations": {"open": ""},
            "bindings": {"go": row([("examples/go/01", ["open"])], {})},
        }
        self.assertTrue(matrix.ratchet(self.BASE, now))

    def test_filling_a_gap_passes(self):
        base = {
            "operations": OPS,
            "bindings": {"go": row([("examples/go/01", ["open"])], {"search": "No example yet."})},
        }
        self.assertEqual(matrix.ratchet(base, self.BASE), [])


class Coverage(unittest.TestCase):
    BASE = {
        "measured": {"go": {"workflow": "ci.yml", "report": "go/coverage.out"}},
        "not_measured": {"dart": "reason"},
    }

    def test_a_measured_binding_declared_unmeasured_fails(self):
        now = {"measured": {}, "not_measured": {"dart": "reason", "go": "too slow"}}
        failures = coverage.ratchet(self.BASE, now)
        self.assertTrue(any("go" in f for f in failures), failures)

    def test_measuring_one_more_passes(self):
        now = {
            "measured": {
                "go": {"workflow": "ci.yml", "report": "go/coverage.out"},
                "dart": {"workflow": "dart.yml", "report": "dart/lcov.info"},
            },
            "not_measured": {},
        }
        self.assertEqual(coverage.ratchet(self.BASE, now), [])


if __name__ == "__main__":
    unittest.main()
