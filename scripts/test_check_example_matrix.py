"""The example matrix asks for the expected output where each example runs.

python3 -m unittest scripts/test_check_example_matrix.py
"""

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_example_matrix", HERE / "check_example_matrix.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

SHARED = '. "$GITHUB_WORKSPACE/scripts/check_example_output.sh"\n'
MARK = r"(?<![\w-])01-extract-text(?![\w-])"


class Asserted(unittest.TestCase):
    def test_a_check_call_naming_the_expected_text_asserts(self):
        body = SHARED + 'check 01 "Hello World" -- go_ex 01-extract-text "$TEXT"\n'
        self.assertTrue(gate.asserted(body, MARK, ["Hello World"]))

    def test_a_check_call_with_other_text_does_not(self):
        body = SHARED + 'check 01 "Pages:" -- go_ex 01-extract-text "$TEXT"\n'
        self.assertFalse(gate.asserted(body, MARK, ["Hello World"]))

    def test_a_non_empty_output_check_does_not(self):
        body = (
            'fail() { echo "ASSERT FAILED: $1"; exit 1; }\n'
            'run() { out="$("$@" 2>&1)"; [ -n "$out" ] || fail empty; }\n'
            'run go_ex 01-extract-text "$PDF"\n'
        )
        self.assertFalse(gate.asserted(body, MARK, ["Hello World"]))

    def test_a_grep_after_the_run_naming_the_text_asserts(self):
        body = (
            'OUT="$(mix run examples/01-extract-text)"\n'
            'echo "$OUT" | grep -q "Hello World" || exit 1\n'
        )
        self.assertTrue(gate.asserted(body, MARK, ["Hello World"]))

    def test_a_helper_defined_but_not_called_on_the_line_does_not(self):
        body = SHARED + 'go_ex 01-extract-text "$TEXT"  # prints Hello World\n'
        self.assertFalse(gate.asserted(body, MARK, ["Hello World"]))


class Retracted(unittest.TestCase):
    def test_a_reasoned_retraction_passes_the_ratchet(self):
        base = {
            "operations": {"ocr": ""},
            "bindings": {"py": {"examples": [{"path": "x", "ops": ["ocr"]}], "missing": {}}},
        }
        now = {
            "operations": {"ocr": ""},
            "bindings": {
                "py": {
                    "examples": [],
                    "missing": {"ocr": "none"},
                    "retracted": {"ocr": "the example recognised no text"},
                }
            },
        }
        self.assertEqual(gate.ratchet(base, now), [])


if __name__ == "__main__":
    unittest.main()
