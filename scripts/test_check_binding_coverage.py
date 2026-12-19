"""The coverage gate ties each flag's report to the step that writes it.

python3 -m unittest scripts/test_check_binding_coverage.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gate = load("check_binding_coverage")
report = load("check_coverage_report")

WORKFLOW = """
jobs:
  node:
    steps:
      - name: Node tests with coverage
        working-directory: js
        run: node --test --test-reporter=lcov --test-reporter-destination=lcov.info x.mjs
      - name: Rust coverage
        run: cargo llvm-cov --lcov --output-path lcov.info
      - name: Check the Rust report
        run: python3 scripts/check_coverage_report.py lcov.info
"""


class Writers(unittest.TestCase):
    def test_a_report_in_another_directory_is_not_the_flags_report(self):
        steps = gate.steps(
            WORKFLOW.replace("cargo llvm-cov --lcov --output-path lcov.info", "true")
        )
        self.assertEqual(gate.writers(steps, "lcov.info"), [])
        self.assertEqual(len(gate.writers(steps, "js/lcov.info")), 1)

    def test_the_step_that_writes_the_path_counts(self):
        steps = gate.steps(WORKFLOW)
        self.assertEqual(len(gate.writers(steps, "lcov.info")), 1)

    def test_the_report_check_is_found_and_is_not_a_writer(self):
        steps = gate.steps(WORKFLOW)
        self.assertEqual(len(gate.report_checks(steps, "lcov.info")), 1)
        self.assertEqual(gate.report_checks(steps, "js/lcov.info"), [])


class Report(unittest.TestCase):
    def run_on(self, text, *prefix):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r"
            path.write_text(text, encoding="utf-8")
            return report.main([str(path), *prefix])

    def test_a_missing_report_fails(self):
        self.assertEqual(report.main(["/nonexistent/coverage.xml"]), 1)

    def test_an_lcov_report_without_lines_fails(self):
        self.assertEqual(self.run_on("TN:\n"), 1)
        self.assertEqual(self.run_on("TN:\nSF:js/src/a.ts\nLF:0\nLH:0\nend_of_record\n"), 1)

    def test_an_lcov_report_with_lines_passes(self):
        self.assertEqual(self.run_on("SF:js/src/a.ts\nLF:3\nLH:1\nend_of_record\n"), 0)

    def test_a_cobertura_report_without_classes_fails(self):
        xml = '<coverage line-rate="0"><sources/><packages/></coverage>'
        self.assertEqual(self.run_on(xml), 1)

    def test_a_report_naming_another_components_files_fails_its_prefix(self):
        lcov = "SF:src/lib.rs\nLF:3\nLH:1\nend_of_record\n"
        self.assertEqual(self.run_on(lcov, "js/src/"), 1)

    def test_a_go_profile_with_blocks_passes(self):
        profile = "mode: atomic\ngithub.com/x/go/a.go:1.1,2.2 1 1\n"
        self.assertEqual(self.run_on(profile), 0)


if __name__ == "__main__":
    unittest.main()
