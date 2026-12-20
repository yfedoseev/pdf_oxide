"""The release-preflight checks, on synthetic input.

python3 -m unittest scripts/test_check_release_preflight.py
"""

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_release_preflight", HERE / "check_release_preflight.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

WORKFLOW = """\
name: r
jobs:
  build:
    steps: []
  publish:
    steps: []
  release-guard:
    needs:
      - build
{more}
    steps: []
"""


class Preflight(unittest.TestCase):
    def test_a_crate_listing_without_the_texts_is_reported(self):
        self.assertEqual(gate.missing_licenses("README.md\nsrc/lib.rs\n"), list(gate.LICENSE_FILES))

    def test_a_crate_listing_with_the_texts_passes(self):
        self.assertEqual(gate.missing_licenses("LICENSE-MIT\nLICENSE-APACHE\nsrc/lib.rs\n"), [])

    def test_a_job_the_guard_ignores_is_reported(self):
        self.assertEqual(gate.jobs_unguarded(WORKFLOW.format(more=""))[0], ["publish"])

    def test_a_guard_that_waits_on_every_job_passes(self):
        self.assertEqual(gate.jobs_unguarded(WORKFLOW.format(more="      - publish")), ([], []))

    def test_a_guard_waiting_on_a_missing_job_is_reported(self):
        text = WORKFLOW.format(more="      - publish\n      - ghost")
        self.assertEqual(gate.jobs_unguarded(text)[1], ["ghost"])


if __name__ == "__main__":
    unittest.main()
