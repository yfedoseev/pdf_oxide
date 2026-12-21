"""The release-preflight checks, on synthetic input.

python3 -m unittest scripts/test_check_release_preflight.py
"""

import importlib.util
import tempfile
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

    def test_a_build_script_missing_from_the_package_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "build.rs").write_text("fn main() {}")
            self.assertEqual(gate.missing_sources("src/lib.rs\n", Path(d)), ["build.rs"])
            self.assertEqual(gate.missing_sources("build.rs\nsrc/lib.rs\n", Path(d)), [])

    def test_a_crate_without_a_build_script_needs_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(gate.missing_sources("src/lib.rs\n", Path(d)), [])

    def test_a_crate_listing_with_the_texts_passes(self):
        self.assertEqual(gate.missing_licenses("LICENSE-MIT\nLICENSE-APACHE\nsrc/lib.rs\n"), [])

    def test_a_job_the_guard_ignores_is_reported(self):
        self.assertEqual(gate.jobs_unguarded(WORKFLOW.format(more=""))[0], ["publish"])

    def test_a_guard_that_waits_on_every_job_passes(self):
        self.assertEqual(gate.jobs_unguarded(WORKFLOW.format(more="      - publish")), ([], []))

    def test_a_guard_waiting_on_a_missing_job_is_reported(self):
        text = WORKFLOW.format(more="      - publish\n      - ghost")
        self.assertEqual(gate.jobs_unguarded(text)[1], ["ghost"])

    def test_a_placeholder_no_step_fills_is_reported(self):
        workflow = "s/{{VERSION}}/1/g"
        self.assertEqual(gate.unfilled("v{{VERSION}} {{SHA256_X}}", workflow), ["SHA256_X"])

    def test_filled_placeholders_pass(self):
        self.assertEqual(gate.unfilled("v{{VERSION}}", "-e s/{{VERSION}}/1/g"), [])

    def test_platform_keys_are_read_from_the_packaging_step(self):
        text = (
            "x) php_key=linux-x86_64 ;;\n y) php_key=darwin-arm64 ;;\n z) php_key=linux-x86_64 ;;"
        )
        self.assertEqual(gate.php_keys(text), ["darwin-arm64", "linux-x86_64"])

    def test_the_manifest_requires_the_platforms_the_release_packages(self):
        self.assertEqual(
            gate.php_keys(Path(".github/workflows/release.yml").read_text()),
            gate.manifest_platforms(),
        )


if __name__ == "__main__":
    unittest.main()
