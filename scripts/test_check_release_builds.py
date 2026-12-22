"""The release-build check, on synthetic workflows.

python3 -m unittest scripts/test_check_release_builds.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_release_builds", HERE / "check_release_builds.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

DECLARED = {"pdf_oxide": {"ocr-ort", "rendering"}, "pdf_oxide_jni": {"rendering"}}

RELEASE = """\
on: {push: {tags: ['v*']}}
jobs:
  jni:
    runs-on: ubuntu-latest
    steps:
      - run: |
          cargo build --release -p pdf_oxide_jni \\
            --features ocr-ort,rendering
"""

PR = """\
on: {pull_request: {}}
jobs:
  jni:
    runs-on: ubuntu-latest
    steps:
      - run: cargo build -p pdf_oxide_jni --features rendering
"""


def run(release, pr):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "release.yml").write_text(release)
        (Path(d) / "ci.yml").write_text(pr)
        return gate.check(DECLARED, Path(d))


class ReleaseBuilds(unittest.TestCase):
    def test_a_release_feature_the_crate_does_not_declare_fails(self):
        problems, _ = run(RELEASE, PR)
        self.assertTrue(any("declares no feature `ocr-ort`" in p for p in problems), problems)

    def test_a_release_feature_no_pull_request_builds_fails(self):
        release = RELEASE.replace("ocr-ort,rendering", "rendering")
        pr = PR.replace("--features rendering", "--features rendering").replace(
            "pdf_oxide_jni", "pdf_oxide"
        )
        problems, _ = run(release, pr)
        self.assertTrue(any("no pull-request job builds it with" in p for p in problems), problems)

    def test_a_release_build_a_pull_request_also_builds_passes(self):
        release = RELEASE.replace("ocr-ort,rendering", "rendering")
        problems, _ = run(release, PR)
        self.assertEqual(problems, [])

    def test_a_workflow_a_pull_request_calls_counts_as_built_on_it(self):
        called = PR.replace("{pull_request: {}}", "{workflow_call: {}}")
        caller = "on: {pull_request: {}}\njobs:\n  a:\n    uses: ./.github/workflows/packages.yml\n"
        for trigger, problems in ((caller, 0), (caller.replace("pull_request", "schedule"), 1)):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "release.yml").write_text(RELEASE.replace("ocr-ort,", ""))
                (Path(d) / "packages.yml").write_text(called)
                (Path(d) / "ci.yml").write_text(trigger)
                self.assertEqual(len(gate.check(DECLARED, Path(d))[0]), problems)

    def test_features_built_at_run_time_are_reported_not_checked(self):
        release = RELEASE.replace("ocr-ort,rendering", '"$FEATURES"')
        problems, skipped = run(release, PR)
        self.assertEqual(problems, [])
        self.assertEqual(len(skipped), 1)

    def test_features_named_by_an_env_variable_are_checked(self):
        release = RELEASE.replace("ocr-ort,rendering", '"$FEATURES"').replace(
            "    steps:", "    env:\n      FEATURES: ocr-ort,rendering\n    steps:"
        )
        problems, skipped = run(release, PR)
        self.assertEqual(skipped, [])
        self.assertTrue(any("declares no feature `ocr-ort`" in p for p in problems), problems)

    def test_a_backslash_continuation_is_one_command(self):
        lines = list(gate.logical_lines("cargo build \\\n  --features a,b\nnext"))
        self.assertEqual(lines[0][0], 1)
        self.assertIn("--features a,b", lines[0][1])
        self.assertEqual(lines[1][1], "next")


if __name__ == "__main__":
    unittest.main()
