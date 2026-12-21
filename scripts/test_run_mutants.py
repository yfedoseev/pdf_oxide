"""run_mutants.py: a run that tested mutants passes, one that did not fails."""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mutants


# Stands in for `cargo mutants`, as fake.json says: lists `mutants` mutants, or
# reports `tested` of them tested, waits `wait` seconds and exits with `code`.
FAKE = """
import json, pathlib, sys, time
fake = json.loads(pathlib.Path("fake.json").read_text())
if "--list" in sys.argv:
    print("m\\n" * fake.get("mutants", 90), end="")
    sys.exit()
pathlib.Path("ran").write_text(" ".join(sys.argv))
if "tested" in fake:
    pathlib.Path("mutants.out").mkdir()
    report = json.dumps({"total_mutants": fake["tested"]})
    pathlib.Path("mutants.out/outcomes.json").write_text(report)
try:
    time.sleep(fake.get("wait", 0))
except KeyboardInterrupt:
    sys.exit(1)
sys.exit(fake.get("code", 0))
"""


class RunMutants(unittest.TestCase):
    def run_with(self, *args, **fake):
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            Path("fake.py").write_text(FAKE)
            Path("fake.json").write_text(json.dumps(fake))
            out = io.StringIO()
            env = {"GITHUB_STEP_SUMMARY": ""}
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
                code = run_mutants.main(
                    ["--sample", "30", "--minutes", "0.03", *args],
                    (sys.executable, "fake.py"),
                )
            ran = Path("ran")
            return code, out.getvalue(), ran.read_text() if ran.exists() else ""

    def test_missed_and_timed_out_mutants_are_a_measurement(self):
        for exit_code in (0, 2, 3):
            self.assertEqual(self.run_with(code=exit_code, tested=30)[0], 0, exit_code)

    def test_a_failure_of_the_tool_fails(self):
        self.assertEqual(self.run_with(code=4, tested=0)[0], 4)
        self.assertEqual(self.run_with(code=137, tested=12)[0], 137)

    def test_a_run_stopped_at_the_limit_counts_what_it_tested(self):
        code, said, _ = self.run_with(wait=60, tested=12)
        self.assertEqual(code, 0)
        self.assertIn("12 mutants tested", said)

    def test_a_run_stopped_before_any_mutant_fails(self):
        self.assertEqual(self.run_with(wait=60)[0], 1)
        self.assertEqual(self.run_with(wait=60, tested=0)[0], 1)

    def test_a_run_that_ends_without_a_mutant_fails(self):
        self.assertEqual(self.run_with()[0], 1)

    def test_a_run_that_ignores_the_interrupt_is_killed(self):
        start = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_mutants.run_for(
                ["sh", "-c", "trap '' INT; sleep 60"], seconds=0.5, grace=0.5
            )
        self.assertIsNone(code)
        self.assertLess(time.monotonic() - start, 10)

    def test_the_sample_is_even_and_a_diff_without_mutants_passes(self):
        self.assertIn("--shard 0/3 --sharding round-robin", self.run_with(tested=30)[2])
        code, _, ran = self.run_with(mutants=0)
        self.assertEqual((code, ran), (0, ""))

    def test_the_arguments_reach_the_tool(self):
        ran = self.run_with("--rotate", "--", "--in-diff", "pr.diff", tested=30)[2]
        self.assertIn("--in-diff pr.diff", ran)
        self.assertRegex(ran, r"--shard [0-2]/3")


if __name__ == "__main__":
    unittest.main()
