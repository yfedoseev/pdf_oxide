"""The workflow trigger policy catches an ungated binding job and an uncovered one.

python3 -m unittest scripts/test_check_workflow_triggers.py
"""

import copy
import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_workflow_triggers", HERE / "check_workflow_triggers.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def jobs(name):
    return yaml.safe_load((check.WORKFLOWS / name).read_text())["jobs"]


class TriggerPolicy(unittest.TestCase):
    def test_the_workflows_hold(self):
        for name in check.AGGREGATES:
            self.assertEqual(check.aggregate_problems(name, jobs(name)), [])
        self.assertEqual(check.ungated_binding_jobs(jobs("bindings.yml")), [])

    def test_a_job_the_aggregate_does_not_wait_for_is_named(self):
        for name in check.AGGREGATES:
            changed = jobs(name)
            changed["added"] = {}
            self.assertEqual(len(check.aggregate_problems(name, changed)), 1, name)

    def test_a_binding_job_without_its_gate_is_named(self):
        whole = jobs("bindings.yml")
        gated = {n for n in whole if n.partition("-attempt-")[0] not in check.SHARED_JOBS}
        for name in gated:
            for key, value in (("if", "${{ !cancelled() }}"), ("needs", ["native-lib"])):
                changed = copy.deepcopy(whole)
                changed[name][key] = value
                self.assertEqual(len(check.ungated_binding_jobs(changed)), 1, name)

    def test_a_ci_job_for_a_binding_tested_elsewhere_is_named(self):
        changed = jobs("ci.yml")
        self.assertEqual(check.duplicate_binding_jobs(changed, jobs("bindings.yml")), [])
        changed["python-examples"] = {}
        self.assertEqual(len(check.duplicate_binding_jobs(changed, jobs("bindings.yml"))), 1)

    def test_a_shared_job_that_tests_an_unchanged_binding_is_named(self):
        for name in ("mac-native", "linux-native", "linux-jvm", "windows"):
            changed = jobs("bindings.yml")
            tested = [s for s in changed[name]["steps"] if "/test-" in s.get("uses", "")]
            tested[0]["if"] = "${{ !cancelled() }}"
            # Its later attempts have the same steps.
            times = sum(n.partition("-attempt-")[0] == name for n in changed)
            self.assertEqual(len(check.ungated_binding_jobs(changed)), times, name)

    def test_macos_jobs_beyond_the_machines_are_named(self):
        mac = {"runs-on": "macos-latest"}
        five = {f"m{i}": mac for i in range(5)}
        self.assertEqual(check.macos_problems({"a": five}), [])
        # The limit is the account's: two workflows share it.
        self.assertEqual(len(check.macos_problems({"a": five, "b": {"one": mac}})), 1)
        cells = {
            "runs-on": "${{ matrix.os }}",
            "strategy": {"matrix": {"os": ["ubuntu-latest", "macos-15"], "v": [1, 2, 3]}},
        }
        self.assertEqual(len(check.macos_problems({"a": {"x": cells, "y": cells}})), 1)

    def test_a_macos_job_hands_its_machine_to_one(self):
        five = {f"m{i}": {"runs-on": "macos-latest"} for i in range(5)}
        after = {"runs-on": "macos-latest", "needs": ["m0"]}
        chain = {**five, "next": after, "last": {**after, "needs": ["m0", "next"]}}
        self.assertEqual(check.macos_problems({"a": chain}), [])
        self.assertEqual(len(check.macos_problems({"a": {**five, "p": after, "q": after}})), 1)

    def test_a_macos_job_is_asked_for_again_as_it_was(self):
        for file in ("ci.yml", "bindings.yml"):
            whole = jobs(file)
            self.assertEqual(check.attempt_problems(file, whole), [])
            for name in [n for n in whole if "-attempt-" in n]:
                for key in ("if", "needs", "steps", "outputs"):
                    changed = copy.deepcopy(whole)
                    changed[name][key] = []
                    self.assertTrue(check.attempt_problems(file, changed), (name, key))

    def test_the_last_attempt_decides_the_aggregate(self):
        for file, aggregate in (("ci.yml", "ci-success"), ("bindings.yml", "bindings-success")):
            script = jobs(file)[aggregate]["steps"][0]["run"]
            for results, passes in (
                (("success", "skipped", "skipped"), True),
                (("skipped", "skipped", "skipped"), True),
                (("cancelled", "success", "skipped"), True),
                (("cancelled", "cancelled", "success"), True),
                (("cancelled", "cancelled", "cancelled"), False),
                (("cancelled", "failure", "skipped"), False),
                (("cancelled", "skipped", "skipped"), False),
                (("failure", "skipped", "skipped"), False),
                (("abandoned", "abandoned", "abandoned"), False),
            ):
                names = ("mac", "mac-attempt-2", "mac-attempt-3")
                given = {n: {"result": r} for n, r in zip(names, results, strict=True)}
                done = subprocess.run(
                    ["bash", "-c", script],
                    env={**os.environ, "NEEDS": json.dumps(given)},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.assertEqual(done.returncode == 0, passes, (file, results))

    def test_a_job_of_an_unlisted_binding_is_named(self):
        changed = jobs("bindings.yml")
        changed["cobol-test"] = {}
        self.assertEqual(len(check.ungated_binding_jobs(changed)), 1)


if __name__ == "__main__":
    unittest.main()
