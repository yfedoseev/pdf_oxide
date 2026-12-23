"""The workflow trigger policy catches an ungated binding job and an uncovered one.

python3 -m unittest scripts/test_check_workflow_triggers.py
"""

import copy
import importlib.util
import json
import os
import re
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
    def test_a_job_must_ask_for_the_success_of_what_it_packs(self):
        for condition, wrong in (
            ("${{ !cancelled() && !contains(needs.*.result, 'cancelled') }}", True),
            ("${{ always() && needs.build.result != 'failure' }}", True),
            ("${{ !cancelled() && needs.build.result == 'success' }}", False),
            ("${{ always() && contains(needs.*.result, 'failure') }}", False),
            ("${{ !contains(needs.build.outputs.version, '-') }}", False),
            ("${{ needs.build.result != 'failure' }}", False),
        ):
            with self.subTest(condition):
                found = check.unnamed_failures("a.yml", {"pack": {"if": condition}})
                self.assertEqual(bool(found), wrong)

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
            times = sum(
                n.partition("-attempt-")[0] == name and not n.endswith("-passed") for n in changed
            )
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
                for key in ("if", "needs", "steps", "outputs", "name"):
                    if key == "name" and name.endswith("-passed"):
                        continue
                    changed = copy.deepcopy(whole)
                    changed[name][key] = []
                    self.assertTrue(check.attempt_problems(file, changed), (name, key))

    def test_a_job_that_cannot_tell_whether_it_passed_is_named(self):
        def without(job, *path):
            for key in path[:-1]:
                job = job[key]
            del job[path[-1]]

        for file in ("ci.yml", "bindings.yml"):
            whole = jobs(file)
            for asks in [n for n in whole if n.endswith("-attempt-1-passed")]:
                for name, *path in (
                    (asks, "steps", -1, "env", "SINCE"),
                    (asks, "steps", -1, "env", "GH_TOKEN"),
                    (asks, "permissions", "actions"),
                    ("changes", "outputs", "run_attempt"),
                ):
                    changed = copy.deepcopy(whole)
                    without(changed[name], *path)
                    self.assertTrue(check.attempt_problems(file, changed), (asks, path))
                for key, value in (
                    ("if", whole[asks]["if"].replace("!cancelled() && ", "")),
                    ("outputs", {"passed": "true"}),
                ):
                    changed = copy.deepcopy(whole)
                    changed[asks][key] = value
                    self.assertTrue(check.attempt_problems(file, changed), (asks, key))

    def test_a_run_started_again_asks_for_no_machine_when_the_job_has_passed(self):
        """Walks the conditions of the jobs as GitHub does, attempt by attempt."""
        for file in ("ci.yml", "bindings.yml"):
            whole = jobs(file)
            for name in [n for n in whole if f"{n}-attempt-1-passed" in whole]:
                # GitHub had no machine at first; the third attempt got one.
                ran = self.walk(whole, name, run_attempt=1, passed=False, machines={3})
                self.assertEqual(ran, ["cancelled", None, "cancelled", "ran"] + [None] * 7)
                # The tenth is the last.
                ran = self.walk(whole, name, run_attempt=1, passed=False, machines={10})
                self.assertEqual(ran, ["cancelled", None] + ["cancelled"] * 8 + ["ran"])
                # Started again, with that attempt passed: no machine is asked for.
                ran = self.walk(whole, name, run_attempt=2, passed=True, machines={1, 2})
                self.assertEqual(ran, [None, "asked"] + [None] * 9)
                # Started again, with none passed: the second attempt runs.
                ran = self.walk(whole, name, run_attempt=2, passed=False, machines={1, 2})
                self.assertEqual(ran, [None, "asked", "ran"] + [None] * 8)

    def walk(self, whole, name, run_attempt, passed, machines):
        """What becomes of a macOS job, the job that asks, and its later attempts."""
        outputs, became = {}, []
        for number, job in enumerate(
            [name, f"{name}-attempt-1-passed"] + [f"{name}-attempt-{n}" for n in check.ATTEMPTS]
        ):
            asks = job.endswith("-passed")
            number = max(number, 1)
            condition = whole[job]["if"].removeprefix("${{").removesuffix("}}")
            condition = re.sub(r"needs\.changes\.outputs\.\w+", "'true'", condition)
            for said, value in (
                ("!cancelled()", "True"),
                ("needs.changes.result", "'success'"),
                ("github.triggering_actor", "'someone'"),
                ("github.run_attempt", str(run_attempt)),
                ("&&", "and"),
                ("||", "or"),
            ):
                condition = condition.replace(said, value)
            condition = re.sub(
                r"needs\.([\w-]+)\.outputs\.(started|passed)",
                lambda m: repr(outputs.get(m[1], "")),
                condition,
            )
            if not eval(condition):  # the workflow's own text, with its names filled in
                became.append(None)
            elif asks:
                outputs[job] = str(passed).lower()
                became.append("asked")
            elif number in machines:
                outputs[job] = "true"
                became.append("ran")
            else:
                became.append("cancelled")
        return became

    def test_the_last_attempt_decides_the_aggregate(self):
        for file, aggregate in (("ci.yml", "ci-success"), ("bindings.yml", "bindings-success")):
            script = jobs(file)[aggregate]["steps"][-1]["run"]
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
            # The tenth attempt comes after the ninth, not after the first.
            for tenth, passes in (("success", True), ("failure", False)):
                given = {f"mac-attempt-{n}": {"result": "cancelled"} for n in range(2, 10)}
                given |= {"mac": {"result": "cancelled"}, "mac-attempt-10": {"result": tenth}}
                done = subprocess.run(
                    ["bash", "-c", script],
                    env={**os.environ, "NEEDS": json.dumps(given)},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.assertEqual(done.returncode == 0, passes, (file, tenth))
            # The job that asks whether one passed earlier hides no failure, and
            # counts for them only when it says so.
            for first, asks, says, again, passes in (
                ("skipped", "success", "true", "skipped", True),
                ("skipped", "success", "false", "success", True),
                ("skipped", "cancelled", "", "success", True),
                ("skipped", "skipped", "", "skipped", True),
                ("skipped", "success", "false", "skipped", False),
                ("skipped", "failure", "", "skipped", False),
                ("skipped", "success", "false", "failure", False),
                ("failure", "success", "false", "skipped", False),
                ("cancelled", "success", "false", "skipped", False),
            ):
                given = {
                    "mac": {"result": first},
                    "mac-attempt-1-passed": {"result": asks, "outputs": {"passed": says}},
                    "mac-attempt-2": {"result": again},
                }
                done = subprocess.run(
                    ["bash", "-c", script],
                    env={**os.environ, "NEEDS": json.dumps(given)},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.assertEqual(done.returncode == 0, passes, (file, first, asks, again))

    def test_a_job_of_an_unlisted_binding_is_named(self):
        changed = jobs("bindings.yml")
        changed["cobol-test"] = {}
        self.assertEqual(len(check.ungated_binding_jobs(changed)), 1)


if __name__ == "__main__":
    unittest.main()
