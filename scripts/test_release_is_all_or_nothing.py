"""A release publishes nothing until everything is built, then everything at
once, and no registry waits for another."""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


WORKFLOWS = Path(__file__).resolve().parent.parent / ".github/workflows"
WORKFLOW = yaml.safe_load((WORKFLOWS / "release.yml").read_text())
JOBS = WORKFLOW["jobs"]
GATE = "ready-to-publish"
# Reports on the others, whatever became of them.
GUARD = "release-guard"
# Asks Packagist for what the split has pushed.
FOLLOWS = {"verify-packagist": "publish-php-split"}


def needs(name):
    listed = JOBS[name].get("needs") or []
    return {listed} if isinstance(listed, str) else set(listed)


def steps(name):
    return JOBS[name]["steps"]


def upstream(name):
    found = set()
    for job in needs(name):
        found |= {job} | upstream(job)
    return found


AFTER = {name for name in JOBS if GATE in upstream(name)} - {GUARD}
BEFORE = set(JOBS) - AFTER - {GATE, GUARD}


class AllOrNothing(unittest.TestCase):
    def test_the_gate_waits_for_every_other_job(self):
        self.assertEqual(needs(GATE), BEFORE)

    def test_the_gate_asks_every_job_for_its_success(self):
        condition = " ".join(JOBS[GATE]["if"].split())
        # Skipped for a prerelease, and then only.
        skipped = {"verify-go-install", "package-cocoapods"}
        for name in BEFORE - skipped:
            self.assertIn(f"&& needs.{name}.result == 'success'", condition)
        for name in skipped:
            self.assertIn(
                f"&& (needs.{name}.result == 'success' "
                "|| contains(needs.validate.outputs.version, '-'))",
                condition,
            )
        self.assertIn("github.event_name != 'pull_request'", condition)

    def test_nothing_before_the_gate_can_publish(self):
        for name in BEFORE:
            job = JOBS[name]
            with self.subTest(name):
                self.assertNotIn("environment", job)
                self.assertNotIn("secrets.", json.dumps(job))
                self.assertNotIn("write", str(job.get("permissions", "")))

    def test_only_the_release_itself_stands_before_a_registry(self):
        registries = AFTER - {"create-release"}
        self.assertGreater(len(registries), 15)
        for name in registries:
            before = (upstream(name) & AFTER) - {FOLLOWS.get(name)}
            self.assertEqual(before, {"create-release"}, name)

    def test_a_run_by_hand_publishes_only_when_told_to(self):
        """At a tag too: the event decides, and not the branch it was started on."""
        for name in AFTER - {"create-release"} | {GATE}:
            condition = JOBS[name]["if"]
            self.assertNotIn("github.ref", condition, name)
            self.assertIn("inputs.publish", condition, name)

    def test_main_has_passed_before_anything_is_built(self):
        step = next(s for s in steps("validate") if "check_main_is_green.py" in s.get("run", ""))
        self.assertEqual(step["if"], "${{ github.event_name == 'push' || inputs.publish }}")
        self.assertEqual(JOBS["validate"]["permissions"]["actions"], "read")
        for name in BEFORE - {"validate"}:
            self.assertIn("validate", upstream(name), name)

    def test_the_release_is_the_last_thing_its_job_does(self):
        """What fails after it would keep every registry waiting, tag made."""
        listed = steps("create-release")
        made = next(n for n, s in enumerate(listed) if "action-gh-release" in s.get("uses", ""))
        for step in listed[made + 1 :]:
            self.assertIn("failure()", step["if"])
        before = [s.get("run", "") for s in listed[:made]]
        for script in ("check_release_files.py", "cargo cyclonedx", "generate_native_manifest.py"):
            self.assertTrue(any(script in run for run in before), script)

    def test_a_registry_that_has_the_version_is_skipped(self):
        for registry in ("maven", "kotlin", "scala", "clojure", "elixir"):
            listed = steps(f"publish-{registry}")
            asks = next(n for n, s in enumerate(listed) if s.get("id") == "there")
            self.assertIn("already_published.py", listed[asks]["run"])
            self.assertEqual(listed[asks + 1]["if"], "steps.there.outputs.already != 'true'")

    def test_what_a_registry_waits_for_outlives_a_late_key(self):
        for name, job in JOBS.items():
            for step in job.get("steps") or []:
                if "upload-artifact" in step.get("uses", ""):
                    self.assertGreaterEqual(step["with"]["retention-days"], 30, name)

    def test_dart_is_published_from_the_tag(self):
        started = next(
            s["run"] for s in steps("publish-dart") if s.get("run", "").startswith("gh ")
        )
        self.assertIn('gh workflow run publish-dart.yml --ref "v${RELEASE_VERSION}"', started)
        dart = yaml.safe_load((WORKFLOWS / "publish-dart.yml").read_text())
        self.assertEqual(set(dart[True]), {"workflow_dispatch"})
        self.assertEqual(
            dart["jobs"]["publish"]["if"], "${{ startsWith(github.ref, 'refs/tags/v') }}"
        )

    def test_no_other_workflow_starts_at_a_tag(self):
        for path in WORKFLOWS.glob("*.yml"):
            push = (yaml.safe_load(path.read_text())[True] or {}).get("push") or {}
            self.assertEqual("tags" in push, path.name == "release.yml", path.name)

    def test_the_fips_variant_is_part_of_the_release(self):
        self.assertEqual(JOBS["fips-packages"]["uses"], "./.github/workflows/fips-packages.yml")
        self.assertIn("needs.fips-packages.outputs.complete == 'true'", JOBS[GATE]["if"])
        for registry in ("pypi", "npm", "nuget"):
            self.assertIn("fips-packages", needs(f"publish-fips-{registry}"))

    def test_the_fips_packages_are_complete_only_when_every_job_passed(self):
        workflow = yaml.safe_load((WORKFLOWS / "fips-packages.yml").read_text())
        job = workflow["jobs"]["complete"]
        self.assertEqual(set(job["needs"]), set(workflow["jobs"]) - {"complete"})
        for changed, macos, passes in (
            ({}, "true", True),
            ({"build-fips-python": "abandoned"}, "true", False),
            ({"build-fips-npm-pack": "skipped"}, "true", False),
            ({"build-fips-macos": "skipped"}, "true", False),
            ({"build-fips-macos": "skipped"}, "false", True),
            ({"build-fips-macos": "failure"}, "false", False),
        ):
            outcome = {n: {"result": changed.get(n, "success")} for n in job["needs"]}
            with tempfile.NamedTemporaryFile() as answer:
                given = {"NEEDS": json.dumps(outcome), "MACOS": macos, "GITHUB_OUTPUT": answer.name}
                script = ["bash", "-e", "-c", job["steps"][0]["run"]]
                done = subprocess.run(script, env={**os.environ, **given}, capture_output=True)
                said = Path(answer.name).read_text()
            self.assertEqual((done.returncode == 0, "true" in said), (passes, passes), changed)

    def test_the_release_makes_the_tag_at_the_commit_it_built(self):
        step = next(
            s for s in JOBS["create-release"]["steps"] if "action-gh-release" in s.get("uses", "")
        )
        self.assertEqual(step["with"]["tag_name"], "v${{ needs.validate.outputs.version }}")
        self.assertEqual(step["with"]["target_commitish"], "${{ github.sha }}")

    def test_no_job_after_the_gate_takes_the_branch_for_the_tag(self):
        for name in AFTER:
            self.assertNotIn("github.ref_name", json.dumps(JOBS[name]), name)

    def test_the_tag_check_refuses_another_commit(self):
        step = next(
            s for s in JOBS["validate"]["steps"] if s.get("name") == "Validate tag matches version"
        )
        with tempfile.TemporaryDirectory() as scratch:
            identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]

            def git(*arguments):
                subprocess.run(
                    ["git", *identity, "-c", "commit.gpgsign=false", *arguments],
                    cwd=scratch,
                    check=True,
                    capture_output=True,
                )

            def check(tag):
                given = {"REF_NAME": tag, "STEP_VERSION": "1.2.3", "GITHUB_REF_TYPE": "branch"}
                env = {**os.environ, **given}
                script = ["bash", "-eo", "pipefail", "-c", step["run"]]
                return subprocess.run(script, cwd=scratch, env=env, capture_output=True).returncode

            git("init", "-q")
            git("remote", "add", "origin", scratch)
            git("commit", "-q", "--allow-empty", "-m", "one")
            self.assertEqual(check("v1.2.3"), 0)
            self.assertNotEqual(check("v1.2.4"), 0)
            git("tag", "-a", "-m", "t", "v1.2.3")
            self.assertEqual(check("v1.2.3"), 0)
            git("commit", "-q", "--allow-empty", "-m", "two")
            self.assertNotEqual(check("v1.2.3"), 0)

    def test_the_guard_reports_a_release_that_published_nothing(self):
        script = JOBS[GUARD]["steps"][0]["run"]
        for publishes, result, code in (
            ("true", "success", 0),
            ("true", "skipped", 1),
            ("false", "skipped", 0),
        ):
            with tempfile.NamedTemporaryFile() as summary:
                outcome = {n: {"result": "success"} for n in needs(GUARD)}
                outcome["create-release"]["result"] = result
                given = {"NEEDS": json.dumps(outcome), "PUBLISHES": publishes}
                env = {**os.environ, **given, "GITHUB_STEP_SUMMARY": summary.name}
                done = subprocess.run(["bash", "-c", script], env=env, capture_output=True)
            self.assertEqual(done.returncode, code, (publishes, result))

    def test_scala_is_released_and_not_a_snapshot(self):
        run = next(
            s["run"] for s in JOBS["publish-scala"]["steps"] if "ci-release" in s.get("run", "")
        )
        self.assertRegex(run, re.compile(r"export GITHUB_REF=\"refs/tags/v.*\n\s*sbt ci-release"))


if __name__ == "__main__":
    unittest.main()
