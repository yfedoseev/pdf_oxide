"""The release-step runner fills in and refuses what it should, and every step
of the release is run on pull requests or listed with the reason it is not, so
that a green pull request leaves nothing for the tag to find."""

import fnmatch
import importlib.util
import itertools
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))
from workflow_text import workflow_jobs  # noqa: E402


spec = importlib.util.spec_from_file_location("steps", ROOT / "scripts/run_release_steps.py")
steps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(steps)


def runs(job, wanted=(), matrix=None):
    """(status, output) of running `wanted` steps of `job` from a small workflow."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "release.yml"
        path.write_text(yaml.safe_dump({"jobs": {"job": job}}))
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('s', {str(ROOT / 'scripts/run_release_steps.py')!r})\n"
            "s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)\n"
            f"sys.exit(s.run('job', {matrix or {}!r}, {list(wanted)!r}, {str(path)!r}))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=scratch,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return done.returncode, done.stdout


def called():
    """{(job, step)} the pull-request workflows run through the runner."""
    found = set()
    release = yaml.safe_load(steps.WORKFLOW.read_text())["jobs"]
    for file in ("ci.yml", "bindings.yml"):
        for job in workflow_jobs(WORKFLOWS / file).values():
            for step in job.get("steps") or []:
                script = (step.get("run") or "").replace("\\\n", " ")
                for call in re.findall(r"(?:run_release_steps\.py|\$STEPS) +(.*)", script):
                    words = shlex.split(call, comments=True)
                    words = words[
                        : next(
                            (i for i, w in enumerate(words) if w in ("&&", "||", ";", "|")), None
                        )
                    ]
                    name, rest = words[0], []
                    if name not in release:  # a job named by the matrix: release-targets
                        continue
                    skip = False
                    for word in words[1:]:
                        if skip or word == "--matrix":
                            skip = not skip
                            continue
                        rest.append(word)
                    every = [s.get("name") for s in release[name]["steps"] if "run" in s]
                    found |= {(name, s) for s in rest or every}
    return found


def matrix_entries(job):
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    if not axes:
        return matrix.get("include") or [{}]
    return [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]


def artifacts(job, kind):
    """The artifact names or patterns of the job's upload or download steps."""
    for step in job["steps"]:
        if f"{kind}-artifact" in step.get("uses", ""):
            given = step.get("with") or {}
            name = str(given.get("name") or given.get("pattern") or "*")
            for entry in matrix_entries(job):
                yield re.sub(
                    r"\$\{\{\s*(?:matrix\.([\w-]+)|[^}]*)\s*\}\}",
                    lambda m, e=entry: str(e.get(m[1], "")) if m[1] else "x",
                    name,
                )


def upstream(jobs, name):
    """Every job `name` waits for, directly or through another."""
    found, left = set(), [name]
    while left:
        needs = jobs[left.pop()].get("needs") or []
        for job in [needs] if isinstance(needs, str) else needs:
            if job not in found:
                found.add(job)
                left.append(job)
    return found


def with_called(jobs):
    """The jobs, each that calls a workflow of this repository replaced by that
    workflow's own, all of which whoever waits for the caller waits for."""
    out = {}
    for name, job in jobs.items():
        if "uses" not in job:
            out[name] = job
            continue
        called = workflow_jobs(WORKFLOWS / Path(job["uses"]).name)
        for inner, body in called.items():
            waits = body.get("needs") or []
            waits = [waits] if isinstance(waits, str) else waits
            out[f"{name}/{inner}"] = {**body, "needs": [f"{name}/{w}" for w in waits]}
        out[name] = {"needs": [f"{name}/{inner}" for inner in called], "steps": []}
    return out


def features(job, *steps_named):
    """The cargo feature lists the job's builds are given."""
    text = "\n".join(
        str(s.get("run", "")) + "\n" + str((s.get("with") or {}).get("args", ""))
        for s in job["steps"]
        if not steps_named or s.get("name") in steps_named
    )
    return {frozenset(f.split(",")) for f in re.findall(r"--features[ =]([\w,-]+)", text)}


class Runner(unittest.TestCase):
    def test_steps_may_follow_the_matrix_option(self):
        args = steps.arguments(["job", "--matrix", "os=a", "first step", "second"])
        self.assertEqual((args.job, args.matrix), ("job", ["os=a"]))
        self.assertEqual(args.steps, ["first step", "second"])

    def test_outputs_exports_and_the_environment_reach_later_steps(self):
        code, out = runs(
            {
                "env": {"A": "job"},
                "steps": [
                    {
                        "id": "one",
                        "run": 'echo "x=from-output" >> "$GITHUB_OUTPUT"; echo "Y=from-env" >> "$GITHUB_ENV"',
                    },
                    {"env": {"X": "${{ steps.one.outputs.x }}"}, "run": 'echo "got $A $X $Y"'},
                ],
            }
        )
        self.assertEqual(code, 0, out)
        self.assertIn("got job from-output from-env", out)

    def test_a_failing_step_fails_the_run_and_stops_it(self):
        code, out = runs({"steps": [{"name": "bad", "run": "false | true"}, {"run": "echo after"}]})
        self.assertEqual(code, 1)
        self.assertIn("'bad' fails", out)
        self.assertNotIn("after", out)

    def test_the_matrix_entry_gives_the_values_and_a_missing_key_is_empty(self):
        job = {
            "strategy": {"matrix": {"include": [{"t": "arm", "extra": "1"}, {"t": "x86"}]}},
            "steps": [
                {
                    "run": "echo \"[${{ matrix.t }}|${{ matrix.extra }}|${{ matrix.t == 'arm' && 'gcc' || 'none' }}]\""
                }
            ],
        }
        self.assertIn("[arm|1|gcc]", runs(job, matrix={"t": "arm"})[1])
        self.assertIn("[x86||none]", runs(job, matrix={"t": "x86"})[1])
        self.assertNotEqual(runs(job)[0], 0)
        self.assertNotEqual(runs(job, matrix={"t": "mips"})[0], 0)

    def test_a_secret_or_an_unknown_step_is_refused(self):
        code, out = runs(
            {"steps": [{"name": "p", "env": {"T": "${{ secrets.T }}"}, "run": "echo ran"}]}
        )
        self.assertNotEqual(code, 0)
        self.assertNotIn("ran\n", out)
        self.assertNotEqual(runs({"steps": [{"name": "p", "run": "true"}]}, ["q"])[0], 0)


class Coverage(unittest.TestCase):
    def test_every_step_of_the_release_is_run_or_listed(self):
        jobs = yaml.safe_load(steps.WORKFLOW.read_text())["jobs"]
        done = called()
        needed = {
            (name, s.get("name"))
            for name, job in jobs.items()
            for s in job.get("steps") or []
            if "run" in s
        }
        self.assertGreater(len(needed), 90)
        listed = {(job, step) for job, names in steps.NOT_RUN.items() for step in names}
        self.assertEqual(needed - done - listed, set(), "run it on pull requests or list why not")
        self.assertEqual(listed - needed, set(), "listed, but not a step of the release")
        self.assertEqual(listed & done, set(), "listed as not run, and run")

    def test_every_job_a_reason_names_exists(self):
        named = 0
        for job, listed in steps.NOT_RUN.items():
            for step, reason in listed.items():
                for file, there in re.findall(r"(ci|bindings)\.yml's ([a-z][\w-]+)", reason):
                    named += 1
                    known = yaml.safe_load((WORKFLOWS / f"{file}.yml").read_text())["jobs"]
                    self.assertIn(there, known, f"{job}: {step}")
        self.assertGreater(named, 20)

    def test_no_label_is_needed_to_run_a_release_check(self):
        for file in (
            "ci.yml",
            "bindings.yml",
            "quality.yml",
            "release.yml",
            "fips-packages.yml",
        ):
            self.assertNotIn(".labels", (WORKFLOWS / file).read_text(), file)

    def test_every_artifact_a_release_job_downloads_was_uploaded_before_it(self):
        jobs = with_called(workflow_jobs(steps.WORKFLOW))
        for name, job in jobs.items():
            before = {a for j in upstream(jobs, name) for a in artifacts(jobs[j], "upload")}
            for wanted in artifacts(job, "download"):
                self.assertTrue(fnmatch.filter(before, wanted), f"{name} downloads {wanted}")

    def test_the_release_refuses_a_commit_that_is_not_on_main(self):
        named = {s.get("name"): s for s in workflow_jobs(steps.WORKFLOW)["validate"]["steps"]}
        check = named["Verify release is from main branch"]
        self.assertIn("merge-base --is-ancestor", check["run"])
        self.assertEqual(check["if"], "${{ github.event_name != 'pull_request' }}")

    def test_a_job_that_publishes_to_npm_runs_no_package_scripts(self):
        """The registry token is in the environment of the publish step, and npm
        runs the package's scripts, and with them the development tools."""
        published = 0
        for name, job in workflow_jobs(steps.WORKFLOW).items():
            text = "\n".join(str(s.get("run", "")) for s in job.get("steps") or [])
            calls = re.findall(r"^.*\bnpm publish .*$", text, re.M)
            published += len(calls)
            for call in calls:
                self.assertIn(" --ignore-scripts", call, name)
            if calls:
                self.assertIsNone(re.search(r"\bnpm (ci|install|run|pack)\b", text), name)
        self.assertEqual(published, 3)

    def test_the_release_guard_waits_for_every_job(self):
        jobs = yaml.safe_load(steps.WORKFLOW.read_text())["jobs"]
        self.assertEqual(set(jobs["release-guard"]["needs"]), set(jobs) - {"release-guard"})

    def test_pull_requests_build_with_the_features_the_release_ships(self):
        release = yaml.safe_load(steps.WORKFLOW.read_text())["jobs"]
        bindings = workflow_jobs(WORKFLOWS / "bindings.yml")
        library = features(release["build-native-libs"], "Build cdylib + staticlib")
        self.assertEqual(len(library), 1)
        # The gems pack those libraries, one for each platform.
        self.assertEqual(features(release["build-ruby-gems"]), set())
        packed = set(artifacts(release["build-ruby-gems"], "download"))
        self.assertEqual(len(packed), len(matrix_entries(release["build-ruby-gems"])))
        self.assertLessEqual(packed, set(artifacts(release["build-native-libs"], "upload")))
        for job in ("native-lib", "native-lib-more", "mac-native", "mac-elixir-zig"):
            self.assertEqual(features(bindings[job]), library, job)
        wheels = features(release["build-python-wheels"])
        self.assertEqual(len(wheels), 1)
        self.assertEqual(features(release["build-python-wheels-musl"]), wheels)
        for system in ("linux", "windows"):
            job = f"python-build-wheels-{system}"
            self.assertEqual(features(bindings[job]), wheels, job)
        mac = bindings["mac-python-jvm"]
        built = {s["name"] for s in mac["steps"] if s.get("name", "").endswith(" wheel")}
        self.assertEqual(features(mac, *built), wheels)
        self.assertEqual(
            features(mac, "Build the JNI library"), features(release["build-java-native"])
        )
        self.assertEqual(
            features(bindings["native-jni"], "Build"),
            features(release["build-java-native"]),
        )

    def test_every_target_the_release_builds_for_is_built_on_pull_requests(self):
        def targets(text):
            return set(re.findall(r"\b(?:x86_64|aarch64)-[a-z]+-[a-z]+(?:-[a-z]+)?\b", text))

        jobs = yaml.safe_load(steps.WORKFLOW.read_text())["jobs"]
        ci = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
        here = {
            (job, entry["target"])
            for entry in ci["release-targets"]["strategy"]["matrix"]["include"]
            for job in entry["jobs"].split()
        }
        cli_on_macos = set()
        for step in ci["mac-release"]["steps"]:
            passed = step.get("with") or {}
            if step.get("uses", "").endswith("/test-release-target"):
                here |= {(job, passed["target"]) for job in passed["jobs"].split()}
            if step.get("uses", "").endswith("/test-cli"):
                cli_on_macos.add(passed["target"])
        # Built on their own machine by the jobs named.
        native = {
            "build-binaries": {
                e["target"] for e in ci["rust-examples"]["strategy"]["matrix"]["include"]
            }
            | cli_on_macos,
            "build-native-libs": {
                "x86_64-unknown-linux-gnu",  # native-lib
                "aarch64-apple-darwin",  # mac-native
                "x86_64-apple-darwin",  # mac-native
                "x86_64-pc-windows-msvc",  # native-lib-more
            },
            "build-java-native": {  # native-jni
                "x86_64-unknown-linux-gnu",
                "aarch64-apple-darwin",
                "x86_64-pc-windows-msvc",
            },
        }
        for name, built in native.items():
            wanted = targets(yaml.safe_dump(jobs[name]["strategy"]))
            run = {t for j, t in here if j == name}
            self.assertEqual(wanted, built | run, name)
            self.assertEqual(built & run, set(), name)


if __name__ == "__main__":
    unittest.main()
