#!/usr/bin/env python3
"""A pull request builds each binding once, and only when it can affect it.

Every workflow with a `pull_request` trigger filters it by path, except the
repository-wide gates listed in REPOSITORY_WIDE with the reason. A binding whose
tests are in bindings.yml has none in ci.yml, where they would build it again.

A workflow in REPOSITORY_WIDE that gates its jobs itself is held to it: every
job of bindings.yml, or in a job that tests several each binding's steps, runs
only when the output of its own binding says so, and
the `<name>-success` job of each workflow in AGGREGATES waits for every other
job, so no job can fail without failing the one result a merge is held to.

An account runs MACOS_AT_ONCE macOS jobs at a time, over all its workflows, and
a job that waits too long for a machine is cancelled. So no more than that many
of a commit's macOS jobs may want one at once: those that wait for no other
macOS job count from the start, and a job may hand its machine to one more.
GitHub also cancels a job when it has no machine free, so each of a commit's
macOS jobs is followed by ATTEMPTS that run only then, with the same steps. A run
started again first asks whether one of them has passed (passed_earlier.py). The
answer stays while its job is not run again: where a run was started again, dropped
an attempt and passed a later one, a third start may take a machine once more.
Exits non-zero, naming each violation.
"""

import re
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github/workflows"

REPOSITORY_WIDE = {
    "ci.yml": "the core build and test gate, the version gate; every change can affect it. Its `changes` job gates the FIPS jobs by path",
    "changelog.yml": "every pull request must carry its changelog entry",
    "quality.yml": "its `changes` job lists the changed files and runs each deep check only when a path that check listed changed; code scanning covers the whole tree",
    "bindings.yml": "its `changes` job lists the changed files and runs each binding's jobs only when a path that binding listed changed",
}

# workflow -> (its aggregate job, {job it does not wait for: reason})
AGGREGATES = {
    "ci.yml": ("ci-success", {}),
    "bindings.yml": ("bindings-success", {}),
    "quality.yml": ("quality-success", {"mutants": "reports, does not block; runs for hours"}),
}

# Jobs of bindings.yml that belong to no single binding.
SHARED_JOBS = {
    "changes",
    "native-lib",
    "native-lib-more",
    "native-jni",
    "mac-native",
    "mac-elixir-zig",
    "mac-python-jvm",
    "linux-native",
    "linux-jvm",
    "windows",
    "npm-package",
    "package-licenses",
    "bindings-success",
}

MACOS_AT_ONCE = 5
ATTEMPTS = {
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
}

# What a tag starts. The jobs of release.yml are skipped on pull requests.
TAG_WORKFLOWS = {"release.yml"}

# Jobs of bindings.yml that also run for another output, which uses what they build.
ALSO_FOR = {"python-stubs": "bench", "python-build-wheels-linux": "bench"}

ON_KEY = r"""^(?:on|"on"|'on'):"""


def pull_request_trigger(text):
    """('inline', None), ('block', body), or None when there is no pull_request trigger."""
    inline = re.search(ON_KEY + r"\s*\[([^\]]*)\]", text, re.M)
    if inline:
        return ("inline", None) if "pull_request" in inline.group(1) else None
    scalar = re.search(ON_KEY + r"\s*(\w+)\s*$", text, re.M)
    if scalar:
        return ("inline", None) if scalar.group(1) == "pull_request" else None
    on = re.search(ON_KEY + r"\s*\n(.*?)(?=^\S)", text, re.M | re.S)
    if not on:
        return None
    pr = re.search(r"(?ms)^  pull_request:[^\n]*\n((?:    [^\n]*\n|\s*\n)*)", on.group(1))
    return ("block", pr.group(1)) if pr else None


def needs(job):
    listed = job.get("needs") or []
    return [listed] if isinstance(listed, str) else listed


def aggregate_problems(name, jobs):
    """What the aggregate job of a workflow leaves out, or names wrongly."""
    aggregate, exempt = AGGREGATES[name]
    if aggregate not in jobs:
        return [f"{name}: no `{aggregate}` job"]
    waited = set(needs(jobs[aggregate]))
    expected = set(jobs) - {aggregate} - set(exempt)
    return [f"{name}: `{aggregate}` does not wait for `{j}`" for j in sorted(expected - waited)] + [
        f"{name}: `{aggregate}` waits for `{j}`, which is exempt or does not exist"
        for j in sorted(waited - expected)
    ]


def unnamed_failures(file, jobs):
    """Jobs that take every end of another but those they name for a success.

    A job GitHub found no machine for ends as neither `failure` nor `cancelled`
    here, and what packs its files would run without them.
    """
    return [
        f"{file}: `{name}` runs unless a job it needs ended in a way it names; "
        "ask for `needs.<job>.result == 'success'`"
        for name, job in jobs.items()
        # Without a status function a condition also asks for success().
        if re.search(r"\b(always|cancelled|failure)\(\)", str(job.get("if")))
        and re.search(
            r"!\s*contains\(\s*needs\.[\w*-]+\.result|needs\.[\w*-]+\.result\s*!=",
            str(job.get("if")),
        )
    ]


def ungated_steps(name, job):
    """Steps that test a binding in a shared job, whether or not it changed."""
    problems = []
    for step in job.get("steps") or []:
        used = re.fullmatch(r"\./\.github/actions/test-(\w+)[\w-]*", step.get("uses", ""))
        if used and f"needs.changes.outputs.{used[1]} == 'true'" not in str(step.get("if")):
            problems.append(
                f"bindings.yml: `{name}` tests `{used[1]}` when it did not change: {step.get('name')}"
            )
    return problems


def macos_machines(job):
    """How many macOS machines the job takes: one for each of its cells there."""
    runner = str(job.get("runs-on"))
    axes = (job.get("strategy") or {}).get("matrix") or {}
    named = re.search(r"matrix\.([\w-]+)", runner)
    if not named:
        return int("macos" in runner)
    cells = [axes[named[1]]] if isinstance(axes.get(named[1]), str) else axes.get(named[1]) or []
    include = axes.get("include") or []
    if isinstance(include, str):  # chosen by the event
        return include.count("macos") + sum("macos" in str(c) for c in cells)
    others = [v for k, v in axes.items() if k not in ("include", "exclude", named[1])]
    times = 1
    for values in others:
        times *= len(values) if isinstance(values, list) else 1
    return times * sum("macos" in str(c) for c in cells) + sum(
        "macos" in str(entry.get(named[1])) for entry in include
    )


def asks_whether_it_passed(name, job, asks, changes):
    """Whether `asks` finds out, in a run started again, if `job` has passed."""
    steps = asks.get("steps") or [{}]
    given = steps[-1].get("env") or {}
    started = {"id": "attempt", "run": 'echo "run_attempt=$GITHUB_RUN_ATTEMPT" >> "$GITHUB_OUTPUT"'}
    return (
        "github.run_attempt == 1" in str(job.get("if"))
        and "github.run_attempt > 1" in str(asks.get("if"))
        and "!cancelled()" in str(asks.get("if"))
        and (asks.get("permissions") or {}).get("actions") == "read"
        and given.get("GH_TOKEN") == "${{ github.token }}"
        and given.get("SINCE") == "${{ needs.changes.outputs.run_attempt }}"
        and started in (changes.get("steps") or [])
        and (changes.get("outputs") or {}).get("run_attempt")
        == "${{ steps.attempt.outputs.run_attempt }}"
        and {"changes", name} <= set(needs(asks))
        and "macos" not in str(asks.get("runs-on"))
        and (asks.get("env") or {}).get("JOB") == job.get("name")
        and asks.get("outputs") == {"passed": "${{ steps.passed.outputs.passed }}"}
        and steps[-1].get("id") == "passed"
        and 'passed_earlier.py "$JOB"' in str(steps[-1].get("run"))
    )


def attempt_problems(file, jobs):
    """macOS jobs that are not asked for again when GitHub has no machine."""
    problems = []
    for name, job in jobs.items():
        if "macos" not in str(job.get("runs-on")) or "-attempt-" in name:
            continue
        asks = f"{name}-attempt-1-passed"
        if not asks_whether_it_passed(name, job, jobs.get(asks) or {}, jobs.get("changes") or {}):
            problems.append(f"{file}: `{asks}` must tell a run started again if `{name}` passed")
        previous, earlier = name, [name]
        for number, ordinal in ATTEMPTS.items():
            attempt = f"{name}-attempt-{number}"
            same = ("runs-on", "env", "steps", "timeout-minutes", "outputs")
            again = jobs.get(attempt) or {}
            if (
                any(
                    f"needs.{e}.outputs.started != 'true'" not in str(again.get("if"))
                    for e in earlier
                )
                or "started" not in (job.get("outputs") or {})
                or (job.get("steps") or [{}])[0].get("id") != "started"
                or f"needs.{asks}.outputs.passed != 'true'" not in str(again.get("if"))
                or not {previous, asks, *needs(job)} <= set(needs(again))
                or again.get("name") != f"{job.get('name')} ({ordinal} attempt)"
                or any(again.get(key) != job.get(key) for key in same)
            ):
                problems.append(f"{file}: `{attempt}` must repeat `{name}` when it got no machine")
            previous = attempt
            earlier.append(attempt)
        for other, waiting in jobs.items():
            if (
                name in needs(waiting)
                and not other.startswith(name)
                and previous not in needs(waiting)
            ):
                problems.append(f"{file}: `{other}` waits for `{name}` and not for its attempts")
    return problems


def macos_problems(workflows, called=lambda path: {}):
    """macOS jobs of one commit that would want more machines than there are."""
    first, problems = [], []
    for file, jobs in workflows.items():
        machines = {}
        for name, job in jobs.items():
            inner = called(job["uses"]) if "uses" in job else {name: job}
            # An attempt runs when the job before it got no machine.
            again = "-attempt-" in name
            machines[name] = 0 if again else sum(macos_machines(j) for j in inner.values())

        def before(name, jobs=jobs, machines=machines):
            """The macOS jobs `name` waits for, directly or through others."""
            found = set()
            for other in needs(jobs[name]):
                found |= {other} if machines[other] else before(other)
            return found

        heirs = {}
        for name, count in machines.items():
            if not count:
                continue
            waited = before(name)
            if not waited:
                first += [f"{file}: {name}"] * count
            for other in waited:
                heirs.setdefault(other, []).extend([name] * count)
        for other, names in heirs.items():
            # A job that waits for another heir starts when that one is done.
            now = [n for n in names if not before(n) & set(names)]
            if len(now) > machines[other]:
                problems.append(f"{file}: {len(now)} macOS jobs start when `{other}` ends: {now}")
    if len(first) > MACOS_AT_ONCE:
        problems.append(
            f"{len(first)} macOS jobs start at once, {MACOS_AT_ONCE} can run; put the work in "
            f"an existing one: {', '.join(sorted(first))}"
        )
    return problems


def ungated_binding_jobs(jobs):
    """Jobs of bindings.yml that run whether or not their binding changed."""
    problems = []
    outputs = set((jobs.get("changes") or {}).get("outputs") or {})
    for name, job in jobs.items():
        if name.partition("-attempt-")[0] in SHARED_JOBS:
            problems += ungated_steps(name, job)
            continue
        binding = name.split("-", 1)[0]
        if binding not in outputs:
            problems.append(
                f"bindings.yml: `{name}` belongs to no binding the `changes` job reports"
            )
            continue
        wanted = f"needs.changes.outputs.{binding} == 'true'"
        if name in ALSO_FOR:
            wanted = f"({wanted} || needs.changes.outputs.{ALSO_FOR[name]} == 'true')"
        if "changes" not in needs(job) or f"{wanted} &&" not in str(job.get("if")):
            problems.append(f"bindings.yml: `{name}` runs when `{binding}` did not change")
    return problems


def duplicate_binding_jobs(ci, bindings):
    """Jobs of ci.yml for a binding whose tests, and library, are in bindings.yml."""
    tested = {name.split("-", 1)[0] for name in bindings if name.endswith("-test")} | {
        binding
        for job in bindings.values()
        for binding in re.findall(
            r"/test-(\w+)", str([s.get("uses") for s in job.get("steps") or []])
        )
    }
    tested.discard("release")  # test-release-packages is no binding's
    return [
        f"ci.yml: `{name}` is for a binding bindings.yml tests; run it there"
        for name in ci
        if name.split("-", 1)[0] in tested
    ]


def main():
    problems = []
    for name in AGGREGATES:
        jobs = yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]
        problems += aggregate_problems(name, jobs)
        if name == "bindings.yml":
            problems += ungated_binding_jobs(jobs)
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        problems += unnamed_failures(wf.name, yaml.safe_load(wf.read_text())["jobs"])
        trigger = pull_request_trigger(wf.read_text())
        if trigger is None or wf.name in REPOSITORY_WIDE:
            continue
        kind, body = trigger
        if kind == "inline" or not re.search(r"(?m)^    paths(-ignore)?:", body or ""):
            problems.append(f"{wf.name}: pull_request trigger has no paths filter")
    problems += duplicate_binding_jobs(
        *(yaml.safe_load((WORKFLOWS / f).read_text())["jobs"] for f in ("ci.yml", "bindings.yml"))
    )
    for file in ("ci.yml", "bindings.yml"):
        problems += attempt_problems(file, yaml.safe_load((WORKFLOWS / file).read_text())["jobs"])
    pull_request = {
        wf.name for wf in WORKFLOWS.glob("*.yml") if pull_request_trigger(wf.read_text())
    }
    for started in (pull_request - TAG_WORKFLOWS, TAG_WORKFLOWS):
        problems += macos_problems(
            {f: yaml.safe_load((WORKFLOWS / f).read_text())["jobs"] for f in sorted(started)},
            lambda uses: yaml.safe_load((WORKFLOWS / Path(uses).name).read_text())["jobs"],
        )
    if problems:
        print(
            "workflow jobs that run too often, or that no aggregate covers:\n  "
            + "\n  ".join(problems)
        )
        return 1
    print(
        "every binding builds only when it can change; every aggregate job waits for all it covers"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
