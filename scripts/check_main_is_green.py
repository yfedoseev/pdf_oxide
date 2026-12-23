#!/usr/bin/env python3
"""The commit a release builds has passed every check of main.

    check_main_is_green.py COMMIT

The release builds the packages; CI, Bindings CI and Quality checks test them, and
for some, PHP and Kotlin among them, are the only ones that do. Each must have
passed for the commit. CI and Quality checks do not start for a commit that
changes documentation alone; the commit before it answers for that one.

The job that stands for the whole workflow is asked, not the run: a macOS job that
GitHub dropped once and a later attempt passed leaves the run marked as failed.
"""

import json
import re
import subprocess
import sys
import time


# workflow -> the job that waits for all its others
WORKFLOWS = {
    "ci.yml": "CI success",
    "bindings.yml": "Bindings success",
    "quality.yml": "Quality success",
}
TRIES = 5
PAUSE = 30
# What `paths-ignore` of ci.yml and quality.yml leaves out.
DOCUMENTATION = re.compile(r".*\.md|docs/.*|LICENSE.*|\.gitignore")


def output(*command):
    return subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout


def api(path):
    for left in reversed(range(TRIES)):
        try:
            return json.loads(output("gh", "api", f"repos/{{owner}}/{{repo}}/{path}"))
        except subprocess.CalledProcessError:
            if not left:
                raise SystemExit(f"::error::GitHub does not answer for {path}") from None
            time.sleep(PAUSE)


def runs_of(workflow, commit):
    """The runs of the push that put the commit on main, the newest first."""
    path = f"actions/workflows/{workflow}/runs?branch=main&event=push&head_sha={commit}"
    return api(path)["workflow_runs"]


def result_of(run, job):
    """The conclusion of the run's job of that name in its latest attempt, or None."""
    page = 1
    while True:
        batch = api(f"actions/runs/{run['id']}/jobs?per_page=100&page={page}")["jobs"]
        for found in batch:
            if found["name"] == job:
                return found["conclusion"]
        if len(batch) < 100:
            return None
        page += 1


def changed_by(commit):
    return output("git", "diff", "--name-only", f"{commit}^1", commit).split("\n")[:-1]


def parent_of(commit):
    return output("git", "rev-parse", f"{commit}^1").strip()


def problem(workflow, commit, runs=runs_of, result=result_of, changed=changed_by, parent=parent_of):
    """What is wrong with the workflow's result for the commit, or None."""
    while not (found := runs(workflow, commit)):
        files = changed(commit)
        if not files or not all(DOCUMENTATION.fullmatch(f) for f in files):
            return f"{workflow} has not run for {commit}"
        commit = parent(commit)
    run = found[0]
    if run["status"] != "completed":
        return f"{workflow} is still running: {run['html_url']}"
    said = result(run, WORKFLOWS[workflow])
    if said != "success":
        return f"`{WORKFLOWS[workflow]}` ended as {said}: {run['html_url']}"
    return None


def main(commit):
    problems = [p for w in WORKFLOWS if (p := problem(w, commit))]
    for line in problems:
        print(f"::error::{line}")
    if problems:
        print("Nothing was built. Start the release again when main has passed.")
        return 1
    print(f"{commit} has passed {', '.join(WORKFLOWS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
