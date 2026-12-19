#!/usr/bin/env python3
"""A pull request builds each binding once, and only when it can affect it.

Every workflow with a `pull_request` trigger filters it by path, except the
repository-wide gates listed in REPOSITORY_WIDE with the reason. The Python
binding's full matrix runs in python.yml, so ci.yml's Python job is a smoke
test on at most two interpreters (the oldest and newest supported). Exits
non-zero, naming each violation.
"""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github/workflows"

REPOSITORY_WIDE = {
    "ci.yml": "the core build and test gate; every change can affect it",
    "codeql.yml": "code scanning of the whole tree",
    "changelog.yml": "every pull request must carry its changelog entry",
    "version-consistency.yml": "every manifest's version must agree on every change",
}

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


def python_versions(job):
    """Every interpreter the job's matrix names, inline lists and include entries alike."""
    versions = []
    for listed in re.findall(r"python-version:\s*\[([^\]]*)\]", job):
        versions += re.findall(r"""["']?([0-9][^"',\s]*)["']?""", listed)
    versions += re.findall(r"""python-version:\s*["']?([0-9][^"'\s]*)["']?\s*$""", job, re.M)
    return versions


def main():
    problems = []
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        trigger = pull_request_trigger(wf.read_text())
        if trigger is None or wf.name in REPOSITORY_WIDE:
            continue
        kind, body = trigger
        if kind == "inline" or not re.search(r"(?m)^    paths(-ignore)?:", body or ""):
            problems.append(f"{wf.name}: pull_request trigger has no paths filter")
    ci = (WORKFLOWS / "ci.yml").read_text()
    job = re.search(r"(?ms)^  python:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n)", ci)
    if not job:
        problems.append("ci.yml has no `python` job; update this check with its new name")
    else:
        versions = python_versions(job.group(1))
        if not versions:
            problems.append("ci.yml python job names no interpreter this check can read")
        elif len(set(versions)) > 2:
            problems.append(
                f"ci.yml python job tests {len(set(versions))} interpreters; python.yml runs the full matrix"
            )
    if problems:
        print("pull request triggers that build more than they need:\n  " + "\n  ".join(problems))
        return 1
    print("every binding workflow filters its pull requests by path")
    return 0


if __name__ == "__main__":
    sys.exit(main())
