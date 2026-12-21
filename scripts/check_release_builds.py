#!/usr/bin/env python3
"""The release workflows build only what a pull request has already built.

A release build that names a Cargo feature its crate does not declare, or that
builds a crate with features no pull-request job ever builds it with, fails at
the tag instead of on the change that caused it.

Two checks, each failing loudly, naming the file and line:

1. Every `--features` list a workflow passes to `cargo` or `maturin` names only
   features that the target crate declares (`-p <crate>`, else the root crate).
   Lists built at run time (`$VAR`, `${{ ... }}`) are skipped and reported.
2. Every (crate, features) build of the release (RELEASE_FILES) is also built by a workflow
   that runs on pull requests, in one build that has every one of those
   features: two builds with half each do not show they build together. A
   release build with no such counterpart fails until a pull-request job builds it or
   the pair is listed in UNMIRRORED with the reason.

Exits non-zero on any violation.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow_text import workflow_text  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
RELEASE_FILES = ("release.yml", "fips-packages.yml")
ROOT_CRATE = "pdf_oxide"

# (crate, feature) pairs a release build uses and no pull-request job builds,
# each with the reason. Empty entries are the goal.
UNMIRRORED = {}

BUILD = re.compile(
    r"(cargo\s+(build|rustc|check|test)|maturin(\s+build|-action)?|args:\s+--release)"
)
FEATURES = re.compile(r"--features[ =]+[\"']?([^\s\"'\\]+)")
PACKAGE = re.compile(r"(?:-p|--package)[ =]+([A-Za-z0-9_-]+)")
DYNAMIC = re.compile(r"\$")


def crate_features():
    """{crate name: set of declared features} for the workspace."""
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {p["name"]: set(p["features"]) for p in json.loads(out)["packages"]}


def logical_lines(text):
    """(first line number, text) with `\\` continuations joined."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        start, buf = i + 1, lines[i]
        while buf.rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            buf = buf.rstrip()[:-1] + " " + lines[i].strip()
        yield start, buf
        i += 1


ENV_DEF = re.compile(r"^\s+([A-Z][A-Z0-9_]*):\s*[\"']?([A-Za-z0-9_,.-]+)[\"']?\s*$", re.M)
ENV_REF = re.compile(r"^\$\{?([A-Z][A-Z0-9_]*)\}?$")


def env_values(text):
    """{NAME: value} for every `NAME: literal` a workflow's `env:` gives exactly one value."""
    seen = {}
    for name, value in ENV_DEF.findall(text):
        seen.setdefault(name, set()).add(value)
    return {name: next(iter(v)) for name, v in seen.items() if len(v) == 1}


def builds_in(path):
    """[(line, crate, features or None if built at run time)] from one workflow."""
    found = []
    text = workflow_text(path)
    env = env_values(text)
    for n, line in logical_lines(text):
        if line.lstrip().startswith("#") or "--features" not in line or not BUILD.search(line):
            continue
        crate = PACKAGE.search(line)
        feats = FEATURES.search(line).group(1)
        ref = ENV_REF.match(feats)
        if ref and ref.group(1) in env:
            feats = env[ref.group(1)]
        found.append(
            (
                n,
                crate.group(1) if crate else ROOT_CRATE,
                None if DYNAMIC.search(feats) else frozenset(f for f in feats.split(",") if f),
            )
        )
    return found


def include_entries(include):
    """The entries of a matrix `include`: a list, or the `fromJSON(<event> && '[..]' || '[..]')`
    a job uses to leave legs out on pull requests. The pull-request list is the one a
    pull request builds, so that is the one read."""
    if isinstance(include, list):
        return include
    if isinstance(include, str):
        lists = re.findall(r"'(\[.*?\])'", include)
        if lists:
            return json.loads(lists[0])
    return []


def runs_on_pull_requests(path):
    """Whether a pull request starts the workflow, or one it starts calls it."""
    doc = yaml.safe_load(path.read_text())
    on = doc.get(True) or doc.get("on") or {}
    on = on if isinstance(on, (dict, list)) else [on]
    if "pull_request" in on:
        return True
    return "workflow_call" in on and any(
        f"uses: ./.github/workflows/{path.name}" in other.read_text()
        and runs_on_pull_requests(other)
        for other in path.parent.glob("*.yml")
        if other != path
    )


def check(declared, workflows=WORKFLOWS):
    problems, skipped = [], []
    release_builds = []
    for path in sorted(workflows.glob("*.yml")):
        for n, crate, feats in builds_in(path):
            where = f"{path.name}:{n}"
            if feats is None:
                skipped.append(where)
                continue
            if crate not in declared:
                problems.append(f"{where}: builds `{crate}`, which is not a workspace crate")
                continue
            for f in sorted(feats - declared[crate]):
                problems.append(f"{where}: `{crate}` declares no feature `{f}`")
            if path.name in RELEASE_FILES:
                release_builds.append((where, crate, feats))

    pr_builds = []
    for path in sorted(workflows.glob("*.yml")):
        if path.name == "release.yml" or not runs_on_pull_requests(path):
            continue
        pr_builds += [(c, f) for _, c, f in builds_in(path) if f is not None]

    for where, crate, feats in release_builds:
        needed = {f for f in feats if (crate, f) not in UNMIRRORED}
        # What the closest pull-request build of the crate leaves out.
        gaps = [needed - pr_feats for pr_crate, pr_feats in pr_builds if pr_crate == crate]
        missing = min(gaps, key=len, default=needed or {"nothing else"})
        if missing:
            problems.append(
                f"{where}: `{crate}` is released with {sorted(missing)}, which no pull-request "
                "job builds it with; build it on pull requests or list it in UNMIRRORED with the reason"
            )
    return problems, skipped


def main():
    problems, skipped = check(crate_features())
    for where in skipped:
        print(f"note: {where}: features built at run time, not checked")
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        print(f"{len(problems)} release build(s) a pull request would not have caught")
        return 1
    print("every release build's features exist, and a pull request builds each of them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
