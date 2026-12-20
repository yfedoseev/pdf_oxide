#!/usr/bin/env python3
"""Release preconditions a pull request can check.

A tag runs steps a pull request never does. Two of them have stopped a
release, and both can be read without building anything:

* every crate the release publishes packages with the license texts, so the
  published crate carries them (`cargo package --list`);
* `release-guard` waits on every job in release.yml, so a job added to the
  workflow cannot fail unseen.

    check_release_preflight.py

Run from the repository root.
"""

import re
import subprocess
import sys
from pathlib import Path


WORKFLOW = Path(".github/workflows/release.yml")
CRATES = ("pdf_oxide", "pdf_oxide_cli", "pdf_oxide_mcp")
LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE")


def missing_licenses(listing: str):
    """The license texts a `cargo package --list` output lacks."""
    names = set(listing.split())
    return [f for f in LICENSE_FILES if f not in names]


def jobs_unguarded(text: str):
    """Jobs the release guard does not wait on, and names it waits on that are no job."""
    body = text.split("\njobs:\n", 1)[1]
    jobs = set(re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", body, re.M)) - {"release-guard"}
    guard = body.split("\n  release-guard:", 1)[1]
    needs = set(re.findall(r"- (\S+)", re.search(r"needs:\n((?:      - .*\n)+)", guard).group(1)))
    return sorted(jobs - needs), sorted(needs - jobs)


def main():
    problems = []
    for crate in CRATES:
        listing = subprocess.run(
            ["cargo", "package", "-p", crate, "--list", "--allow-dirty"],
            capture_output=True,
            text=True,
        )
        if listing.returncode:
            problems.append(f"{crate}: cargo package failed: {listing.stderr.strip()[-300:]}")
            continue
        lacking = missing_licenses(listing.stdout)
        if lacking:
            problems.append(f"{crate}: the published crate lacks {', '.join(lacking)}")
    unguarded, unknown = jobs_unguarded(WORKFLOW.read_text())
    if unguarded:
        problems.append(f"release-guard does not wait on: {', '.join(unguarded)}")
    if unknown:
        problems.append(f"release-guard waits on jobs that do not exist: {', '.join(unknown)}")
    for p in problems:
        print(p)
    if problems:
        return 1
    print("release preconditions hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
