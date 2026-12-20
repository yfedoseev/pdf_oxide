#!/usr/bin/env python3
"""Every archive the release workflow builds carries the license texts.

The library is dual-licensed (MIT or Apache-2.0), and both licenses require
their text to travel with the software. The release workflow's
`license-texts` job opens every archive it publishes and fails the release
when one has no text, but only a tag runs it. This reads release.yml and
fails a step that builds an archive (`tar -c...`, `Compress-Archive`,
`zip -r`) without naming LICENSE-MIT and LICENSE-APACHE, so a pull request
learns of it the same way the tag would.

    check_release_archives.py [release.yml]

An archive the license job does not scan can be exempted below, with its
reason. Run from the repository root.
"""

import re
import sys
from pathlib import Path


WORKFLOW = Path(".github/workflows/release.yml")
LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE")

# Step name -> why its archive need not carry the texts.
EXEMPT = {
    "Zip pod source + xcframework as the release asset": (
        "uploaded straight to the release, not collected into the artifacts the license job scans"
    ),
}

ARCHIVE = re.compile(r"\btar\b[^\n]*\s-?[a-zA-Z]*c[a-zA-Z]*f\b|Compress-Archive|\bzip\s+-r\b")
STEP = re.compile(r"^      - ", re.M)
JOB = re.compile(r"^  [A-Za-z0-9_-]+:\s*$", re.M)


def steps(text: str):
    """(first line, name, body) of every step in a workflow."""
    starts = [m.start() for m in STEP.finditer(text)]
    jobs = [m.start() for m in JOB.finditer(text)]
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        end = min([end] + [j for j in jobs if j > start])
        body = text[start:end]
        name = re.search(r"name:\s*(.+)", body)
        yield text.count("\n", 0, start) + 1, (name.group(1).strip() if name else ""), body


def check(text: str):
    """The steps that build an archive without both license texts."""
    problems = []
    for line, name, body in steps(text):
        code = "\n".join(row for row in body.splitlines() if not row.lstrip().startswith("#"))
        if not ARCHIVE.search(code) or name in EXEMPT:
            continue
        missing = [f for f in LICENSE_FILES if f not in code]
        if missing:
            problems.append(f"line {line}: '{name}' builds an archive without {', '.join(missing)}")
    return problems


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else WORKFLOW
    problems = check(path.read_text())
    for p in problems:
        print(f"{path}: {p}")
    if problems:
        return 1
    print(f"{path}: every archive step names both license texts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
