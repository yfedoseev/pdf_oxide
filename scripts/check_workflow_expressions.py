#!/usr/bin/env python3
"""Fail if a workflow `run:` script interpolates a `${{ }}` expression.

GitHub expands `${{ }}` into the script text before the shell runs it, so a
value that is text a person or another process chose (a branch name, a tag,
a `workflow_dispatch` input, a step output) becomes part of the program. The
rule is that such values reach a `run:` script only through the step's
`env:`, as shell variables. Contexts that cannot carry such text are allowed:
`matrix`, `runner`, `env`, `secrets`, `strategy`, `job`, and the workspace
paths.

Usage: scripts/check_workflow_expressions.py [workflow files...]
(default: every file under .github/workflows/). Exit 1 on a finding.
"""

import pathlib
import re
import sys


ALLOWED = re.compile(
    r"^\s*(matrix|runner|env|secrets|strategy|job)\.|"
    r"^\s*github\.(workspace|action_path)\s*$"
)
EXPR = re.compile(r"\$\{\{(.*?)\}\}")


def run_bodies(lines):
    """Yield (line number, text) for every line of every `run:` script."""
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)(-\s+)?run:\s*(.*)$", lines[i])
        if not m:
            i += 1
            continue
        indent = len(m.group(1)) + (len(m.group(2)) if m.group(2) else 0)
        rest = m.group(3)
        if rest and not rest.startswith(("|", ">")):
            yield i + 1, rest
            i += 1
            continue
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.strip() and (len(line) - len(line.lstrip())) <= indent:
                break
            yield i + 1, line
            i += 1


def main(argv):
    files = [pathlib.Path(a) for a in argv] or sorted(
        pathlib.Path(".github/workflows").glob("*.y*ml")
    )
    findings = 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, text in run_bodies(lines):
            for expr in EXPR.findall(text):
                if not ALLOWED.search(expr):
                    print(f"{path}:{number}: ${{{{{expr}}}}} inside run:")
                    findings += 1
    if findings:
        print(f"{findings} expression(s) in run: scripts; pass them through env:")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
