#!/usr/bin/env python3
"""No `${{ }}` expression inside the `run:` script of a workflow's or action's step.

GitHub expands `${{ ... }}` into the script text before the shell reads it,
so a value someone typed (a tag, a branch name, a dispatch input, a pull
request's title) becomes shell code. The rule is that such values reach a
script through the step's `env:` and are read as shell variables. Contexts
whose values are fixed by the workflow or the runner (`matrix`, `runner`,
`env`, `secrets`) are allowed.

    check_run_expressions.py        list every expression found; fail if any
"""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
GITHUB = ROOT / ".github"
EXPR = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
ALLOWED = re.compile(r"^(matrix|runner|env|secrets)\.[\w.\-\[\]'\"]+$")
RUN = re.compile(r"^(\s*)(?:-\s+)?run:\s*(.*)$")


def run_bodies(text):
    """Yield (line number, line) for every line of every `run:` script."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = RUN.match(lines[i])
        if not m:
            i += 1
            continue
        indent = len(m.group(1))
        rest = m.group(2)
        if rest and not rest.startswith(("|", ">")):
            yield i + 1, rest
            i += 1
            continue
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            yield i + 1, line
            i += 1


def main():
    found = []
    for path in sorted([*GITHUB.glob("workflows/*.y*ml"), *GITHUB.glob("actions/*/action.yml")]):
        for number, line in run_bodies(path.read_text()):
            for expr in EXPR.findall(line):
                if not ALLOWED.match(expr):
                    found.append(f"{path.relative_to(ROOT)}:{number}: ${{{{ {expr} }}}}")
    if found:
        print("expressions inside run: scripts (pass them through env:):\n  " + "\n  ".join(found))
        return 1
    print("no expression inside a run: script")
    return 0


if __name__ == "__main__":
    sys.exit(main())
