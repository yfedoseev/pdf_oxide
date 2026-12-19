#!/usr/bin/env python3
"""Fail when a built wheel is marked typed but ships no type stubs.

``py.typed`` tells type checkers that the package is typed. The ``.pyi`` stubs
are generated, not tracked, so a build from a clean checkout that skipped the
generation step would publish a wheel that claims types and has none.

Usage:
    python scripts/check_wheel_stubs.py <wheel-or-directory> [...]

Each argument is a ``.whl`` file or a directory searched for ``*.whl``. Exit 1
if any wheel has ``pdf_oxide/py.typed`` without ``pdf_oxide/pdf_oxide.pyi``, or
if no wheel is found at all (a check that looked at nothing proves nothing).
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


PACKAGE = "pdf_oxide"


def wheel_problems(wheel: Path) -> list[str]:
    """Return what is wrong with `wheel`'s typing files; empty when it is fine."""
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
    typed = f"{PACKAGE}/py.typed" in names
    stubs = [n for n in names if n.startswith(f"{PACKAGE}/") and n.endswith(".pyi")]
    problems = []
    if typed and not stubs:
        problems.append("ships py.typed but no .pyi stubs (generate them before building)")
    if stubs and not typed:
        problems.append("ships .pyi stubs but no py.typed marker")
    return problems


def main(argv: list[str]) -> int:
    wheels: list[Path] = []
    for arg in argv:
        p = Path(arg)
        wheels.extend(sorted(p.glob("*.whl")) if p.is_dir() else [p])
    if not wheels:
        print("no wheel found to check", file=sys.stderr)
        return 1
    failed = False
    for wheel in wheels:
        for problem in wheel_problems(wheel):
            print(f"{wheel.name}: {problem}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
