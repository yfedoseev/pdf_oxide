#!/usr/bin/env python3
"""Line coverage per module group, each held to its own floor.

The project-wide line (85 %) can hide a thin module behind well-covered
ones. `coverage-floors.json` names groups of source files by path regex and
gives each a floor; this script reads an lcov report (`cargo llvm-cov
--lcov`), sums the lines found (LF) and hit (LH) over each group's files,
and fails when a group is under its floor or matches no file.

    check_coverage_floors.py lcov.info

Floors are ratchets: raise one when its group's coverage has risen, never
lower one to make a run pass.
"""

import contextlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FLOORS = ROOT / "coverage-floors.json"


def per_file(lcov: Path) -> dict:
    files: dict = {}
    current = None
    for line in lcov.read_text().splitlines():
        if line.startswith("SF:"):
            path = line[3:]
            # Report paths relative to the repository so the regexes match
            # on any checkout.
            with contextlib.suppress(ValueError):
                path = str(Path(path).resolve().relative_to(ROOT))
            current = files.setdefault(path, [0, 0])
        elif line.startswith("LF:") and current is not None:
            current[0] += int(line[3:])
        elif line.startswith("LH:") and current is not None:
            current[1] += int(line[3:])
        elif line == "end_of_record":
            current = None
    return files


def main(argv: list) -> int:
    if len(argv) != 1:
        sys.exit(__doc__)
    files = per_file(Path(argv[0]))
    if not files:
        sys.exit(f"{argv[0]} lists no source files")
    groups = json.loads(FLOORS.read_text())
    failed = False
    for name, spec in groups.items():
        pattern = re.compile(spec["paths"])
        floor = float(spec["floor"])
        found = hit = matched = 0
        for path, (lf, lh) in files.items():
            if pattern.search(path):
                matched += 1
                found += lf
                hit += lh
        if matched == 0 or found == 0:
            print(f"FAIL {name}: no file matches {spec['paths']!r}")
            failed = True
            continue
        pct = 100.0 * hit / found
        mark = "ok  " if pct >= floor else "FAIL"
        print(f"{mark} {name}: {pct:.2f}% of {found} lines in {matched} files (floor {floor}%)")
        failed |= pct < floor
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
