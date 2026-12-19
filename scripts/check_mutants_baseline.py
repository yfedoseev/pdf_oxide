#!/usr/bin/env python3
"""Missed mutants per file, against a committed baseline that only shrinks.

cargo-mutants writes one line per mutant the tests did not notice to
`mutants.out/missed.txt`, each starting `<file>:<line>:<col>: ...`. This
script counts them per file and compares the counts with
`mutants-baseline.json` at the repository root:

- a file whose count rose above its baseline fails the check (the tests
  stopped noticing a change they noticed before, or new code came in
  untested);
- a file at or under its baseline passes; one that fell is reported, so the
  baseline can be lowered;
- a file the baseline does not list fails too, once the baseline lists any
  file: new code comes with its baseline entry. An empty baseline is the
  starting point, where every file is only reported and the run proposes
  the first baseline.

    check_mutants_baseline.py [--out mutants.out]          check
    check_mutants_baseline.py [--out mutants.out] --write  write the baseline
    check_mutants_baseline.py ... --proposed PATH          also write the
                                                           counts as a
                                                           proposed baseline

The caught/missed totals are printed as a score line for the job summary.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "mutants-baseline.json"


def missed_per_file(out: Path) -> Counter:
    missed = out / "missed.txt"
    if not missed.exists():
        sys.exit(f"{missed} does not exist; the mutants run produced no report")
    counts: Counter = Counter()
    for line in missed.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        path = line.split(":", 1)[0]
        if not path:
            sys.exit(f"unreadable line in {missed}: {line!r}")
        counts[path] += 1
    return counts


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description="Missed mutants per file against the baseline.")
    parser.add_argument("--out", type=Path, default=Path("mutants.out"))
    parser.add_argument("--proposed", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    out, proposed = args.out, args.proposed
    counts = missed_per_file(out)

    caught = count_lines(out / "caught.txt")
    missed = sum(counts.values())
    tested = caught + missed
    score = 100.0 * caught / tested if tested else 0.0
    print(f"mutation score: {score:.1f}% ({caught} caught, {missed} missed)")

    if proposed is not None:
        proposed.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n")

    if args.write:
        BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n")
        print(f"wrote {len(counts)} files to {BASELINE.name}")
        return 0

    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    if not isinstance(baseline, dict) or not all(
        isinstance(v, int) and v >= 0 for v in baseline.values()
    ):
        sys.exit(f"{BASELINE.name} must map file paths to non-negative counts")

    rose = sorted(
        (f, baseline[f], n) for f, n in counts.items() if f in baseline and n > baseline[f]
    )
    fell = sorted((f, n, counts.get(f, 0)) for f, n in baseline.items() if counts.get(f, 0) < n)
    unlisted = sorted((f, n) for f, n in counts.items() if f not in baseline)

    for f, was, now in rose:
        print(f"MORE MISSED: {f}: {was} -> {now}")
    for f, was, now in fell:
        print(f"fewer missed (lower its baseline): {f}: {was} -> {now}")
    for f, n in unlisted:
        mark = "NOT IN THE BASELINE" if baseline else "not in the baseline yet"
        print(f"{mark}: {f}: {n}")
    return 1 if rose or (baseline and unlisted) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
