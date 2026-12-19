#!/usr/bin/env python3
"""Rust test functions and integration test files are named `test_...`.

A test function (`#[test]`, `#[tokio::test]`, `#[wasm_bindgen_test]`) in
`src/` or `tests/` must have a name starting with `test_`, and so must each
integration test file `tests/<name>.rs`. The names that predate the rule are
listed in `scripts/test_names_allowlist.txt`, one per line: a function as
`<file>::<name>`, a file as `<file>`. The check fails on a name that breaks
the rule and is not listed, and on a listed name that no longer breaks it
(renamed or removed), so the list only shrinks.

    check_test_names.py            check
    check_test_names.py --write    rewrite the allowlist from the tree
"""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = ROOT / "scripts" / "test_names_allowlist.txt"

TEST_FN = re.compile(
    r"#\[(?:test|tokio::test[^\]]*|wasm_bindgen_test(?:::wasm_bindgen_test)?)\]"
    r"\s*(?:#\[[^\]]*\]\s*|//[^\n]*\n\s*)*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)"
)


def violations():
    found = set()
    for path in sorted(list((ROOT / "src").rglob("*.rs")) + list((ROOT / "tests").rglob("*.rs"))):
        rel = path.relative_to(ROOT).as_posix()
        for m in TEST_FN.finditer(path.read_text(errors="replace")):
            if not m.group(1).startswith("test_"):
                found.add(f"{rel}::{m.group(1)}")
    for path in sorted((ROOT / "tests").glob("*.rs")):
        if not path.stem.startswith("test_"):
            found.add(path.relative_to(ROOT).as_posix())
    return found


def main():
    found = violations()
    if not found and not ALLOWLIST.exists():
        sys.exit("found no test at all; the scan is broken")
    if "--write" in sys.argv:
        ALLOWLIST.write_text(
            "# Test names that predate the `test_` rule (scripts/check_test_names.py).\n"
            "# Rename one and remove its line; never add a line.\n"
            + "".join(f"{n}\n" for n in sorted(found))
        )
        print(f"wrote {len(found)} names")
        return 0
    text = ALLOWLIST.read_text() if ALLOWLIST.exists() else ""
    listed = {
        line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")
    }
    new = sorted(found - listed)
    stale = sorted(listed - found)
    if new:
        print("test names that do not start with `test_`:\n  " + "\n  ".join(new))
    if stale:
        print(
            "allowlisted names that now follow the rule or are gone; remove them from "
            "scripts/test_names_allowlist.txt:\n  " + "\n  ".join(stale)
        )
    if new or stale:
        return 1
    print(f"test names follow the rule ({len(listed)} older names listed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
