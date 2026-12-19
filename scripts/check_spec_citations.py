#!/usr/bin/env python3
"""Every ISO 32000-1 clause a source comment cites must exist in the vendored spec.

A fabricated citation is worse than no citation: it looks authoritative, so the
next reader treats the surrounding logic as spec-mandated and works around it
instead of questioning it. That is not hypothetical here — `font_dict.rs` carried

    // Per PDF Spec ISO 32000-1:2008 Section 9.7.6.3:
    // "Type0 fonts REQUIRE ToUnicode CMaps for proper character mapping"

where the quoted sentence appears nowhere in the spec, §9.7.6.3 is *Handling
Undefined Characters*, and the requirement is invented — §9.10.2 lists ToUnicode
as one of several methods and obliges only Tagged PDF. The same release found a
`Table 5.20` (a PDF Reference 1.7 number, absent from ISO 32000-1) and two
mis-numbered inline-image tables.

Scope, and the limits are deliberate:

* Only lines that name ISO 32000 / "PDF Spec" / `pdf.md` are considered, so a
  clause number belonging to another standard (FIPS, an RFC, an internal design
  note) is not mistaken for a PDF one.
* Table **titles** are not checked: only 323 of the spec's 370 table headings
  survived the markdown conversion, so a missing one would fail on the
  conversion rather than on the citation. A *dotted* table number is checked,
  though — `Table 3.7` is PDF Reference 1.7 numbering, and ISO 32000-1 numbers
  its tables 1..370 with no dot, so the form alone settles it with no lookup
  and no false positives. That is how `object.rs` was still citing PDF
  Reference's number for the LZW/Flate parameters (ISO 32000-1 Table 8).
* Lines naming ISO 32000-2 are skipped — that is a different document and is
  not vendored.

This is the mechanical half. It cannot tell whether a paraphrase is faithful;
quoting the sentence relied on is what makes that reviewable, and is the
convention the rest of the codebase follows.

Exit status 1 if any citation names a clause the spec does not contain.

Usage: `check_spec_citations.py [SRC_ROOT]`. `SRC_ROOT` defaults to the
repository's own `src/`; passing another directory is what lets
`tests/every_spec_citation_names_a_real_clause.rs` drive this same code over a
tree it builds itself, so the check is exercised against a *known* fabricated
citation rather than only against a tree that is expected to be clean. A gate
that has never been seen to fail is not known to work.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs" / "spec" / "pdf.md"

CITES_PDF_SPEC = re.compile(r"ISO\s*32000|PDF\s*Spec|pdf\.md", re.I)
ISO_2 = re.compile(r"ISO\s*32000-2")
CLAUSE = re.compile(r"§\s*(\d+(?:\.\d+)+)|\bSection\s+(\d+(?:\.\d+)+)")
# ISO 32000-1's tables are numbered 1..370, flat. A dotted number is PDF
# Reference 1.7's scheme (`Table 3.7`), which this document does not use.
DOTTED_TABLE = re.compile(r"\bTable\s+(\d+\.\d+)")

# `**9.10.1** **General**` and `**9.10 Extraction of Text Content**` are both
# clause headings in this conversion.
HEADING = re.compile(r"^\*\*(\d+(?:\.\d+)+)(?:\*\*|\s)", re.M)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1:
        print(f"usage: {Path(sys.argv[0]).name} [SRC_ROOT]", file=sys.stderr)
        return 2
    src_root = Path(argv[0]).resolve() if argv else ROOT / "src"
    if not src_root.is_dir():
        print(f"no such source directory: {src_root}", file=sys.stderr)
        return 2

    if not SPEC.exists():
        print(f"spec not found at {SPEC}; skipping", file=sys.stderr)
        return 0

    text = SPEC.read_text(encoding="utf-8", errors="replace")
    clauses = set(HEADING.findall(text))
    # A parent clause is cited even when only its children have headings.
    for c in list(clauses):
        parts = c.split(".")
        for i in range(2, len(parts)):
            clauses.add(".".join(parts[:i]))
    if len(clauses) < 100:
        print(f"only indexed {len(clauses)} clauses; refusing to report failures", file=sys.stderr)
        return 0

    problems: list[str] = []
    for path in sorted(src_root.rglob("*.rs")):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            stripped = line.strip()
            if not stripped.startswith("//"):
                continue
            if not CITES_PDF_SPEC.search(line) or ISO_2.search(line):
                continue
            try:
                shown = path.relative_to(ROOT)
            except ValueError:
                # A caller-supplied root outside the repository.
                shown = path

            for m in CLAUSE.finditer(line):
                clause = m.group(1) or m.group(2)
                if clause not in clauses:
                    problems.append(
                        f"{shown}:{lineno}: cites §{clause}, which ISO 32000-1 does not have"
                    )
            for m in DOTTED_TABLE.finditer(line):
                problems.append(
                    f"{shown}:{lineno}: cites Table {m.group(1)}, and ISO "
                    "32000-1 numbers its tables 1..370 with no dot — that is "
                    "PDF Reference 1.7's numbering"
                )

    if problems:
        print("Spec citations naming a clause the vendored spec does not contain:\n")
        for p in problems:
            print(f"  {p}")
        print(
            "\nCheck the number against docs/spec/pdf.md. If the clause is only in "
            "ISO 32000-2, name that document in the comment — this check skips such lines."
        )
        return 1

    print(f"OK: every cited ISO 32000-1 clause exists ({len(clauses)} indexed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
