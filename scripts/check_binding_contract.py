#!/usr/bin/env python3
"""Check the Rust, Python and Node surfaces against docs/BINDING_API_CONTRACT.md.

    scripts/check_binding_contract.py

The contract lists its stems in tables whose header is `| stem | signature`,
and spells each stem per surface in the table under "Spellings checked in CI"
(`| stem | Rust | Python | Node | note |`). This check fails when

* a stem of the stem tables has no row in the spelling table, or the
  spelling table has a row for a stem the contract does not list, or
* a surface does not define the spelling its row gives (a cell of `—` is a
  stem that surface answers another way; the row's note says how).

So a stem added to the contract must be spelled for every checked surface,
and a method renamed or removed in one of them fails here instead of leaving
the document describing an API that no longer exists. The other bindings
follow the casing table and are checked by their own suites.
"""

import pathlib
import re
import sys


ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "docs/BINDING_API_CONTRACT.md"

# Surface -> (sources, the headers of the blocks that hold the document,
# builder and page methods, patterns that define a name; `{n}` is the name).
# Only those blocks are searched, so a method of the same name on another
# type does not stand in for a missing one. A block runs from its header to
# the first line that is a lone `}` at the start of the line.
SURFACES = {
    "Rust": (
        ["src/document.rs", "src/api/pdf_builder.rs"],
        ["impl PdfDocument {", "impl Pdf {"],
        [r"^\s*pub fn {n}\b"],
    ),
    "Python": (
        ["src/python.rs"],
        ["impl PyPdfDocument {", "impl PyPdf {", "impl PyDocPage {"],
        [r"^\s*fn {n}\s*[<(]", r'#\[pyo3\(name = "{n}"\)\]', r"#\[getter\({n}\)\]"],
    ),
    "Node": (
        ["js/src/index.ts"],
        ["class PdfDocumentImpl {", "class PdfImpl {", "class Page {"],
        [r"^\s+(?:static\s+)?(?:async\s+)?{n}\s*\(", r"^\s+get {n}\s*\("],
    ),
}


def blocks(text, headers):
    """The lines of every top-level block whose header line is one of `headers`."""
    out, inside = [], False
    for line in text.splitlines():
        if not inside and line.strip() in headers and not line.startswith((" ", "\t")):
            inside = True
            continue
        if inside:
            if line.rstrip() == "}":
                inside = False
            else:
                out.append(line)
    return "\n".join(out)


def table_rows(lines, start):
    """The cells of the Markdown table whose header is lines[start]."""
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def unquote(cell):
    m = re.fullmatch(r"`([^`]+)`", cell)
    return m.group(1) if m else None


def main():
    lines = CONTRACT.read_text(encoding="utf-8").splitlines()
    stems, spelled, header = [], {}, None
    for i, line in enumerate(lines):
        if line.startswith("| stem | signature"):
            for row in table_rows(lines, i):
                stem = unquote(row[0])
                if stem and stem not in stems:
                    stems.append(stem)
        elif line.startswith("| stem | Rust | Python | Node |"):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            for row in table_rows(lines, i):
                stem = unquote(row[0])
                if stem:
                    spelled[stem] = dict(zip(header[1:4], row[1:4], strict=False))
    if not stems or header is None:
        sys.exit(f"{CONTRACT}: the stem tables or the spelling table were not found")

    failures = []
    for stem in stems:
        if stem not in spelled:
            failures.append(f"`{stem}` has no row in the spelling table")
    for stem in spelled:
        if stem not in stems:
            failures.append(f"the spelling table spells `{stem}`, which no stem table lists")

    sources = {
        name: blocks("\n".join((ROOT / f).read_text(encoding="utf-8") for f in files), headers)
        for name, (files, headers, _) in SURFACES.items()
    }
    for name, text in sources.items():
        if not text:
            failures.append(f"{name}: none of the blocks {SURFACES[name][1]} were found")
    for stem, cells in spelled.items():
        for surface, cell in cells.items():
            if cell == "—":
                continue
            name = unquote(cell)
            if name is None:
                failures.append(f"`{stem}`: the {surface} cell {cell!r} is not a `name` or —")
                continue
            patterns = SURFACES[surface][2]
            if not any(
                re.search(p.format(n=re.escape(name)), sources[surface], re.M) for p in patterns
            ):
                files = ", ".join(SURFACES[surface][0])
                failures.append(f"`{stem}`: {surface} does not define `{name}` ({files})")

    for failure in failures:
        print(f"binding contract: {failure}", file=sys.stderr)
    if failures:
        sys.exit(1)
    print(
        f"the Rust, Python and Node surfaces define all {len(stems)} contract stems "
        "as the contract spells them"
    )


if __name__ == "__main__":
    main()
