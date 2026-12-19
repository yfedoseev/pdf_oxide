#!/usr/bin/env python3
"""Check that every language binding answers every document and page read.

    scripts/check_read_parity.py

`src/read_json.rs` lists the reads (`READ_NAMES`) the C ABI answers through
`pdf_document_read_json`, the JNI crate and the Python and WASM modules
through `read_json::read_json`. Each binding wraps a read by passing its name
as a string literal to its read helper (`readJson("three_d", ...)`,
`read_as_python(py, "three_d", ...)`, ...), so a read a binding does not wrap
is a name missing from the read-helper calls of that binding's sources. A
read added in Rust and left out of a binding then fails this check instead of
drifting unnoticed.
"""

import pathlib
import re
import sys


ROOT = pathlib.Path(__file__).resolve().parent.parent

# Binding -> the sources that wrap the reads.
BINDINGS = {
    "python": ["src/python.rs"],
    "wasm": ["src/wasm.rs"],
    "java (and Kotlin, Scala, Clojure)": ["java/src/main/java/fyi/oxide/pdf/PdfDocument.java"],
    "node": ["js/src/index.ts"],
    "go": ["go/reads.go"],
    "csharp": ["csharp/PdfOxide/Core/PdfDocument.cs"],
    "ruby": ["ruby/lib/pdf_oxide/pdf_document.rb"],
    "php": ["php/src/PdfDocument.php"],
    "dart": ["dart/lib/pdf_oxide.dart"],
    "julia": ["julia/src/PdfOxide.jl"],
    "r": ["r/R/pdf_oxide.R"],
    "elixir": ["elixir/lib/pdf_oxide.ex"],
    "cpp": ["cpp/include/pdf_oxide/pdf_oxide.hpp"],
    "swift": ["swift/Sources/PdfOxide/PdfOxide.swift"],
    "objc": ["objc/src/POXPdfOxide.m"],
    "zig": ["zig/lib/pdf_oxide.zig"],
}


def read_names():
    src = (ROOT / "src/read_json.rs").read_text(encoding="utf-8")
    m = re.search(r"pub const READ_NAMES: \[&str; (\d+)\] = \[(.*?)\];", src, re.S)
    if not m:
        sys.exit("src/read_json.rs: READ_NAMES not found")
    names = re.findall(r'"([a-z0-9_]+)"', m.group(2))
    if len(names) != int(m.group(1)):
        sys.exit(f"src/read_json.rs: READ_NAMES declares {m.group(1)} names, lists {len(names)}")
    return names


def main():
    names = read_names()
    failed = False
    for binding, files in BINDINGS.items():
        text = "\n".join((ROOT / f).read_text(encoding="utf-8") for f in files)
        # A wrapper passes the name to the binding's read helper, so only the
        # names quoted on a line that calls a read helper count.
        literals = set()
        for line in text.splitlines():
            m = re.search(r"(?i)read[_a-z]*\s*[(:]", line)
            if m:
                literals.update(re.findall(r"""@?["']([a-z0-9_]+)["']""", line[m.end() :]))
        missing = [n for n in names if n not in literals]
        if missing:
            failed = True
            print(f"{binding}: no wrapper for {', '.join(missing)}")
    if failed:
        print("\nEvery read in src/read_json.rs READ_NAMES must be wrapped by every binding.")
        return 1
    print(f"every binding wraps all {len(names)} document and page reads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
