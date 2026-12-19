#!/usr/bin/env python3
"""Each binding coerces a number to a float with one idiom.

    scripts/check_float_coercion.py

The Elixir and Zig wrappers hand coordinates, sizes and thresholds to native
functions that take floats. Two spellings of the same coercion in one file
invite copy-paste drift, so each codebase keeps one:

* Elixir: `x * 1.0`, with spaces, the literal written `1.0`. Rejected: the
  division forms (`x / 1`, `x/1`, `x / 1.0`, `Kernel./(x, 1)`), a multiplier
  written otherwise (`x*1.0`, `x * 1.00`, `1.0 * x`), `:erlang.float(x)` and
  `x + 0.0`. Code inside string interpolations (`"#{x / 1}"`) is checked; the
  rest of a string, a heredoc and a comment are not. A function capture
  (`&String.trim/1`) is not a division.
* Zig: `@floatFromInt` for an integer and `@floatCast` to narrow a float.
  Rejected: the pre-0.11 builtins (`@intToFloat`, `@floatToInt`) and
  arithmetic coercion (`x * 1.0`, `1.0 * x`, `x + 0.0`).

    scripts/check_float_coercion.py [file ...]   # only these files

Exits non-zero naming each line that uses a rejected spelling.
"""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

# A number literal one: 1, 1.0, 1.00, ...
ONE = r"1(?:\.0+)?(?![\w.])"

ELIXIR = [
    # A division by one. The left operand ends in a word, `)`, `]` or `}`; a
    # capture (`&fun/1`, `&Mod.fun/1`) is removed before this runs.
    (re.compile(rf"[\w)\]}}]\s*/\s*{ONE}"), "`x * 1.0`"),
    (re.compile(r"Kernel\s*\.\s*/\s*\("), "`x * 1.0`"),
    (re.compile(r":erlang\s*\.\s*float\s*\("), "`x * 1.0`"),
    (re.compile(r"\+\s*0\.0+(?![\w.])"), "`x * 1.0`"),
    # The idiom itself, spelled another way.
    (re.compile(r"(?<![\w.])1\.0+\s*\*"), "`x * 1.0` (the operand first)"),
    (re.compile(r"\*\s*1\.0{2,}(?![\w.])"), "`x * 1.0` (the literal `1.0`)"),
    (re.compile(r"\S\*\s*1\.0(?![\w.])|\*(?=1\.0(?![\w.]))"), "`x * 1.0` (with spaces)"),
]

ZIG = [
    (re.compile(r"@intToFloat\b"), "`@floatFromInt`"),
    (re.compile(r"@floatToInt\b"), "`@intFromFloat`"),
    (re.compile(r"\*\s*1\.0+(?![\w.])"), "`@floatFromInt` or `@floatCast`"),
    (re.compile(r"(?<![\w.])1\.0+\s*\*"), "`@floatFromInt` or `@floatCast`"),
    (re.compile(r"\+\s*0\.0+(?![\w.])"), "`@floatFromInt` or `@floatCast`"),
]

CAPTURE = re.compile(r"&\s*(?:[A-Z][\w.]*\.)?[a-z_][\w!?]*\s*/\s*\d+")


def elixir_code(text):
    """Each line's code, with comments, heredocs and string contents blanked
    except the code of `#{...}` interpolations."""
    out, line, i, n = [], [], 0, len(text)
    in_heredoc = in_string = False
    depth = 0  # brace depth inside an interpolation
    while i < n:
        c = text[i]
        if c == "\n":
            out.append("".join(line))
            line = []
            i += 1
            continue
        if depth:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    line.append(" ")
                    i += 1
                    continue
            line.append(c)
            i += 1
            continue
        if in_heredoc or in_string:
            if text.startswith("#{", i):
                depth = 1
                line.append(" ")
                i += 2
                continue
            if c == "\\":
                i += 2
                continue
            if in_heredoc and text.startswith('"""', i):
                in_heredoc = False
                i += 3
                continue
            if in_string and c == '"':
                in_string = False
            i += 1
            continue
        if text.startswith('"""', i):
            in_heredoc = True
            i += 3
            continue
        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "?" and i + 1 < n and text[i + 1] in "\"#'":
            # A character literal (`?"`, `?#`) opens no string or comment.
            line.append("  ")
            i += 2
            continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        line.append(c)
        i += 1
    out.append("".join(line))
    return out


def zig_code(text):
    lines = []
    for raw in text.splitlines():
        raw = re.sub(r'"(?:\\.|[^"\\])*"', '""', raw)
        lines.append(raw.split("//", 1)[0])
    return lines


RULES = [
    ("elixir", ["elixir/lib", "elixir/test", "elixir/examples"], (".ex", ".exs"), ELIXIR),
    ("zig", ["zig/lib", "zig/examples"], (".zig",), ZIG),
]


def scan(path, binding, patterns):
    text = path.read_text(encoding="utf-8")
    raw = text.splitlines()
    code = elixir_code(text) if binding == "elixir" else zig_code(text)
    found = []
    for no, line in enumerate(code, 1):
        if binding == "elixir":
            line = CAPTURE.sub(" ", line)
        for pattern, instead in patterns:
            if pattern.search(line):
                shown = raw[no - 1].strip() if no <= len(raw) else ""
                found.append(f"{path.relative_to(ROOT)}:{no}: coerce with {instead}: {shown}")
                break
    return found


def main(argv):
    found = []
    scanned = 0
    targets = {Path(a).resolve() for a in argv}
    for binding, dirs, suffixes, patterns in RULES:
        for rel in dirs:
            base = ROOT / rel
            if not base.is_dir():
                sys.exit(f"check_float_coercion: {rel} does not exist; update RULES")
            for path in sorted(base.rglob("*")):
                if not path.is_file() or not path.name.endswith(suffixes):
                    continue
                if targets and path.resolve() not in targets:
                    continue
                scanned += 1
                found += scan(path, binding, patterns)
    if targets and scanned != len(targets):
        sys.exit("check_float_coercion: a file given is not an Elixir or Zig binding source")
    if found:
        print("float coercion written in a second idiom:\n  " + "\n  ".join(found))
        return 1
    print(f"the Elixir and Zig bindings coerce to float with one idiom each ({scanned} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
