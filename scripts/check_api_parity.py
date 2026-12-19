#!/usr/bin/env python3
"""Hold every binding's exposed API to the manifest of what it exposed before.

    scripts/check_api_parity.py                    # check the tree against the manifest
    scripts/check_api_parity.py --against REF      # also against the manifest at a git ref
    scripts/check_api_parity.py --update           # rewrite the names after a deliberate change

`binding-api-manifest.json` records, for every binding, the names it exposes,
read mechanically from its sources:

* `<binding>:symbols` — the C ABI functions a C-ABI binding declares or calls
  (the extractors of scripts/check_binding_symbols.py), measured against the
  exports of src/ffi.rs;
* `<binding>:methods` — the methods or functions it exposes to its users:
  `pub fn` on the Rust document and builder types, `#[pymethods]`, the
  TypeScript classes, `#[wasm_bindgen]` items, the JNI natives, the public
  methods of the Java, Kotlin, Scala, C#, PHP, Ruby, Go, Swift, Zig, Elixir
  and Objective-C wrappers, Clojure `defn`s, the Julia and R exports.

It also records a coverage tier per binding. A `full` binding binds the C ABI
as a whole and declares `floor_percent`, the least share of the C exports its
`symbols` surface must bind. A `partial` binding states in `scope` the subset
it means to expose; its recorded names are that subset. Either tier may carry
`floor_percent`.

The check fails when

* a recorded name is no longer exposed and is not listed under the surface's
  `removed` with a reason (a method that disappears is a breaking change);
* a name is exposed that the manifest does not record (`--update` records it,
  so the next removal of it is caught);
* a binding binds less than its `floor_percent` of the C exports, or a
  `partial` binding has no `scope`;
* with `--against REF`: a name the sources at REF expose (read by the same
  extractors from `git archive REF`, not taken from REF's manifest) is gone
  without a `removed` entry, or, when REF has a manifest, a tier is weakened
  from `full` to `partial` or a floor is lowered. CI passes the pull
  request's base, and on a push the commit before it, so neither a change
  that removes a method and reruns `--update` nor a direct push can drop a
  name unnoticed;
* the manifest spells names in another format than the extractors.

It warns (and does not fail) for each C export that is new since the manifest
was written and that a `full` binding does not bind yet; the floors are
measured over the exports the manifest records, so a new core function warns
until `--update` records it. `--update` rewrites the names and the export
list and keeps tiers, scopes and `removed`. Floors are set by hand: every
`full` C-ABI binding is held to 75 %, a `partial` one to the floor it declares;
raise one when the binding's coverage has risen, never lower one to pass.
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_NAME = "binding-api-manifest.json"
MANIFEST = ROOT / MANIFEST_NAME
# Bumped when the spelling of recorded names changes (2: Java, C#, Kotlin,
# Scala, Clojure, Julia and R keyed by type and arity, Swift by labels,
# Objective-C by class and whole selector).
NAME_FORMAT = 2
# The trees the extractors read, archived from a git ref for `--against`.
SOURCE_DIRS = (
    "src",
    "include",
    "pdf_oxide_jni",
    "go",
    "js",
    "java",
    "kotlin",
    "scala",
    "clojure",
    "csharp",
    "php",
    "ruby",
    "swift",
    "zig",
    "elixir",
    "objc",
    "julia",
    "r",
    "dart",
    "cpp",
    "scripts",
)


def load_symbols_module():
    spec = importlib.util.spec_from_file_location(
        "check_binding_symbols", ROOT / "scripts/check_binding_symbols.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(rel):
    path = ROOT / rel
    if not path.is_file():
        sys.exit(f"check_api_parity: {rel} does not exist; update the extractor that reads it")
    return path.read_text(encoding="utf-8", errors="replace")


def files(rel_dir, suffix, exclude=()):
    base = ROOT / rel_dir
    if not base.is_dir():
        sys.exit(f"check_api_parity: {rel_dir} does not exist; update the extractor that reads it")
    out = []
    for path in sorted(base.rglob(f"*{suffix}")):
        rel = path.relative_to(ROOT).as_posix()
        if path.is_file() and not any(re.search(x, rel) for x in exclude):
            out.append(path)
    return out


def top_level_blocks(text, header):
    """(name, body lines) of each block opened at column 0 by a line matching
    `header` (group 1 is the name) and closed by a lone `}` at column 0."""
    out, name, body = [], None, []
    for line in text.splitlines():
        if name is None:
            m = re.match(header, line)
            if m and line.rstrip().endswith("{"):
                name, body = m.group(1), []
            continue
        if line.rstrip() == "}":
            out.append((name, body))
            name = None
        else:
            body.append(line)
    return out


# ---------------------------------------------------------------- methods


def rust_methods():
    names = set()
    for path in files("src", ".rs"):
        text = path.read_text(encoding="utf-8", errors="replace")
        is_api = "/src/api/" in path.as_posix()
        header = r"impl(?:<[^>]*>)? (\w+)(?:<[^>]*>)? \{" if is_api else r"impl (PdfDocument) \{"
        for typ, body in top_level_blocks(text, header):
            for line in body:
                m = re.match(r"\s{4}pub (?:const )?(?:async )?(?:unsafe )?fn (\w+)", line)
                if m:
                    names.add(f"{typ}.{m.group(1)}")
    return names


def python_methods():
    names, cls, pending, inside = set(), None, None, False
    lines = read("src/python.rs").splitlines()
    for i, line in enumerate(lines):
        if not inside:
            if line.startswith("#[pymethods]"):
                for nxt in lines[i + 1 : i + 4]:
                    m = re.match(r"impl (\w+) \{", nxt)
                    if m:
                        cls, inside, pending = m.group(1), True, None
                        break
            continue
        if line.rstrip() == "}":
            inside = False
            continue
        m = re.search(r'#\[pyo3\(name = "(\w+)"', line)
        if m:
            pending = m.group(1)
        m = re.search(r"#\[getter\((\w+)\)\]", line)
        if m:
            pending = m.group(1)
        m = re.match(r"\s{4}(?:pub )?fn (\w+)\s*[<(]", line)
        if m:
            name = pending or m.group(1)
            names.add(f"{cls}.{name}")
            pending = None
    return names


def node_methods():
    names = set()
    for path in files("js/src", ".ts", exclude=(r"/tests?/", r"\.d\.ts$", r"/types/")):
        text = path.read_text(encoding="utf-8", errors="replace")
        cls = None
        for line in text.splitlines():
            m = re.match(r"(?:export )?(?:default )?(?:abstract )?class (\w+)", line)
            if m:
                cls = m.group(1)
                continue
            if line.startswith("}"):
                cls = None
                continue
            if cls is None:
                m = re.match(r"export (?:async )?function (\w+)", line)
                if m:
                    names.add(m.group(1))
                continue
            m = re.match(
                r"  (?:public )?(?:static )?(?:async )?(?:get |set )?([A-Za-z_]\w*)\s*[(<]", line
            )
            if m and m.group(1) not in ("constructor", "if", "for", "while", "switch", "return"):
                names.add(f"{cls}.{m.group(1)}")
    return names


def wasm_methods():
    names, cls = set(), None
    lines = read("src/wasm.rs").splitlines()
    exported_impl = False
    pending = None
    for i, line in enumerate(lines):
        m = re.match(r"impl (\w+) \{", line)
        if m:
            back = "\n".join(lines[max(0, i - 3) : i])
            exported_impl = "wasm_bindgen" in back
            cls = m.group(1)
            continue
        if line.rstrip() == "}":
            cls, exported_impl = None, False
            continue
        m = re.search(r'js_name\s*=\s*"?(\w+)"?', line)
        if m:
            pending = m.group(1)
        if re.search(r"wasm_bindgen\(getter(?:\s*=\s*(\w+))?", line):
            g = re.search(r"getter\s*=\s*(\w+)", line)
            pending = g.group(1) if g else pending
        m = re.match(r"(\s*)pub fn (\w+)", line)
        if m:
            if cls is None:
                back = "\n".join(lines[max(0, i - 4) : i])
                if "wasm_bindgen" in back:
                    names.add(pending or m.group(2))
            elif exported_impl:
                names.add(f"{cls}.{pending or m.group(2)}")
            pending = None
    return names


def jni_methods():
    names = set()
    for path in files("pdf_oxide_jni/src", ".rs"):
        names |= set(re.findall(r'extern "system" fn (Java_\w+)', path.read_text(encoding="utf-8")))
    return names


def strip_c_comments(text):
    """Comments blanked to spaces, so offsets and line numbers are kept."""
    return re.sub(
        r"/\*.*?\*/|//[^\n]*", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S
    )


def closing(text, start, open_ch, close_ch):
    """Index of the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def params(text, open_idx):
    """The top-level parameters of the list whose `(` is at `open_idx`."""
    inner = text[open_idx + 1 : closing(text, open_idx, "(", ")")]
    if not inner.strip():
        return []
    out, depth, cur = [], 0, ""
    for ch in inner:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return out


def required(plist):
    """The parameters without a default value (`x = 1`, `x: Int = 1`): adding
    a defaulted parameter keeps every existing call working, so it does not
    make a new name."""
    return [p for p in plist if not re.search(r"(?<![=!<>])=(?![=>])", p)]


def type_scopes(text, decl):
    """(start, end, name) of each type body: a match of `decl` (group 1 the
    name) followed by `{` before any `;`."""
    out = []
    for m in re.finditer(decl, text):
        brace, semi = text.find("{", m.end()), text.find(";", m.end())
        if brace < 0 or (0 <= semi < brace):
            continue
        out.append((brace, closing(text, brace, "{", "}"), m.group(1)))
    return out


def enclosing(scopes, pos):
    inside = [s for s in scopes if s[0] < pos < s[1]]
    return max(inside, key=lambda s: s[0])[2] if inside else None


def java_methods():
    """`Type.method/arity`: overloads that differ in arity are kept apart."""
    names = set()
    sig = re.compile(r"(?m)^\s+(?:public|protected)\s+(?:[\w<>\[\],.?@ ]+\s+)?(\w+)\s*\(")
    for path in files("java/src/main/java", ".java"):
        text = strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
        scopes = type_scopes(text, r"\b(?:class|interface|enum|record)\s+(\w+)")
        for m in sig.finditer(text):
            if m.group(1) in ("if", "for", "while", "switch", "return", "new"):
                continue
            typ = enclosing(scopes, m.start()) or path.stem
            names.add(f"{typ}.{m.group(1)}/{len(params(text, m.end() - 1))}")
    return names


def kotlin_methods():
    """`Receiver.fun/arity` for an extension, `Type.fun/arity` for a member."""
    names = set()
    sig = re.compile(
        r"(?m)^\s*((?:[\w@]+\s+)*)fun\s+(?:<[^>]*>\s*)?(?:([\w.]+(?:<[^>]*>)?\??)\.)?(\w+)\s*\("
    )
    for path in files("kotlin/src/main/kotlin", ".kt", exclude=(r"/examples/",)):
        text = strip_c_comments(path.read_text(encoding="utf-8"))
        scopes = type_scopes(text, r"\b(?:class|object|interface)\s+(\w+)")
        for m in sig.finditer(text):
            if re.search(r"\b(private|internal|protected)\b", m.group(1)):
                continue
            receiver = re.sub(r"<.*|\?", "", m.group(2) or "")
            typ = receiver or enclosing(scopes, m.start()) or path.stem
            names.add(f"{typ}.{m.group(3)}/{len(required(params(text, m.end() - 1)))}")
    return names


def scala_methods():
    """`Type.def/arity` (the first parameter list; none is arity 0). A def in
    a Scala 3 `extension (x: T)` block is `T.def`; elsewhere the enclosing
    class, object or trait names it."""
    names = set()
    ext = re.compile(r"extension\s*(?:\[[^\]]*\])?\s*\(\s*\w+\s*:\s*([\w.]+)")
    sig = re.compile(r"((?:[\w\[\]]+\s+)*)def\s+(\w+)\s*(?:\[[^\]]*\])?\s*(\()?")
    for path in files("scala/src/main/scala", ".scala", exclude=(r"/examples/",)):
        text = strip_c_comments(path.read_text(encoding="utf-8"))
        scopes = type_scopes(text, r"\b(?:class|object|trait)\s+(\w+)")
        receiver, offset = None, 0
        for line in text.splitlines(keepends=True):
            if line.strip() and not line[0].isspace():
                m = ext.match(line)
                receiver = re.sub(r"\[.*", "", m.group(1)) if m else None
            for m in sig.finditer(line):
                if line[: m.start()].strip() and not ext.match(line):
                    continue
                if re.search(r"\b(private|protected)\b", m.group(1)):
                    continue
                pos = offset + m.end() - 1
                arity = len(required(params(text, pos))) if m.group(3) else 0
                typ = receiver or enclosing(scopes, offset + m.start()) or path.stem
                names.add(f"{typ}.{m.group(2)}/{arity}")
            offset += len(line)
    return names


def clojure_methods():
    """`namespace/name/arity`, one per arity of a multi-arity `defn`
    (`/N+` for a variadic one)."""
    text = read("clojure/src/pdf_oxide/core.clj")
    ns = re.search(r"\(ns\s+([\w.\-]+)", text)
    if not ns:
        sys.exit("check_api_parity: clojure/src/pdf_oxide/core.clj has no (ns ...)")
    names = set()
    for m in re.finditer(r"(?m)^\(defn\s+([^\s\[(]+)", text):
        i = m.end()
        # Skip a return-type hint, a docstring and an attribute map.
        while True:
            while i < len(text) and text[i].isspace():
                i += 1
            if text.startswith("^", i):
                i = re.match(r"\^[\w.\-]+", text[i:]).end() + i
            elif text.startswith('"', i):
                i = re.match(r'"(?:\\.|[^"\\])*"', text[i:], re.S).end() + i
            elif text.startswith("{", i):
                i = closing(text, i, "{", "}") + 1
            else:
                break
        vectors = []
        if text.startswith("[", i):
            vectors.append(text[i + 1 : closing(text, i, "[", "]")])
        else:
            # Each arity is a top-level form of the defn: `([args] body)`,
            # its vector optionally preceded by a return-type hint.
            end = closing(text, m.start(), "(", ")")
            j = i
            while j < end:
                if text[j] == "(":
                    k = j + 1
                    while k < end and text[k].isspace():
                        k += 1
                    hint = re.match(r"\^[\w.\-]+\s*", text[k:end])
                    if hint:
                        k += hint.end()
                    if text.startswith("[", k):
                        vectors.append(text[k + 1 : closing(text, k, "[", "]")])
                    j = closing(text, j, "(", ")") + 1
                elif text[j] == "[":
                    j = closing(text, j, "[", "]") + 1
                elif text[j] == "{":
                    j = closing(text, j, "{", "}") + 1
                else:
                    j += 1
        for vec in vectors:
            flat = re.sub(r"\^[\w.\-]+", " ", vec)
            depth, items, cur = 0, [], ""
            for ch in flat + " ":
                if ch in "[{(":
                    depth += 1
                elif ch in "]})":
                    depth -= 1
                if ch.isspace() and depth == 0:
                    if cur:
                        items.append(cur)
                    cur = ""
                else:
                    cur += ch
            variadic = "&" in items
            fixed = items.index("&") if variadic else len(items)
            names.add(f"{ns.group(1)}/{m.group(1)}/{fixed}{'+' if variadic else ''}")
    return names


def csharp_methods():
    """`Type.Method/arity`: overloads that differ in arity are kept apart."""
    names = set()
    sig = re.compile(
        r"(?m)^\s+public\s+(?:(?:static|override|virtual|async|sealed|new|unsafe|readonly)\s+)*"
        r"[\w<>\[\],.?() ]*?\b(\w+)\s*(?:<[^>]*>)?\s*\("
    )
    for path in files("csharp/PdfOxide", ".cs", exclude=(r"/Internal/", r"/obj/", r"/bin/")):
        text = strip_c_comments(path.read_text(encoding="utf-8", errors="replace"))
        scopes = type_scopes(text, r"\b(?:class|struct|interface|record|enum)\s+(\w+)")
        for m in sig.finditer(text):
            typ = enclosing(scopes, m.start()) or path.stem
            names.add(f"{typ}.{m.group(1)}/{len(required(params(text, m.end() - 1)))}")
    return names


def php_methods():
    names = set()
    for path in files("php/src", ".php", exclude=(r"/FFI/",)):
        for m in re.finditer(
            r"(?m)^\s*(?:final\s+)?public\s+(?:static\s+)?function\s+(\w+)\s*\(",
            path.read_text(encoding="utf-8", errors="replace"),
        ):
            names.add(f"{path.stem}.{m.group(1)}")
    return names


def ruby_methods():
    names = set()
    for path in files("ruby/lib", ".rb", exclude=(r"/ffi/",)):
        private_at = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            indent = len(line) - len(line.lstrip())
            stripped = line.strip()
            if re.match(r"(class|module)\b", stripped):
                private_at = None
                continue
            if stripped in ("private", "protected"):
                private_at = indent
                continue
            if private_at is not None and stripped == "end" and indent < private_at:
                private_at = None
                continue
            m = re.match(r"def\s+((?:self\.)?[\w?!=]+)", stripped)
            if m and private_at is None:
                names.add(f"{path.stem}.{m.group(1)}")
    return names


def go_methods():
    names = set()
    for path in files("go", ".go", exclude=(r"_test\.go$", r"^go/examples/", r"/internal/")):
        for m in re.finditer(
            r"(?m)^func\s+(?:\(\s*\w*\s*\*?(\w+)(?:\[[^\]]*\])?\s*\)\s*)?([A-Z]\w*)\s*[\[(]",
            path.read_text(encoding="utf-8"),
        ):
            names.add(f"{m.group(1)}.{m.group(2)}" if m.group(1) else m.group(2))
    return names


def swift_methods():
    """`Type.name(label:label:)`: Swift tells overloads apart by their
    argument labels."""
    names = set()
    sig = re.compile(
        r"(?m)^\s*public\s+(?:(?:static|final|override|class|mutating)\s+)*func\s+(\w+)\s*(?:<[^>]*>)?\s*\("
    )
    for path in files("swift/Sources/PdfOxide", ".swift"):
        text = strip_c_comments(path.read_text(encoding="utf-8"))
        scopes = type_scopes(text, r"\b(?:class|struct|enum|extension|protocol|actor)\s+(\w+)")
        for m in sig.finditer(text):
            labels = "".join(
                p.split(":")[0].split()[0] + ":" for p in required(params(text, m.end() - 1))
            )
            typ = enclosing(scopes, m.start()) or path.stem
            names.add(f"{typ}.{m.group(1)}({labels})")
    return names


def zig_methods():
    names, struct = set(), None
    for line in read("zig/lib/pdf_oxide.zig").splitlines():
        m = re.match(r"pub const (\w+) = (?:extern |packed )?struct\b", line)
        if m:
            struct = m.group(1)
            continue
        if line.startswith("};"):
            struct = None
            continue
        m = re.match(r"(\s*)pub fn (\w+)\s*\(", line)
        if m:
            names.add(f"{struct}.{m.group(2)}" if struct and m.group(1) else m.group(2))
    return names


def elixir_methods():
    names = set()
    for path in files("elixir/lib", ".ex"):
        stack = []  # (indent, module) of the enclosing defmodules
        for line in path.read_text(encoding="utf-8").splitlines():
            indent = len(line) - len(line.lstrip())
            if stack and line.strip() == "end" and indent == stack[-1][0]:
                stack.pop()
                continue
            m = re.match(r"(\s*)defmodule\s+([\w.]+)", line)
            if m:
                stack.append((len(m.group(1)), m.group(2)))
                continue
            m = re.match(r"\s*def\s+([a-z_]\w*[?!]?)", line)
            if m and stack:
                names.add(f"{stack[-1][1]}.{m.group(1)}")
    return names


def objc_methods():
    """`Class.selector` (the whole selector, `openPath:error:`)."""
    text = strip_c_comments(read("objc/include/POXPdfOxide.h"))
    names = set()
    for block in re.finditer(r"@interface\s+(\w+)(.*?)@end", text, re.S):
        for m in re.finditer(r"(?m)^[-+]\s*\([^)]*\)\s*([^;]+);", block.group(2)):
            sig = re.split(r"\s+(?:NS_\w+|API_\w+|__attribute__|DEPRECATED\w*)", m.group(1))[0]
            parts = re.findall(r"(\w+)\s*:", sig)
            selector = "".join(p + ":" for p in parts) if parts else sig.split()[0]
            names.add(f"{block.group(1)}.{selector}")
    return names


def julia_methods():
    """An exported function as `Type.name/arity` (the first argument's
    declared type; untyped is `name/arity`), one per method; an exported
    name defined by no function (a type or constant) as itself."""
    text = read("julia/src/PdfOxide.jl")
    exported = set()
    # An export statement continues onto the next line while a line of it
    # ends in a comma, as the formatter wraps a long list.
    for m in re.finditer(r"(?m)^export\s+((?:[^\n#]*(?:#[^\n]*)?,[ \t]*(?:#[^\n]*)?\n)*.*)$", text):
        for line in m.group(1).split("\n"):
            exported |= {n.strip() for n in line.split("#")[0].split(",") if n.strip()}
    names, defined = set(), set()
    for m in re.finditer(r"(?m)^(?:function\s+)?([A-Za-z_][\w!]*)\s*(?:\{[^}]*\})?\s*\(", text):
        name = m.group(1)
        if name not in exported:
            continue
        line_end = text.find("\n", m.end())
        rest = text[m.end() - 1 : line_end if line_end >= 0 else len(text)]
        if not (m.group(0).startswith("function") or re.search(r"\)\s*(?:::[^=]+)?=(?!=)", rest)):
            continue
        # Positional parameters end at the `;` that opens the keywords; the
        # formatter's trailing comma after the last keyword is no parameter.
        args = []
        for a in params(text, m.end() - 1):
            head = a.split(";")[0].strip()
            if head:
                args.append(head)
            if ";" in a:
                break
        args = required(args)
        first = re.search(r"::\s*([\w.]+)", args[0]) if args else None
        typ = f"{first.group(1)}." if first else ""
        names.add(f"{typ}{name}/{len(args)}")
        defined.add(name)
    return names | (exported - defined)


def r_methods():
    """`pdfoxide::name/arity` for each exported function."""
    exported = set()
    for m in re.finditer(r"(?m)^export\(([^)]*)\)", read("r/NAMESPACE")):
        exported |= {n.strip() for n in m.group(1).split(",") if n.strip()}
    arity = {}
    for path in files("r/R", ".R"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"(?m)^([\w.]+)\s*<-\s*function\s*\(", text):
            arity[m.group(1)] = len(required(params(text, m.end() - 1)))
    missing = sorted(exported - set(arity))
    if missing:
        sys.exit(f"check_api_parity: r/NAMESPACE exports {missing[:5]}, defined in no r/R file")
    return {f"pdfoxide::{n}/{arity[n]}" for n in exported}


METHODS = {
    "rust": rust_methods,
    "python": python_methods,
    "node": node_methods,
    "wasm": wasm_methods,
    "jni": jni_methods,
    "java": java_methods,
    "kotlin": kotlin_methods,
    "scala": scala_methods,
    "clojure": clojure_methods,
    "csharp": csharp_methods,
    "php": php_methods,
    "ruby": ruby_methods,
    "go": go_methods,
    "swift": swift_methods,
    "zig": zig_methods,
    "elixir": elixir_methods,
    "objc": objc_methods,
    "julia": julia_methods,
    "r": r_methods,
}


def current_surfaces(sym):
    exports = sym.exported()
    surfaces = {}
    for name, extract in sym.BINDINGS.items():
        surfaces[f"{name}:symbols"] = sorted(extract() & exports)
    for name, extract in METHODS.items():
        found = extract()
        if not found:
            sys.exit(
                f"check_api_parity: the {name} extractor found nothing; it no longer "
                "matches that binding's sources"
            )
        surfaces[f"{name}:methods"] = sorted(found)
    return sorted(exports), surfaces


def binding_of(surface):
    return surface.split(":", 1)[0]


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True)


def surfaces_at(ref):
    """The exports and surfaces the current extractors read from the sources
    at `ref`, so the base is what the code exposed there, not what a manifest
    says it did."""
    global ROOT
    # Not `git archive`: .gitattributes marks binding trees export-ignore.
    listed = git("ls-tree", "-r", "-z", "--name-only", ref, "--", *SOURCE_DIRS).stdout
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index)}
        subprocess.run(["git", "-C", str(ROOT), "read-tree", ref], check=True, env=env)
        subprocess.run(
            ["git", "-C", str(ROOT), "checkout-index", "-z", "--stdin", f"--prefix={tmp}/tree/"],
            input=listed,
            check=True,
            env=env,
            capture_output=True,
        )
        saved = ROOT
        sym = load_symbols_module()
        ROOT = sym.ROOT = Path(tmp) / "tree"
        try:
            return current_surfaces(sym)
        finally:
            ROOT = saved


def manifest_at(ref):
    """The manifest committed at `ref`, or None when `ref` has none."""
    try:
        git("cat-file", "-e", f"{ref}:{MANIFEST_NAME}")
    except subprocess.CalledProcessError:
        return None
    try:
        text = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{ref}:{MANIFEST_NAME}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        sys.exit(f"check_api_parity: {ref} has no {MANIFEST_NAME}: {e.stderr.strip()}")
    return json.loads(text)


TIER_RANK = {"partial": 0, "full": 1}


def check(manifest, exports, surfaces, base=None, base_surfaces=None):
    failures, warnings = [], []
    recorded = manifest["surfaces"]
    tiers = manifest["tiers"]
    for surface in surfaces:
        if surface not in recorded:
            failures.append(f"{surface}: not in {MANIFEST_NAME} (run with --update)")
    for surface in recorded:
        if surface not in surfaces:
            failures.append(f"{surface}: recorded, but no extractor reads it any more")
    for surface, entry in recorded.items():
        now = set(surfaces.get(surface, []))
        had = set(entry["names"])
        removed = entry.get("removed", {})
        for name, reason in removed.items():
            if not str(reason).strip():
                failures.append(f"{surface}: `{name}` is listed as removed without a reason")
            if name in now:
                failures.append(f"{surface}: `{name}` is listed as removed but is exposed")
            if name in had:
                failures.append(f"{surface}: `{name}` is both recorded and listed as removed")
        for name in sorted(had - now):
            failures.append(
                f"{surface}: `{name}` is no longer exposed (restore it, or move it to "
                "`removed` with the reason and a CHANGELOG entry)"
            )
        new = sorted(now - had)
        if new:
            failures.append(
                f"{surface}: {len(new)} exposed name(s) not recorded (run with --update): "
                + ", ".join(new[:8])
                + (" ..." if len(new) > 8 else "")
            )
    bindings = {binding_of(s) for s in surfaces}
    for binding in sorted(bindings):
        if binding not in tiers:
            failures.append(f"{binding}: no coverage tier declared in {MANIFEST_NAME}")
    for binding, tier in tiers.items():
        if binding not in bindings:
            failures.append(f"{binding}: a tier is declared for a binding no extractor reads")
            continue
        level = tier.get("tier")
        if level not in TIER_RANK:
            failures.append(f"{binding}: tier {level!r} is not `full` or `partial`")
            continue
        if level == "partial" and not str(tier.get("scope", "")).strip():
            failures.append(f"{binding}: a partial binding must state its `scope`")
        floor = tier.get("floor_percent")
        sym_surface = f"{binding}:symbols"
        if floor is not None:
            if sym_surface not in surfaces:
                failures.append(f"{binding}: `floor_percent` needs a C-ABI symbols surface")
            else:
                # Measured over the exports the manifest knows: an export added
                # since is reported below as unbound, and counts once recorded.
                known = set(exports) & set(manifest["exports"])
                bound = len(set(surfaces[sym_surface]) & known)
                pct = 100.0 * bound / max(len(known), 1)
                if pct < floor:
                    failures.append(
                        f"{binding}: binds {pct:.1f}% of the {len(known)} recorded C exports, "
                        f"below its declared floor of {floor}%"
                    )
        elif level == "full" and sym_surface in surfaces:
            failures.append(f"{binding}: a full C-ABI binding must declare `floor_percent`")
    new_exports = sorted(set(exports) - set(manifest["exports"]))
    for binding, tier in tiers.items():
        sym_surface = f"{binding}:symbols"
        if tier.get("tier") != "full" or sym_surface not in surfaces:
            continue
        unbound = [e for e in new_exports if e not in surfaces[sym_surface]]
        if unbound:
            warnings.append(
                f"{binding}: {len(unbound)} C export(s) new since the manifest are not bound: "
                + ", ".join(unbound)
            )
    if manifest.get("name_format") != NAME_FORMAT:
        failures.append(
            f"{MANIFEST_NAME} spells names in format {manifest.get('name_format')}, the "
            f"extractors in format {NAME_FORMAT} (run with --update)"
        )
    if base_surfaces is not None:
        for surface, names in base_surfaces.items():
            removed = recorded.get(surface, {}).get("removed", {})
            gone = set(names) - set(surfaces.get(surface, [])) - set(removed)
            for name in sorted(gone):
                failures.append(
                    f"{surface}: `{name}` was exposed at the base and is gone without a "
                    "`removed` entry"
                )
    if base is not None:
        for binding, old in base["tiers"].items():
            new = tiers.get(binding)
            if new is None:
                failures.append(f"{binding}: tier declared at the base, dropped here")
                continue
            if TIER_RANK.get(new.get("tier"), -1) < TIER_RANK.get(old.get("tier"), -1):
                failures.append(f"{binding}: tier weakened from {old['tier']} to {new.get('tier')}")
            if (old.get("floor_percent") or 0) > (new.get("floor_percent") or 0):
                failures.append(
                    f"{binding}: floor lowered from {old.get('floor_percent')}% "
                    f"to {new.get('floor_percent')}%"
                )
    return failures, warnings


def update(manifest, exports, surfaces):
    out = {
        "about": manifest.get("about", ""),
        "name_format": NAME_FORMAT,
        "tiers": manifest.get("tiers", {}),
        "exports": exports,
        "surfaces": {},
    }
    for surface, names in surfaces.items():
        old = manifest.get("surfaces", {}).get(surface, {})
        entry = {"names": names}
        removed = {k: v for k, v in old.get("removed", {}).items() if k not in names}
        if removed:
            entry["removed"] = removed
        out["surfaces"][surface] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--against", metavar="REF", help="also compare with the sources and manifest at REF"
    )
    parser.add_argument("--update", action="store_true", help="rewrite the recorded names")
    args = parser.parse_args()

    sym = load_symbols_module()
    exports, surfaces = current_surfaces(sym)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.update:
        manifest = update(manifest, exports, surfaces)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"{MANIFEST_NAME}: recorded {len(surfaces)} surfaces")
    base = base_surfaces = None
    if args.against:
        base = manifest_at(args.against)
        _, base_surfaces = surfaces_at(args.against)
    failures, warnings = check(manifest, exports, surfaces, base, base_surfaces)
    for w in warnings:
        print(f"::warning::api parity: {w}")
    for f in failures:
        print(f"api parity: {f}", file=sys.stderr)
    if failures:
        return 1
    total = sum(len(v) for v in surfaces.values())
    print(
        f"{len(surfaces)} binding surfaces expose all {total} recorded names and meet "
        f"their tiers ({len(exports)} C exports)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
