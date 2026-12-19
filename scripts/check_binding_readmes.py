#!/usr/bin/env python3
"""Every binding README follows the shared template.

    scripts/check_binding_readmes.py            check
    scripts/check_binding_readmes.py --write    regenerate the example lists

The template is docs/BINDING_README_TEMPLATE.md. Each README listed in
READMES must have:

* a header (the text between the title and the first `##`) that links to the
  main README on GitHub;
* the required `##` sections, in the template's order (other sections may sit
  between them);
* in `## Quick start`, a code block preceded by `<!-- quickstart: <file> -->`
  whose text is exactly that file, or the part of it between lines holding
  `readme-quickstart:begin` and `readme-quickstart:end`, dedented. The file
  must be one of the binding's examples in examples/operations.json, which CI
  runs and checks the output of, so the quick start cannot stop working
  unnoticed;
* in `## API map`, a link to docs/BINDING_API_CONTRACT.md;
* in `## Examples`, the list between `<!-- examples:begin -->` and
  `<!-- examples:end -->` exactly as rendered from examples/operations.json;
* no pin of pdf_oxide other than Cargo.toml's version: every version with the
  crate's major and minor (`0.3`, `^0.3`, `~> 0.3`, `0.3.80`, `pkg_0.3.52`)
  must be the crate's full version, a three-part version of an older minor
  is stale, and in the `## Install` code blocks every version of the crate's
  major (`0.4.0` too) must be the crate's version. Versions of other tools
  (`Zig 0.15.1`, `jni-rs 0.22`) pass;
* no speed figures (`median 0.8 ms`, `5× faster`): the main README states
  them, against the corpus they were measured on.

Exits non-zero naming each README and what is wrong.
"""

import json
import re
import sys
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OPERATIONS = ROOT / "examples" / "operations.json"
TEMPLATE = ROOT / "docs" / "BINDING_README_TEMPLATE.md"
MAIN_README = "https://github.com/yfedoseev/pdf_oxide"
CONTRACT = "docs/BINDING_API_CONTRACT.md"

# examples/operations.json binding key -> its README.
READMES = {
    "clojure": "clojure/README.md",
    "cpp": "cpp/README.md",
    "csharp": "csharp/README.md",
    "dart": "dart/README.md",
    "elixir": "elixir/README.md",
    "go": "go/README.md",
    "java": "java/README.md",
    "julia": "julia/README.md",
    "kotlin": "kotlin/README.md",
    "node": "js/README.md",
    "objc": "objc/README.md",
    "php": "php/README.md",
    "python": "python/README.md",
    "r": "r/README.md",
    "ruby": "ruby/README.md",
    "scala": "scala/README.md",
    "swift": "swift/README.md",
    "wasm": "wasm-pkg/README.md",
    "zig": "zig/README.md",
}

SECTIONS = [
    "Install",
    "Quick start",
    "API map",
    "Concurrency and async",
    "Examples",
    "Platform notes",
]

QUICKSTART = re.compile(r"<!--\s*quickstart:\s*(\S+)\s*-->\s*\n```[^\n]*\n(.*?)\n```", re.S)
EXAMPLES = re.compile(r"(<!-- examples:begin -->\n)(.*?)(<!-- examples:end -->)", re.S)


def canonical_version(root=ROOT):
    text = (root / "Cargo.toml").read_text()
    m = re.search(r"\[package\].*?^version\s*=\s*\"([^\"]+)\"", text, re.S | re.M)
    return m.group(1)


def sections(text):
    """`##` heading -> its body, in order (code fences skipped)."""
    out = []
    fence = False
    current = None
    for line in text.splitlines(keepends=True):
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("## "):
            current = [line[3:].strip(), ""]
            out.append(current)
        elif current is not None:
            current[1] += line
    return out


def header(text):
    body = text.split("\n## ", 1)[0]
    return body


def quickstart_source(path):
    """The text a quick start must equal: the file, or its marked region."""
    lines = path.read_text().splitlines()
    begin = [i for i, line in enumerate(lines) if "readme-quickstart:begin" in line]
    end = [i for i, line in enumerate(lines) if "readme-quickstart:end" in line]
    if begin and end:
        lines = lines[begin[0] + 1 : end[0]]
    return textwrap.dedent("\n".join(lines)).strip("\n")


def example_paths(binding, operations):
    return [e["path"] for e in operations["bindings"][binding]["examples"]]


def render_examples(binding, operations, readme_rel):
    depth = len(Path(readme_rel).parent.parts)
    up = "../" * depth
    lines = []
    for e in operations["bindings"][binding]["examples"]:
        ops = ", ".join(e.get("ops", []))
        lines.append(f"- [`{e['path']}`]({up}{e['path']}) — {ops}")
    return "\n".join(lines) + "\n"


VERSION_TOKEN = re.compile(r"(?<![\d.])v?(\d+)\.(\d+)(?:\.(\d+))?(?![\d]|\.\d)")
SPEED = re.compile(r"\d\s*(?:×|x)\s*faster|faster than|median\s+\d[\d.]*\s*ms", re.I)


def stale_versions(text, version, install_code=""):
    """Versions in `text` (and the install snippets) that are not the crate's."""
    major, minor, patch = (int(x) for x in version.split(".")[:3])
    stale = set()
    for m in VERSION_TOKEN.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        c = None if m.group(3) is None else int(m.group(3))
        if a != major:
            continue
        if b == minor and c != patch or c is not None and b < minor:
            stale.add(m.group(0))
    for m in VERSION_TOKEN.finditer(install_code):
        a, b = int(m.group(1)), int(m.group(2))
        c = None if m.group(3) is None else int(m.group(3))
        if a == major and (b, c) != (minor, patch):
            stale.add(m.group(0))
    return sorted(stale)


def problems(binding, readme_rel, operations, version, root=ROOT):
    errs = []
    path = root / readme_rel
    if not path.is_file():
        return [f"{readme_rel}: missing"]
    text = path.read_text()
    if MAIN_README not in header(text):
        errs.append(f"{readme_rel}: the header does not link to the main README ({MAIN_README})")
    found = sections(text)
    names = [n for n, _ in found]
    at = -1
    for want in SECTIONS:
        if want not in names:
            errs.append(f"{readme_rel}: no `## {want}` section")
            continue
        i = names.index(want)
        if i < at:
            errs.append(f"{readme_rel}: `## {want}` is out of the template's order")
        at = max(at, i)
    body = dict(found)
    qs = body.get("Quick start", "")
    blocks = QUICKSTART.findall(qs)
    if "Quick start" in body and not blocks:
        errs.append(
            f"{readme_rel}: the quick start has no code block marked "
            "`<!-- quickstart: <example file> -->`"
        )
    allowed = example_paths(binding, operations)
    for src, code in blocks:
        if not any(src == p or src.startswith(p.rstrip("/") + "/") for p in allowed):
            errs.append(
                f"{readme_rel}: quick start source {src} is not one of the binding's "
                "examples in examples/operations.json (which CI runs)"
            )
            continue
        if not (root / src).is_file():
            errs.append(f"{readme_rel}: quick start source {src} does not exist")
            continue
        if code.strip("\n") != quickstart_source(root / src):
            errs.append(f"{readme_rel}: the quick start differs from {src}")
    if "API map" in body and CONTRACT not in body["API map"]:
        errs.append(f"{readme_rel}: `## API map` does not link to {CONTRACT}")
    if "Concurrency and async" in body and len(body["Concurrency and async"].strip()) < 80:
        errs.append(f"{readme_rel}: `## Concurrency and async` says nothing")
    m = EXAMPLES.search(body.get("Examples", ""))
    if "Examples" in body:
        if not m:
            errs.append(
                f"{readme_rel}: `## Examples` has no `<!-- examples:begin -->` ... "
                "`<!-- examples:end -->` list"
            )
        elif m.group(2) != render_examples(binding, operations, readme_rel):
            errs.append(
                f"{readme_rel}: the example list differs from examples/operations.json "
                "(run with --write)"
            )
    install_code = "".join(re.findall(r"```[^\n]*\n(.*?)```", body.get("Install", ""), re.S))
    for v in stale_versions(text, version, install_code):
        errs.append(f"{readme_rel}: names version {v}, not the crate's {version}")
    for m in SPEED.finditer(text):
        errs.append(
            f"{readme_rel}: states a speed figure ({m.group(0)!r}); link the main README's "
            "Performance section instead"
        )
    return errs


def write_examples(operations):
    for binding, rel in READMES.items():
        path = ROOT / rel
        text = path.read_text()
        new = EXAMPLES.sub(
            lambda m, binding=binding, rel=rel: (
                m.group(1) + render_examples(binding, operations, rel) + m.group(3)
            ),
            text,
        )
        if new != text:
            path.write_text(new)


def main():
    operations = json.loads(OPERATIONS.read_text())
    version = canonical_version()
    if not TEMPLATE.is_file():
        print(f"binding READMEs: {TEMPLATE.relative_to(ROOT)} is missing", file=sys.stderr)
        return 1
    if "--write" in sys.argv:
        write_examples(operations)
    errs = []
    for binding, rel in READMES.items():
        if binding not in operations["bindings"]:
            errs.append(f"{rel}: binding {binding} is not in examples/operations.json")
            continue
        errs += problems(binding, rel, operations, version)
    for e in errs:
        print(f"binding READMEs: {e}", file=sys.stderr)
    if errs:
        return 1
    print(f"binding READMEs: {len(READMES)} follow the template")
    return 0


if __name__ == "__main__":
    sys.exit(main())
