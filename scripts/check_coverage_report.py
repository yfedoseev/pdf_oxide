#!/usr/bin/env python3
"""A coverage report exists and measures at least one source line.

    scripts/check_coverage_report.py REPORT [PATH_PREFIX] [--rebase FROM=TO]

Run before each Codecov upload: an upload step with `fail_ci_if_error: false`
passes on a missing file or on a report that names no source, and the flag
then shows stale or no coverage without anyone noticing. The format is told
from the content:

* lcov (`SF:` records): at least one record with `LF` above 0;
* Go cover profile (`mode:` first line): at least one block line;
* Cobertura, JaCoCo or Clover XML: at least one `<class>`, `<sourcefile>` or
  `<file>` element with a measured line.

With PATH_PREFIX, every source the report names must start with it, so a
report cannot carry the paths of another component.

`--rebase FROM=TO` rewrites a Cobertura report in place first: each file
name is cut at the last `FROM` path component and given the prefix `TO`, and
the source roots become the repository root. pytest-cov names a package's
files after wherever it was imported from (site-packages, or the source tree
of an editable install); rebased, they are repository paths Codecov maps.
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def lcov_sources(text):
    sources, current, lines = [], None, 0
    for line in text.splitlines():
        if line.startswith("SF:"):
            current, lines = line[3:], 0
        elif line.startswith("LF:"):
            lines = int(line[3:])
        elif line == "end_of_record" and current is not None:
            sources.append((current, lines))
            current = None
    return sources


def go_sources(text):
    found = {}
    for line in text.splitlines()[1:]:
        if ":" in line:
            path = line.split(":", 1)[0]
            found[path] = found.get(path, 0) + 1
    return list(found.items())


def xml_sources(text):
    root = ET.fromstring(text)
    out = []
    if root.tag == "coverage" and root.find("packages") is not None:  # Cobertura
        for cls in root.iter("class"):
            out.append((cls.get("filename", ""), len(list(cls.iter("line")))))
    elif root.tag == "report":  # JaCoCo
        for pkg in root.iter("package"):
            for src in pkg.iter("sourcefile"):
                lines = sum(1 for _ in src.iter("line"))
                out.append((f"{pkg.get('name')}/{src.get('name')}", lines))
    elif root.tag == "coverage":  # Clover
        for f in root.iter("file"):
            lines = sum(1 for ln in f.iter("line") if ln.get("type") == "stmt")
            out.append((f.get("path") or f.get("name", ""), lines))
    else:
        raise ValueError(f"unknown XML coverage format <{root.tag}>")
    return out


def rebase(path, frm, to):
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != "coverage" or root.find("packages") is None:
        raise ValueError("--rebase reads Cobertura reports only")
    for cls in root.iter("class"):
        name = cls.get("filename", "").replace("\\", "/")
        cut = ("/" + name).rfind("/" + frm)
        if cut < 0:
            raise ValueError(f"{name} has no {frm} component")
        cls.set("filename", to + name[cut + len(frm) :])
    srcs = root.find("sources")
    if srcs is not None:
        for s in list(srcs):
            srcs.remove(s)
        ET.SubElement(srcs, "source").text = "."
    tree.write(path, encoding="utf-8", xml_declaration=True)


def sources(text):
    head = text.lstrip()
    if head.startswith("mode:"):
        return go_sources(text)
    if head.startswith("<"):
        return xml_sources(text)
    if "SF:" in text or head.startswith("TN:"):
        return lcov_sources(text)
    raise ValueError("not an lcov, Go, Cobertura, JaCoCo or Clover report")


def main(argv):
    argv = list(argv)
    rebase_to = None
    if "--rebase" in argv:
        i = argv.index("--rebase")
        if i + 1 >= len(argv) or "=" not in argv[i + 1]:
            sys.exit(__doc__)
        rebase_to = argv[i + 1].split("=", 1)
        del argv[i : i + 2]
    if len(argv) not in (1, 2):
        sys.exit(__doc__)
    path = Path(argv[0])
    if not path.is_file():
        print(f"coverage report: {path} was not written", file=sys.stderr)
        return 1
    try:
        if rebase_to:
            rebase(path, *rebase_to)
        found = sources(path.read_text(encoding="utf-8"))
    except (ValueError, ET.ParseError) as e:
        print(f"coverage report: {path}: {e}", file=sys.stderr)
        return 1
    measured = [(s, n) for s, n in found if n > 0]
    if not measured:
        print(f"coverage report: {path} measures no source line", file=sys.stderr)
        return 1
    if len(argv) == 2:
        stray = [s for s, _ in measured if not s.startswith(argv[1])]
        if stray:
            print(
                f"coverage report: {path} names {len(stray)} source(s) outside {argv[1]}: "
                + ", ".join(stray[:5]),
                file=sys.stderr,
            )
            return 1
    print(f"{path}: {len(measured)} measured sources")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
