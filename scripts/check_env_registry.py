#!/usr/bin/env python3
"""Every environment variable the project reads is in one registry.

    scripts/check_env_registry.py            check
    scripts/check_env_registry.py --write    refresh `read_by` and the doc

`docs/environment-variables.json` lists each variable the code reads: its
name, what it does, its default, its status, and the files that read it.
`docs/ENVIRONMENT_VARIABLES.md` is rendered from that file.

The check scans every tracked source file for the reading idiom of its
language (`std::env::var("X")`, `os.environ.get("X")`, `getenv('X')`,
`ENV["X"]`, `Platform.environment['X']`, ...; in shell scripts, Makefiles
and CMake files only the project's own `PDF_OXIDE_*` names) and fails when

* a name is read that the registry does not list,
* a listed name is read by no file (the entry is stale),
* an entry's `read_by` is not exactly the files that read it,
* a deprecated name is read by a file its entry does not name as an alias
  reader (new code must use the replacement),
* a native-library loader the registry lists (`native_loaders`) does not
  read `PDF_OXIDE_LIB_PATH` and then `PDF_OXIDE_LIB_DIR`, in that order,
* the rendered doc differs from the registry.

Exits non-zero naming each problem.
"""

import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "docs" / "environment-variables.json"
DOC = ROOT / "docs" / "ENVIRONMENT_VARIABLES.md"

NAME = r"([A-Z][A-Z0-9_]*)"
Q = r"""['"]"""

# Reading idioms per file kind. Each pattern captures the variable name.
RUST = [
    rf"env::var(?:_os)?\(\s*\"{NAME}\"",
    rf"(?:option_)?env!\(\s*\"{NAME}\"",
]
# Reads that name no variable: the whole environment (registered as `*`), and
# env_logger's initialisers, which read RUST_LOG.
WHOLE = {
    ".rs": [r"env::vars(?:_os)?\(\)"],
    ".go": [r"os\.Environ\(\)"],
    ".py": [r"os\.environ\.(?:items|keys|values|copy)\(\)", r"dict\(os\.environ\)"],
    ".js": [r"Object\.(?:keys|entries)\(process\.env\)"],
    ".ts": [r"Object\.(?:keys|entries)\(process\.env\)"],
}
IMPLICIT = {
    ".rs": [
        (r"env_logger::(?:init|try_init|Builder::from_default_env|Builder::from_env)\b", "RUST_LOG")
    ],
}
PYTHON = [
    rf"environ(?:\.get|\.pop|\.setdefault)?\(\s*{Q}{NAME}{Q}",
    rf"environ\[\s*{Q}{NAME}{Q}",
    rf"getenv\(\s*{Q}{NAME}{Q}",
    # A mapping passed in place of os.environ is named `env`.
    rf"\benv(?:\.get)?(?:\(|\[)\s*{Q}{NAME}{Q}",
    rf"{Q}{NAME}{Q}\s+(?:not\s+)?in\s+(?:os\.)?environ\b",
]
JS = [rf"process\.env\.{NAME}\b", rf"process\.env\[\s*{Q}{NAME}{Q}"]
GO = [
    rf"os\.(?:Getenv|LookupEnv)\(\s*\"{NAME}\"",
    rf"os\.ExpandEnv\(\s*\"[^\"]*\$\{{?{NAME}",
]
JVM = [
    rf"System\.getenv\(\s*\"{NAME}\"",
    rf"System/getenv\s+\"{NAME}\"",
    rf"sys\.env(?:\.get|\.getOrElse)?\(\s*\"{NAME}\"",
    rf"environmentVariable\(\s*\"{NAME}\"",
]
CSHARP = [
    rf"GetEnvironmentVariable\(\s*\"{NAME}\"",
    # A lookup passed in place of Environment.GetEnvironmentVariable is `env`.
    rf"\benv\(\s*\"{NAME}\"",
]
PHP = [
    rf"getenv\(\s*{Q}{NAME}{Q}",
    rf"\$_ENV\[\s*{Q}{NAME}{Q}",
    rf"\$_SERVER\[\s*{Q}{NAME}{Q}",
]
RUBY = [rf"ENV\[\s*{Q}{NAME}{Q}", rf"ENV\.(?:fetch|key\?|include\?)\(\s*{Q}{NAME}{Q}"]
JULIA = [
    rf"ENV\[\s*\"{NAME}\"",
    rf"(?:get|haskey)\(\s*ENV\s*,\s*\"{NAME}\"",
]
DART = [rf"(?:environment|\benv)\[\s*{Q}{NAME}{Q}"]
SWIFT = [rf"environment\[\s*\"{NAME}\""]
ELIXIR = [rf"System\.(?:get_env|fetch_env!?)\(\s*\"{NAME}\""]
R = [rf"Sys\.getenv\(\s*{Q}{NAME}{Q}"]
ZIG = [
    rf"getEnvVarOwned\([^,()]+,\s*\"{NAME}\"",
    rf"posix\.getenv\(\s*\"{NAME}\"",
    rf"env_map\.get\(\s*\"{NAME}\"",
]
C = [rf"getenv\(\s*\"{NAME}\"", rf"environment\]\s*(?:\[|objectForKey:)\s*@\"{NAME}\""]
SHELL = [
    r"\$\{?(PDF_OXIDE_[A-Z0-9_]+)",
    r"\$\((PDF_OXIDE_[A-Z0-9_]+)\)",
    r"\$env:(PDF_OXIDE_[A-Z0-9_]+)",
]
CMAKE = [r"\$ENV\{([A-Z][A-Z0-9_]*)\}"]

BY_SUFFIX = {
    ".rs": RUST,
    ".py": PYTHON,
    ".js": JS,
    ".mjs": JS,
    ".cjs": JS,
    ".ts": JS,
    ".go": GO,
    ".java": JVM,
    ".kt": JVM,
    ".kts": JVM,
    ".scala": JVM,
    ".sbt": JVM,
    ".clj": JVM,
    ".cs": CSHARP,
    ".php": PHP,
    ".rb": RUBY,
    ".gemspec": RUBY,
    ".jl": JULIA,
    ".dart": DART,
    ".swift": SWIFT,
    ".ex": ELIXIR,
    ".exs": ELIXIR,
    ".R": R,
    ".r": R,
    ".zig": ZIG,
    ".c": C,
    ".cc": C,
    ".cpp": C,
    ".h": C,
    ".hpp": C,
    ".m": C,
    ".mm": C,
    ".sh": SHELL,
    ".ps1": SHELL,
    ".mk": SHELL,
    ".cmake": CMAKE,
}
# Configuration files and workflows: only the project's own names.
for _suffix in (".yml", ".yaml", ".toml"):
    BY_SUFFIX[_suffix] = SHELL
BY_NAME = {
    "Makefile": SHELL,
    "Rakefile": RUBY,
    "configure": SHELL,
    "configure.win": SHELL,
    "CMakeLists.txt": CMAKE,
}

# Trees that are not the project's code: the converted specification and
# third-party sources vendored for a build.
SKIP_PREFIXES = ("docs/spec/", "third_party/")
# This lint and its tests spell reading idioms as examples, not reads.
SKIP_FILES = {"scripts/check_env_registry.py", "scripts/test_check_env_registry.py"}

STATUSES = {"supported", "deprecated", "external"}
KINDS = {"runtime", "build", "install", "test", "tooling", "cargo", "system"}


def patterns_for(path, text=None):
    pats = BY_NAME.get(path.name) or BY_SUFFIX.get(path.suffix)
    if pats is None and not path.suffix and text is not None and text.startswith("#!"):
        first = text.split("\n", 1)[0]
        if re.search(r"\b(?:ba|z|da)?sh\b", first):
            pats = SHELL
        elif "python" in first:
            pats = PYTHON
        elif "ruby" in first:
            pats = RUBY
    if pats is None:
        return None
    return [re.compile(p) for p in pats]


JS_DESTRUCTURE = re.compile(r"\{([^{}]*)\}\s*=\s*process\.env\b")
RUST_CONST = re.compile(
    r"const\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:'static\s+)?str\s*=\s*\"([A-Z][A-Z0-9_]*)\""
)
RUST_VAR_BY_CONST = re.compile(r"env::var(?:_os)?\(\s*(?:\w+::)*([A-Z][A-Z0-9_]*)\s*\)")


def extra_reads(path, text):
    """Reads the per-language patterns cannot see on their own."""
    names = set()
    suffix = path.suffix
    for pat in WHOLE.get(suffix, []):
        if re.search(pat, text):
            names.add("*")
    for pat, name in IMPLICIT.get(suffix, []):
        if re.search(pat, text):
            names.add(name)
    if suffix in (".js", ".mjs", ".cjs", ".ts"):
        for m in JS_DESTRUCTURE.finditer(text):
            for part in m.group(1).split(","):
                key = part.split(":")[0].split("=")[0].strip()
                if re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                    names.add(key)
    if suffix == ".rs":
        consts = dict(RUST_CONST.findall(text))
        for m in RUST_VAR_BY_CONST.finditer(text):
            if m.group(1) in consts:
                names.add(consts[m.group(1)])
    return names


def tracked_files():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    return [
        f for f in out.split("\0") if f and not f.startswith(SKIP_PREFIXES) and f not in SKIP_FILES
    ]


def reads_in(text, pats):
    names = set()
    for pat in pats:
        names.update(m.group(1) for m in pat.finditer(text))
    return names


def scan(files=None, root=ROOT):
    """Variable name -> sorted files (repo-relative) that read it."""
    found = {}
    for rel in files if files is not None else tracked_files():
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        pats = patterns_for(Path(rel), text)
        if pats is None:
            continue
        for name in reads_in(text, pats) | extra_reads(Path(rel), text):
            found.setdefault(name, set()).add(rel)
    return {n: sorted(f) for n, f in found.items()}


def problems(registry, found):
    errs = []
    entries = {}
    for e in registry.get("variables", []):
        name = e.get("name", "")
        if name in entries:
            errs.append(f"{name}: listed twice")
        entries[name] = e
        for key in ("purpose", "default", "status", "kind"):
            if not str(e.get(key, "")).strip():
                errs.append(f"{name}: `{key}` is empty")
        if e.get("status") not in STATUSES:
            errs.append(f"{name}: status must be one of {sorted(STATUSES)}")
        if e.get("kind") not in KINDS:
            errs.append(f"{name}: kind must be one of {sorted(KINDS)}")
        if e.get("status") == "deprecated":
            repl = e.get("replaced_by")
            if not repl or repl not in [x.get("name") for x in registry["variables"]]:
                errs.append(f"{name}: a deprecated entry names its registered `replaced_by`")
    for name, files in sorted(found.items()):
        e = entries.get(name)
        if e is None:
            errs.append(
                f"{name}: read by {', '.join(files)} but not listed in {REGISTRY.relative_to(ROOT)}"
            )
            continue
        if sorted(e.get("read_by", [])) != files:
            errs.append(
                f"{name}: `read_by` is {sorted(e.get('read_by', []))}, the readers are "
                f"{files} (run with --write)"
            )
        if e.get("status") == "deprecated":
            allowed = set(e.get("alias_readers", []))
            for f in files:
                if f not in allowed:
                    errs.append(
                        f"{name}: deprecated; {f} reads it but is not one of its "
                        f"`alias_readers` (read {e['replaced_by']} instead)"
                    )
    for name in sorted(set(entries) - set(found)):
        errs.append(f"{name}: listed but no file reads it (remove the entry)")
    return errs


LOADER_ORDER = ("PDF_OXIDE_LIB_PATH", "PDF_OXIDE_LIB_DIR")


def first_read(text, pats, name):
    """Offset of the first read of `name` in `text`, or None."""
    hits = [m.start() for p in pats for m in p.finditer(text) if m.group(1) == name]
    return min(hits) if hits else None


def loader_problems(registry, root=ROOT):
    """Each runtime loader reads the library path, then the library directory."""
    errs = []
    for loader in registry.get("native_loaders", []):
        rel = loader["file"]
        path = root / rel
        if not path.is_file():
            errs.append(f"native loader {rel} ({loader['binding']}) does not exist")
            continue
        pats = patterns_for(Path(rel))
        text = path.read_text(errors="replace")
        at = [first_read(text, pats, n) for n in LOADER_ORDER]
        for name, pos in zip(LOADER_ORDER, at, strict=False):
            if pos is None:
                errs.append(f"native loader {rel} ({loader['binding']}) does not read {name}")
        if None not in at and at != sorted(at):
            errs.append(
                f"native loader {rel} ({loader['binding']}) reads {LOADER_ORDER[1]} "
                f"before {LOADER_ORDER[0]}"
            )
    return errs


def render(registry):
    lines = [
        "# Environment variables",
        "",
        "<!-- Rendered from docs/environment-variables.json by",
        "     scripts/check_env_registry.py --write; edit the JSON, not this file. -->",
        "",
        registry["about"],
        "",
    ]
    if registry.get("native_loaders"):
        lines += ["## How a binding finds the native library", "", registry["loader_order"], ""]
        lines += ["| Binding | Loader |", "|---|---|"]
        for loader in registry["native_loaders"]:
            lines.append(f"| {loader['binding']} | `{loader['file']}` |")
        lines += ["", registry["loader_notes"], ""]
    order = ["runtime", "install", "build", "test", "tooling", "cargo", "system"]
    titles = {
        "runtime": "Read by the library or a binding at run time",
        "install": "Read by an installer or a package's download step",
        "build": "Read when a binding is built",
        "test": "Read by tests",
        "tooling": "Read by the repository's scripts, examples and probes",
        "cargo": "Set by Cargo while it builds the crate",
        "system": "Set by the operating system or the shell",
    }
    for kind in order:
        rows = [e for e in registry["variables"] if e["kind"] == kind]
        if not rows:
            continue
        lines += [f"## {titles[kind]}", ""]
        for e in sorted(rows, key=lambda e: e["name"]):
            status = e["status"]
            head = f"### `{e['name']}`"
            if status == "deprecated":
                head += f" (deprecated: use `{e['replaced_by']}`)"
            lines += [head, "", e["purpose"], "", f"- Default: {e['default']}"]
            if e.get("values"):
                lines.append(f"- Values: {e['values']}")
            readers = e.get("read_by", [])
            lines.append("- Read by: " + ", ".join(f"`{r}`" for r in readers))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else None
    if registry is None:
        sys.exit(f"{REGISTRY.relative_to(ROOT)} is missing: the registry of environment variables")
    found = scan()
    if not found:
        sys.exit("found no environment variable read at all; the scan is broken")
    if "--write" in sys.argv:
        for e in registry["variables"]:
            if e["name"] in found:
                e["read_by"] = found[e["name"]]
        REGISTRY.write_text(json.dumps(registry, indent=1, ensure_ascii=False) + "\n")
        DOC.write_text(render(registry))
    errs = problems(registry, found) + loader_problems(registry)
    if not DOC.exists() or DOC.read_text() != render(registry):
        errs.append(f"{DOC.relative_to(ROOT)} differs from the registry (run with --write)")
    for e in errs:
        print(f"env registry: {e}", file=sys.stderr)
    if errs:
        return 1
    print(f"env registry: {len(found)} variables, all registered")
    return 0


if __name__ == "__main__":
    sys.exit(main())
