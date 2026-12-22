#!/usr/bin/env python3
"""Every binding's test coverage is measured and uploaded, or declared unmeasured.

    scripts/check_binding_coverage.py

The Rust core is measured by the coverage job; the binding layers are
measured by their own test suites. `binding-coverage.json` names, for every
binding of `binding-api-manifest.json`, either

* `measured`: the workflow that runs its tests with coverage, the report
  file it uploads, and, for a suite that writes the report from its own
  configuration, that file (`producer`), or
* `not_measured`: why its coverage is not measured.

The check fails when a binding is in neither list (or in both), when a reason
is empty, or when a measured binding's workflow has no Codecov upload step
whose `flags:` is the binding and whose `files:` names the report, when no
other step of that workflow (or its `producer`) writes that path (resolved
against the step's working directory, so `js/lcov.info` is not `lcov.info`),
when no step runs scripts/check_coverage_report.py on the report before the
upload, or when codecov.yml
does not declare the binding as a flag (and the reverse: a flag codecov.yml
declares that nothing uploads). With `--against REF` it also fails when a
binding measured at REF is not measured now.
"""

import json
import re
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow_text import workflow_text  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
DECLARATION = ROOT / "binding-coverage.json"
MANIFEST = ROOT / "binding-api-manifest.json"
CODECOV = ROOT / "codecov.yml"

# Manifest bindings that are one binding here: the two Go backends and the Go
# methods are the Go package; the JNI natives are the Java binding's.
SAME_BINDING = {"go (cgo)": "go", "go (purego)": "go", "jni": "java"}
# The core, measured by the coverage job in ci.yml under the `rust` flag.
CORE = "rust"


def bindings():
    tiers = json.loads(MANIFEST.read_text(encoding="utf-8"))["tiers"]
    return sorted({SAME_BINDING.get(b, b) for b in tiers} - {CORE})


def steps(text):
    """The non-comment text of each step of a workflow."""
    out = []
    for step in re.split(r"(?m)^\s+- (?=name:|uses:|run:|if:|id:|shell:|env:|with:)", text)[1:]:
        out.append("\n".join(ln for ln in step.splitlines() if not ln.lstrip().startswith("#")))
    return out


REPORT_CHECK = "scripts/check_coverage_report.py"


def norm(path):
    return re.sub(r"^(?:\./)+", "", path.replace("\\", "/")).rstrip("/")


def paths_in(step, report):
    """The paths a step names that end in the report's file name, resolved
    against the step's `working-directory` (relative to the repository)."""
    name = Path(norm(report)).name
    wd = re.search(r"(?m)^\s*working-directory:\s*(\S+)", step)
    out = set()
    for token in re.findall(rf"[\w$./{{}}-]*{re.escape(name)}(?![\w.-])", step):
        anchored = re.sub(r"^(?:\$GITHUB_WORKSPACE|\$\{{GITHUB_WORKSPACE\}})/", "", token)
        if anchored != token or not wd:
            out.add(norm(anchored))
        else:
            out.add(norm(f"{wd.group(1)}/{token}"))
    return out


def writers(all_steps, report):
    """Steps other than an upload or a report check that name the report's
    path, resolved against their working directory."""
    return [
        s
        for s in all_steps
        if "codecov/codecov-action@" not in s
        and REPORT_CHECK not in s
        and norm(report) in paths_in(s, report)
    ]


def report_checks(all_steps, report):
    """Steps that run scripts/check_coverage_report.py on the report."""
    return [s for s in all_steps if REPORT_CHECK in s and norm(report) in paths_in(s, report)]


def codecov_flags():
    text = CODECOV.read_text(encoding="utf-8")
    m = re.search(r"(?ms)^flag_management:\n(.*?)(?=^\S)", text + "\nend:\n")
    if not m:
        return set()
    return set(re.findall(r"(?m)^\s+- name:\s*([\w-]+)\s*$", m.group(1)))


def ratchet(base, now):
    """Failures where a binding measured at the base is not measured now."""
    return [
        f"{b}: measured at the base, not measured now (the declaration only gains)"
        for b in sorted(base.get("measured", {}))
        if b not in now.get("measured", {})
    ]


def git_json(ref, rel):
    """The JSON file `rel` at git `ref`, or None when `ref` has none."""
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:{rel}"], capture_output=True, text=True
    )
    if shown.returncode != 0:
        if "exists on disk, but not in" in shown.stderr or "does not exist" in shown.stderr:
            return None
        sys.exit(f"check_binding_coverage: git show {ref}:{rel}: {shown.stderr.strip()}")
    return json.loads(shown.stdout)


def main(argv):
    against = None
    if argv[:1] == ["--against"] and len(argv) == 2:
        against = argv[1]
    elif argv:
        sys.exit("usage: check_binding_coverage.py [--against REF]")
    decl = json.loads(DECLARATION.read_text(encoding="utf-8"))
    measured = decl.get("measured", {})
    unmeasured = decl.get("not_measured", {})
    failures = []
    for b in bindings():
        if b in measured and b in unmeasured:
            failures.append(f"{b}: declared both measured and not measured")
        elif b not in measured and b not in unmeasured:
            failures.append(
                f"{b}: neither measured nor declared not measured in {DECLARATION.name}"
            )
    known = set(bindings()) | {CORE}
    for b in set(measured) | set(unmeasured):
        if b not in known:
            failures.append(f"{b}: declared, but {MANIFEST.name} has no such binding")
    for b, reason in unmeasured.items():
        if not str(reason).strip():
            failures.append(f"{b}: not measured, with no reason")
    flags = codecov_flags()
    for b, spec in measured.items():
        wf_path = ROOT / ".github/workflows" / spec["workflow"]
        if not wf_path.is_file():
            failures.append(f"{b}: workflow {spec['workflow']} does not exist")
            continue
        report = spec["report"]
        all_steps = steps(workflow_text(wf_path))
        uploads = [
            s
            for s in all_steps
            if "codecov/codecov-action@" in s
            and re.search(rf"(?m)^\s*flags:\s*{re.escape(b)}\s*$", s)
            and re.search(rf"(?m)^\s*files:.*{re.escape(report)}", s)
        ]
        if not uploads:
            failures.append(
                f"{b}: {spec['workflow']} has no Codecov upload with `flags: {b}` "
                f"and `files:` naming {report}"
            )
        name = Path(norm(report)).name
        # A suite that writes its report from its own configuration names the
        # file there (`producer`), and its workflow step turns it on.
        producer = spec.get("producer")
        if producer:
            path = ROOT / producer
            if not path.is_file() or name not in path.read_text(encoding="utf-8"):
                failures.append(f"{b}: {producer} does not write {name}")
        elif not writers(all_steps, report):
            failures.append(f"{b}: no step of {spec['workflow']} writes {report}")
        if not report_checks(all_steps, report):
            failures.append(
                f"{b}: no step of {spec['workflow']} runs {REPORT_CHECK} on {report} "
                "before the upload, so a missing or empty report would upload unnoticed"
            )
        if b not in flags:
            failures.append(f"{b}: codecov.yml declares no `{b}` flag under flag_management")
    for f in sorted(flags - set(measured)):
        failures.append(f"codecov.yml declares a `{f}` flag that no measured binding uploads")
    if against:
        base = git_json(against, DECLARATION.name)
        if base is None:
            print(f"::notice::{against} has no {DECLARATION.name}; nothing to ratchet")
        else:
            failures += ratchet(base, decl)
    for f in failures:
        print(f"binding coverage: {f}", file=sys.stderr)
    if failures:
        return 1
    print(
        f"{len(measured)} suites measured and uploaded under their flags; "
        f"{len(unmeasured)} declared not measured, with reasons"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
