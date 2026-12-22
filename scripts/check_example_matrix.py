#!/usr/bin/env python3
"""Every binding has a CI-run, output-asserted example per canonical operation.

    scripts/check_example_matrix.py

`examples/operations.json` holds the canonical operation set (versioned with
the repository) and, per binding, the examples that show each operation and
the operations it has no example for, each with a reason. The check fails
when

* a binding of `binding-api-manifest.json` has no row, or a row names a
  binding the manifest does not have;
* an operation of a binding is neither shown by an example nor listed under
  `missing` with a reason, is in both, or is not a canonical operation;
* an example file or directory does not exist;
* the CI step an example names (`workflow` of the binding, `step` of the
  example) does not exist or cannot run (a step gated on a matrix value its
  job does not hold), does not name the example (its `marker`, by default the
  file or directory name; for Rust, the `--example` target declared under the
  directory), or does not assert the example's output where it runs it: the
  line naming it and the three after it (or the body of the `for` loop that
  lists it) must assert, or call a shell function of the step that asserts
  (`check` of scripts/check_example_output.sh counts), and name every text
  of the example's `expect`. A step that only runs an example passes when
  the example prints nothing or prints something else.

An operation leaves `missing` when its example lands; the list only shrinks:
with `--against REF` (CI passes a pull request's base, or a push's previous
commit) it also fails when a canonical operation of REF's matrix is dropped,
or an operation a binding showed at REF is shown by none of its examples now,
unless the row lists it under `retracted` with the reason the old mapping was
wrong (and under `missing`).
"""

import json
import re
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow_text import never_runs, workflow_text  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "examples/operations.json"
MANIFEST = ROOT / "binding-api-manifest.json"

# Manifest bindings that are one binding here.
SAME_BINDING = {"go (cgo)": "go", "go (purego)": "go", "jni": "java"}

# Output assertions of the workflow steps that run examples: a `grep -q`
# on the output, or a helper that fails on an empty or unexpected output.
ASSERTION = re.compile(r"grep -q|ASSERT FAILED|::error::")
# The shared helper whose `check LABEL EXPECTED... -- COMMAND` fails unless
# COMMAND exits 0 and its standard output holds every EXPECTED text.
SHARED_CHECK = "scripts/check_example_output.sh"


def asserting_helpers(lines):
    """Shell functions a step defines whose body asserts, directly or by
    calling another such function."""
    bodies = {}
    for i, line in enumerate(lines):
        m = re.match(r"\s*([A-Za-z_]\w*)\(\)\s*\{(.*)$", line)
        if not m:
            continue
        if m.group(2).rstrip().endswith("}"):
            bodies[m.group(1)] = m.group(2)
            continue
        indent = len(line) - len(line.lstrip())
        body = []
        for nxt in lines[i + 1 :]:
            if nxt.strip() == "}" and len(nxt) - len(nxt.lstrip()) == indent:
                break
            body.append(nxt)
        bodies[m.group(1)] = "\n".join(body)
    found = {n for n, b in bodies.items() if ASSERTION.search(b)}
    while True:
        more = {
            n
            for n, b in bodies.items()
            if n not in found and any(re.search(rf"(?<![\w-]){h}\b", b) for h in found)
        }
        if not more:
            return found
        found |= more


def asserted(body, pattern, expect):
    """Whether the step asserts the output of the command a line matching
    `pattern` runs: that line and the three after it (or, for a name in a
    `for` list, the loop's body) assert or call an asserting helper, and name
    every text of `expect` the output must hold."""
    lines = body.splitlines()
    helpers = asserting_helpers(lines)
    if SHARED_CHECK in body:
        helpers.add("check")
    alternatives = "|".join(map(re.escape, helpers))
    calls = re.compile(rf"(?:^|&&|;|\s)({alternatives})\s") if helpers else None
    for i, line in enumerate(lines):
        if not re.search(pattern, line) or re.match(r"\s*[A-Za-z_]\w*\(\)\s*\{", line):
            continue
        window = lines[i : i + 4]
        k = i
        while (
            k >= 0
            and not re.match(r"\s*for\s", lines[k])
            and not re.search(r"\bdo\s*$|;\s*do\b", lines[k])
        ):
            k -= 1
        if k >= 0 and re.match(r"\s*for\s", lines[k]):
            end = next((j for j in range(i, len(lines)) if lines[j].strip() == "done"), len(lines))
            window = lines[i : end + 1]
        text = "\n".join(window)
        if not (ASSERTION.search(text) or (calls and calls.search(text))):
            continue
        if all(e in text for e in expect):
            return True
    return False


def bindings():
    tiers = json.loads(MANIFEST.read_text(encoding="utf-8"))["tiers"]
    return sorted({SAME_BINDING.get(b, b) for b in tiers})


def workflow_steps(name, binding=None):
    """step name -> non-comment body of each step that can run, in a workflow.

    A job of `bindings.yml` tests many bindings, each with the steps of
    `.github/actions/test-<binding>`; given `binding`, no other binding's
    are read, as steps of two bindings can share a name."""
    only = f"test-{binding}" if binding and name == "bindings.yml" else None
    text = workflow_text(ROOT / ".github/workflows" / name, only)
    out = {}
    for job in re.split(r"(?m)^  (?=[A-Za-z0-9_-]+:\s*$)", text)[1:]:
        matrix = re.search(r"(?ms)^    strategy:\n(.*?)(?=^    \S)", job)
        matrix_text = matrix.group(1) if matrix else ""
        for step in re.split(r"(?m)^      - ", job)[1:]:
            body = "\n".join(ln for ln in step.split("\n") if not ln.lstrip().startswith("#"))
            m = re.match(r"name:\s*(.+)", body)
            if not m or never_runs(body):
                continue
            gate = re.search(r"""^\s*if:.*matrix\.([\w-]+)\s*==\s*['"]([^'"]+)['"]""", body, re.M)
            if gate and not re.search(
                rf"""["']?{re.escape(gate.group(1))}["']?:.*['"\[\s]{re.escape(gate.group(2))}['"\],\s]""",
                matrix_text + "\n",
            ):
                continue
            out[m.group(1).strip().strip("'\"")] = body
    return out


def rust_targets(rel_dir):
    """`[[example]]` names whose path lies under `rel_dir`."""
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    names = []
    for block in re.split(r"(?m)^\[\[example\]\]\s*$", text)[1:]:
        name = re.search(r'(?m)^name\s*=\s*"([^"]+)"', block)
        path = re.search(r'(?m)^path\s*=\s*"([^"]+)"', block)
        if name and path and path.group(1).startswith(rel_dir.rstrip("/") + "/"):
            names.append(name.group(1))
    return names


def shown_ops(row):
    return {op for ex in row.get("examples", []) for op in ex["ops"]}


def ratchet(base, now):
    """Failures where `now` has a gap `base` did not: a canonical operation
    dropped, or an operation a binding showed that it no longer shows."""
    failures = []
    for op in base["operations"]:
        if op not in now["operations"]:
            failures.append(f"`{op}` was a canonical operation at the base and is dropped")
    for b, old in base["bindings"].items():
        new = now["bindings"].get(b)
        if new is None:
            failures.append(f"{b}: a row at the base, dropped")
            continue
        retracted = new.get("retracted", {})
        for op in sorted(shown_ops(old) - shown_ops(new)):
            if str(retracted.get(op, "")).strip():
                continue
            failures.append(
                f"{b}: an example showed `{op}` at the base and none does now "
                "(`missing` only shrinks; a mapping that was wrong goes to `retracted` "
                "with the reason)"
            )
    return failures


def git_json(ref, rel):
    """The JSON file `rel` at git `ref`, or None when `ref` has none."""
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:{rel}"], capture_output=True, text=True
    )
    if shown.returncode != 0:
        if "exists on disk, but not in" in shown.stderr or "does not exist" in shown.stderr:
            return None
        sys.exit(f"check_example_matrix: git show {ref}:{rel}: {shown.stderr.strip()}")
    return json.loads(shown.stdout)


def main(argv):
    against = None
    if argv[:1] == ["--against"] and len(argv) == 2:
        against = argv[1]
    elif argv:
        sys.exit("usage: check_example_matrix.py [--against REF]")
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    ops = matrix["operations"]
    rows = matrix["bindings"]
    failures = []
    known = bindings()
    for b in known:
        if b not in rows:
            failures.append(f"{b}: no row in {MATRIX.relative_to(ROOT)}")
    for b in rows:
        if b not in known:
            failures.append(f"{b}: a row for a binding {MANIFEST.name} does not have")
    shown_total = missing_total = 0
    for b, row in sorted(rows.items()):
        wf = row.get("workflow")
        if not wf or not (ROOT / ".github/workflows" / wf).is_file():
            failures.append(f"{b}: workflow {wf!r} does not exist")
            continue
        steps = workflow_steps(wf, b)
        shown = {}
        for ex in row.get("examples", []):
            path = ex["path"]
            for op in ex["ops"]:
                if op not in ops:
                    failures.append(f"{b}: {path} shows `{op}`, not a canonical operation")
                shown.setdefault(op, path)
            if not (ROOT / path).exists():
                failures.append(f"{b}: {path} does not exist")
                continue
            body = steps.get(ex["step"])
            if body is None:
                failures.append(f"{b}: {wf} has no step {ex['step']!r} that can run ({path})")
                continue
            if b == "rust":
                pattern = "|".join(rf"--example {re.escape(t)}\b" for t in rust_targets(path))
                what = f"an --example target under {path}"
            else:
                marker = ex.get("marker") or Path(path).name
                pattern = rf"(?<![\w-]){re.escape(marker)}(?![\w-])"
                what = f"`{marker}`"
            if not pattern or not re.search(pattern, body):
                failures.append(f"{b}: step {ex['step']!r} of {wf} does not name {what}")
            elif not ex.get("expect") or not all(str(e).strip() for e in ex["expect"]):
                failures.append(f"{b}: {path} names no `expect` text its output must hold")
            elif not asserted(body, pattern, ex["expect"]):
                failures.append(
                    f"{b}: step {ex['step']!r} of {wf} runs {path} without asserting that "
                    f"its output holds {ex['expect']}"
                )
        missing = row.get("missing", {})
        for op, reason in row.get("retracted", {}).items():
            if op not in missing:
                failures.append(f"{b}: `{op}` is retracted but not listed missing")
            if not str(reason).strip():
                failures.append(f"{b}: `{op}` is retracted with no reason")
        for op, reason in missing.items():
            if op not in ops:
                failures.append(f"{b}: `missing` lists `{op}`, not a canonical operation")
            if not str(reason).strip():
                failures.append(f"{b}: `{op}` is missing with no reason")
            if op in shown:
                failures.append(f"{b}: `{op}` is listed missing but {shown[op]} shows it")
        for op in ops:
            if op not in shown and op not in missing:
                failures.append(f"{b}: no example shows `{op}` and it is not listed missing")
        shown_total += len([op for op in ops if op in shown])
        missing_total += len([op for op in ops if op in missing])
    if against:
        base = git_json(against, MATRIX.relative_to(ROOT).as_posix())
        if base is None:
            print(f"::notice::{against} has no {MATRIX.relative_to(ROOT)}; nothing to ratchet")
        else:
            failures += ratchet(base, matrix)
    for f in failures:
        print(f"example matrix: {f}", file=sys.stderr)
    if failures:
        return 1
    print(
        f"{len(rows)} bindings x {len(ops)} operations: {shown_total} shown by a CI-run, "
        f"output-asserted example, {missing_total} listed missing with a reason"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
