#!/usr/bin/env python3
"""Every numbered example of every binding is run by a CI workflow step.

An example directory `examples/<lang>/<NN-name>` is run when one workflow
step names both `examples/<lang>` and the directory in its non-comment lines,
and the step can run: a step gated on a matrix value (`if:
matrix.<key> == '<value>'`) runs only if its job's matrix holds that value. A
Rust example is run when a step runs the `[[example]]` target declared under
its directory by name (`--example <target>`). Exits non-zero, naming each
example no step runs.
"""

import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow_text import never_runs, workflow_text  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def rust_targets():
    """Example directory -> the `[[example]]` target names declared under it."""
    text = (ROOT / "Cargo.toml").read_text()
    targets = {}
    for block in re.split(r"(?m)^\[\[example\]\]\s*$", text)[1:]:
        name = re.search(r'(?m)^name\s*=\s*"([^"]+)"', block)
        path = re.search(r'(?m)^path\s*=\s*"examples/rust/(\d\d-[^/"]+)', block)
        if name and path:
            targets.setdefault(path.group(1), []).append(name.group(1))
    return targets


def runnable_steps():
    """The non-comment text of every workflow step that can run."""
    steps = []
    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = workflow_text(wf)
        for job in re.split(r"(?m)^  (?=[A-Za-z0-9_-]+:\s*$)", text)[1:]:
            matrix = re.search(r"(?ms)^    strategy:\n(.*?)(?=^    \S)", job)
            matrix_text = matrix.group(1) if matrix else ""
            for step in re.split(r"(?m)^      - ", job)[1:]:
                body = "\n".join(
                    line for line in step.split("\n") if not line.lstrip().startswith("#")
                )
                if never_runs(body):
                    continue
                gate = re.search(
                    r"""^\s*if:.*matrix\.([\w-]+)\s*==\s*['"]([^'"]+)['"]""", body, re.M
                )
                if gate and not re.search(
                    rf"""{re.escape(gate.group(1))}:.*['"\[\s]{re.escape(gate.group(2))}['"\],\s]""",
                    matrix_text + "\n",
                ):
                    continue
                steps.append(body)
    return steps


def main():
    steps = runnable_steps()
    rust = rust_targets()
    missing = []
    for lang_dir in sorted(p for p in (ROOT / "examples").iterdir() if p.is_dir()):
        lang = lang_dir.name
        for ex in sorted(
            q.name for q in lang_dir.iterdir() if q.is_dir() and re.match(r"\d\d-", q.name)
        ):
            if lang == "rust":
                names = rust.get(ex, [])
                run = any(
                    re.search(rf"--example {re.escape(n)}\b", s) for n in names for s in steps
                )
            else:
                here = re.compile(rf"examples/{re.escape(lang)}(?![\w-])")
                named = re.compile(rf"(?<![\w-]){re.escape(ex)}\b")
                run = any(here.search(s) and named.search(s) for s in steps)
            if not run:
                missing.append(f"examples/{lang}/{ex}")
    if missing:
        print("examples no CI step runs:\n  " + "\n  ".join(missing))
        return 1
    print("every numbered example is run in CI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
