"""A workflow's text with the steps of the repository's own actions in place, for
the checks that look for a command among the steps that run."""

import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
# Actions that run the project's own checks and builds; the others (artifact
# retries, disk space) only carry files.
OWN = r"(?:test|build)-[\w-]+"
CALL = re.compile(rf"        uses: \./\.github/actions/({OWN})\s*$")


def given(step):
    """{input: expression} a step passes its action: the inside of its
    `${{ }}`, or the literal quoted."""
    out = {}
    for name, value in re.findall(r"(?m)^          ([\w-]+): (.+?)\s*$", step):
        whole = re.fullmatch(r"\$\{\{\s*(.*?)\s*\}\}", value)
        out[name] = whole[1] if whole else "'" + value.strip("'\"") + "'"
    return out


def action_steps(name, inputs=None):
    """The steps of `.github/actions/<name>`, indented as a job's, with what the
    caller passed in place of each input."""
    text = (ROOT / ".github/actions" / name / "action.yml").read_text(encoding="utf-8")
    steps = text.split("\n  steps:\n", 1)[1]
    for key, value in (inputs or {}).items():
        if value.startswith("'"):
            steps = re.sub(rf"\$\{{\{{\s*inputs\.{key}\s*\}}\}}", lambda _, v=value: v[1:-1], steps)
        steps = re.sub(rf"\binputs\.{key}\b", lambda _, v=value: v, steps)
    # An expression that now starts with a quote is a YAML string unless wrapped.
    steps = re.sub(r"(?m)^( +if: )('.*)$", r"\1${{ \2 }}", steps)
    return re.sub(r"(?m)^(?=.)", "  ", steps)


def never_runs(step):
    """Whether the step's `if:` compares two different literals: what the
    caller passed rules it out."""
    gate = re.search(r"(?m)^\s*if:(.*)$", step)
    if not gate or "||" in gate[1]:
        return False
    pairs = re.findall(r"'([^']*)'\s*(==|!=)\s*'([^']*)'", gate[1])
    return any((a == b) != (op == "==") for a, op, b in pairs)


def workflow_text(path, only=None):
    """The text of the workflow at `path`; after each step that uses an action
    in OWN come the steps of that action. Given `only`, no
    other action's are."""
    out, step, pending = [], [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines(keepends=True):
        if re.match(r"      - |  ? ? ? ?\S", line):
            if pending and only in (None, pending):
                out.append(action_steps(pending, given("".join(step))).rstrip("\n") + "\n")
            step, pending = [], None
        out.append(line)
        step.append(line)
        used = CALL.match(line)
        if used:
            pending = used.group(1)
    if pending and only in (None, pending):
        out.append(action_steps(pending, given("".join(step))))
    return "".join(out)


def workflow_jobs(path):
    """The jobs of the workflow at `path`, the steps of its actions in place."""
    return yaml.safe_load(workflow_text(path))["jobs"]
