#!/usr/bin/env python3
"""Pack every release archive on a pull request, and open what comes out.

The steps of release.yml and fips-packages.yml that build an archive run only
at a tag, after an hour of compiling, so an archive packed wrongly stopped the
release and not the pull request that broke it. This takes those steps as the
workflows have them, runs each one for every entry of its job's matrix on
placeholder files in a scratch directory, and then does what the tag does with
the result: the license check opens every archive, and the native-library
manifest the installers read is generated from them.

    check_release_packing.py [--without-pwsh] [--keep DIR] [WORKFLOWS_DIR]

A step is found by its archive command, so a new one is picked up; one whose
inputs INPUTS does not describe fails until it is added there. Windows steps
need `pwsh`, which the hosted Ubuntu image has; `--without-pwsh` leaves them out
on a machine without it, and says so. `--keep` leaves the archives in DIR.
Run from anywhere.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow_text import workflow_jobs  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


archives = load("check_release_archives")
licenses = load("check_artifact_licenses")

# What the checkout itself gives a packing step.
FROM_CHECKOUT = ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "include")


def binaries(matrix, _jobs):
    suffix = ".exe" if "windows" in matrix["target"] else ""
    folder = f"target/{matrix['target']}/release"
    return [f"{folder}/pdf-oxide{suffix}", f"{folder}/pdf-oxide-mcp{suffix}"]


def native_out(matrix, _jobs):
    return [f"native-out/{matrix['lib_name']}"]


def native_artifacts(_matrix, jobs):
    """Every artifact the native-library job uploads, with each kind of library."""
    names = ("libpdf_oxide.a", "libpdf_oxide.so", "libpdf_oxide.dylib", "pdf_oxide.dll")
    entries = jobs["build-native-libs"]["strategy"]["matrix"]["include"]
    return [f"native-libs/{e['artifact_name']}/{n}" for e in entries for n in names]


# job -> the files its packing step reads, built by the steps before it.
INPUTS = {
    "build-binaries": binaries,
    "build-native-libs": native_out,
    "package-go-ffi": native_artifacts,
    "bundle-fips-go": lambda _matrix, _jobs: ["go-fips/go.mod"],
}


def packing_steps(jobs):
    """(job name, step) of each step that builds an archive."""
    for name, job in jobs.items():
        for step in job.get("steps") or []:
            code = "\n".join(
                row
                for row in (step.get("run") or "").splitlines()
                if not row.lstrip().startswith("#")
            )
            if archives.ARCHIVE.search(code) and step.get("name") not in archives.EXEMPT:
                yield name, step


def applies(step, matrix):
    """Whether the step's `runner.os` condition holds for the matrix entry."""
    condition = str(step.get("if") or "")
    windows = "windows" in str(matrix.get("os", ""))
    if condition == "runner.os == 'Windows'":
        return windows
    if condition == "runner.os != 'Windows'":
        return not windows
    if condition:
        raise SystemExit(f"cannot read the condition of '{step['name']}': {condition}")
    return True


def filled_in(script, matrix, name):
    """The step's script with the matrix values it names."""

    def value(found):
        key = found.group(1)
        if key not in matrix:
            raise SystemExit(f"'{name}' reads matrix.{key}, which its entry does not have")
        return str(matrix[key])

    script = re.sub(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", value, script)
    left = re.search(r"\$\{\{.*?\}\}", script)
    if left:
        raise SystemExit(f"'{name}' reads {left.group(0)}, which this check does not know")
    return script


def run_step(job, step, matrix, jobs, version, out):
    """Run one packing step in a scratch checkout and keep its archives in `out`."""
    if job not in INPUTS:
        raise SystemExit(f"{job}: '{step['name']}' packs an archive; describe its files in INPUTS")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for name in FROM_CHECKOUT:
            source = ROOT / name
            (shutil.copytree if source.is_dir() else shutil.copy)(source, work / name)
        for path in INPUTS[job](matrix, jobs):
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_bytes(b"placeholder")
        env = {
            **os.environ,
            "GITHUB_WORKSPACE": str(work),
            "GITHUB_ENV": str(work / "github-env"),
            "RELEASE_VERSION": version,
        }
        script = filled_in(step["run"], matrix, step["name"])
        shell = (
            ["pwsh", "-NoProfile", "-Command", f"$ErrorActionPreference = 'stop'\n{script}"]
            if step.get("shell") == "pwsh"
            else ["bash", "-eo", "pipefail", "-c", script]
        )
        done = subprocess.run(
            shell, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        label = " ".join([job, *(str(matrix[k]) for k in ("target",) if k in matrix)])
        if done.returncode:
            return [f"{label}: '{step['name']}' fails:\n{done.stdout[-2000:]}"], 0
        packed = [p for p in work.rglob("*") if p.name.endswith(licenses.ARCHIVES)]
        for path in packed:
            shutil.copy(path, out / path.name)
        return [], len(packed)


def check(workflows, out, version, pwsh=True):
    """Pack everything into `out`: (problems, archives packed)."""
    problems, total = [], 0
    for file in ("release.yml", "fips-packages.yml"):
        jobs = workflow_jobs(workflows / file)
        for name, step in packing_steps(jobs):
            matrix = ((jobs[name].get("strategy") or {}).get("matrix") or {}).get("include") or [{}]
            for entry in matrix:
                if step.get("shell") == "pwsh" and not pwsh:
                    print(f"NOT CHECKED (no pwsh): {name}: '{step['name']}'")
                    break
                if applies(step, entry):
                    found, count = run_step(name, step, entry, jobs, version, out)
                    problems += found
                    total += count
    return problems, total


def main(argv):
    pwsh = "--without-pwsh" not in argv
    argv = [a for a in argv if a != "--without-pwsh"]
    kept = None
    if "--keep" in argv:
        at = argv.index("--keep")
        kept = Path(argv[at + 1])
        argv = argv[:at] + argv[at + 2 :]
    if pwsh and not shutil.which("pwsh"):
        sys.exit("pwsh is not installed: the Windows archives cannot be packed")
    workflows = Path(argv[1]) if len(argv) > 1 else ROOT / ".github/workflows"
    version = re.search(r'(?m)^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text()).group(1)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        problems, total = check(workflows, out, version, pwsh)
        if problems:
            print("\n".join(problems))
            return 1
        if not total:
            print("no release archive was packed; the check has nothing to read")
            return 1
        print(f"packed {total} archives with the release's own steps")
        if licenses.main([str(out)]):
            return 1
        if kept:
            shutil.copytree(out, kept, dirs_exist_ok=True)
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/generate_native_manifest.py"),
                "--version",
                f"v{version}",
                "--dir",
                str(out),
            ]
        ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv))
