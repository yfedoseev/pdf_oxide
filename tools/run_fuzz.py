#!/usr/bin/env python3
"""Run the fuzz targets so that a red result means one thing.

    tools/run_fuzz.py --replay                    # every input that ever failed
    tools/run_fuzz.py --explore 60 --base REV     # a pull request
    tools/run_fuzz.py --explore 450               # the nightly run

`--replay` runs each file of `fuzz/regressions/<target>/` once through its
target. It involves no chance: the same tree gives the same answer, and an
input that failed once and was fixed cannot fail again unnoticed.

`--explore SECONDS` spends that long on each target looking for new inputs.
Every target runs whatever the ones before it found, and a target goes on after
a finding (libFuzzer's fork mode), so one run reports all it can find rather
than the first. What it finds depends on chance, so on a pull request a find
says nothing about the change by itself: with `--base REV` each finding is run
again on REV, and

  * one that does not fail there was brought in by the change: the run fails;
  * one that fails there too was in the library before: it is reported as a
    warning and kept with the artifacts, and the run passes. The nightly run,
    which has no base, fails on it until it is fixed.

A crash must reproduce to count. A slow input is timed three times and the
best time counts, so a busy machine does not decide: it is a finding over HALF
the budget, since libFuzzer already measured it over the whole of it.

Confirmed inputs are left in `fuzz/artifacts/<target>/`; commit one to
`fuzz/regressions/<target>/` with its fix. Targets are built with
`cargo fuzz build`; run from the repository root.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
# Fuzzing needs a nightly compiler, not the newest one: a day's nightly can
# refuse a dependency, and the pull requests that are fuzzed then fail for it.
# The jobs of quality.yml install this one, and fuzz/README.md and
# fuzz/Cargo.toml name it; move the date on in all four.
TOOLCHAIN = "nightly-2026-12-28"
SLOW_BUDGET = 5.0
LIMITS = ["-timeout=20", "-rss_limit_mb=2048", "-malloc_limit_mb=1024"]

# target -> where its committed seeds are (None: it starts from nothing).
TARGETS = {
    "fuzz_parse": "fuzz/seeds",
    "fuzz_render": "fuzz/seeds",
    "fuzz_signatures": "fuzz/seeds",
    "fuzz_roundtrip": "fuzz/seeds",
    "fuzz_image_decoders": "fuzz/seeds_raw/fuzz_image_decoders",
    "fuzz_encryption": "fuzz/seeds_raw/fuzz_encryption",
    "fuzz_icc_press": None,
}


def build(tree, features):
    """Build every target of the checkout at `tree`."""
    command = ["cargo", f"+{TOOLCHAIN}", "fuzz", "build", *features]
    options = {}
    if "fips" in features:
        # `cc` passes the address sanitizer of the Rust code on to C code, and
        # the FIPS module cannot be built with it.
        flags = {
            name: f"{os.environ.get(name, '')} -fno-sanitize=address".strip()
            for name in ("CFLAGS", "CXXFLAGS")
        }
        options["env"] = {**os.environ, **flags}
    subprocess.run(command, cwd=tree, check=True, **options)


def binary(tree, target):
    found = sorted((Path(tree) / "fuzz/target").glob(f"*/release/{target}"))
    if not found:
        sys.exit(f"no built binary for {target} in {tree}")
    return found[0]


def failure(run, slow_budget=SLOW_BUDGET):
    """Why one input fails, or None. `run()` gives (exit status, output)."""
    best = None
    for _ in range(3):
        status, output = run()
        if status != 0:
            named = re.search(r"panicked at ([^\n]*)\n([^\n]*)", output)
            if named:
                return f"panic at {named.group(1)} {named.group(2)}".strip()
            summary = re.search(r"SUMMARY: ([^\n]*)", output)
            if summary and "timeout" not in summary.group(1):
                return summary.group(1)
            if not summary:
                return f"exit status {status}"
            seconds = float("inf")
        else:
            took = re.search(r"Executed .* in (\d+) ms", output)
            if not took:
                return "the target did not say it ran the input"
            seconds = int(took.group(1)) / 1000
        best = seconds if best is None else min(best, seconds)
        if best <= slow_budget / 2:
            return None
    return "runs past the time limit" if best == float("inf") else f"takes {best:.1f} s"


def runner(program, path):
    def run():
        done = subprocess.run(
            [str(program), *LIMITS, str(path)], capture_output=True, text=True, errors="replace"
        )
        return done.returncode, done.stdout + done.stderr

    return run


def replay(tree):
    """The regression inputs that fail."""
    failed = []
    count = 0
    for target in TARGETS:
        for path in sorted((ROOT / "fuzz/regressions" / target).glob("*")):
            count += 1
            why = failure(runner(binary(tree, target), path))
            if why:
                failed.append((target, path, why))
    if not count:
        sys.exit("fuzz/regressions holds no input; the replay checked nothing")
    print(f"replayed {count} inputs that failed once: {len(failed)} fail")
    return failed


def explore(target, seconds):
    """Fuzz one target for `seconds` and return its confirmed findings."""
    corpus = ROOT / "fuzz/corpus" / target
    corpus.mkdir(parents=True, exist_ok=True)
    artifacts = ROOT / "fuzz/artifacts" / target
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    program = binary(ROOT, target)
    dirs = [str(corpus)]
    dirs += [str(ROOT / d) for d in (TARGETS[target], f"fuzz/regressions/{target}") if d]
    dirs = [d for d in dirs if os.path.isdir(d)]
    command = [
        str(program),
        f"-artifact_prefix={artifacts}/",
        f"-max_total_time={seconds}",
        f"-report_slow_units={int(SLOW_BUDGET)}",
        # Children run one after another; a failing one does not end the run.
        "-fork=1",
        "-ignore_crashes=1",
        "-ignore_timeouts=1",
        "-ignore_ooms=1",
        *LIMITS,
        *dirs,
    ]
    print(f"::group::{target}, {seconds} s", flush=True)
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = done.stdout.decode(errors="replace")
    print(output[-6000:])
    print("::endgroup::", flush=True)
    # A target that never started has tested nothing.
    if not re.search(r"cov: \d+", output):
        sys.exit(f"{target} did not run: exit status {done.returncode}")
    findings, seen = [], set()
    for path in sorted(artifacts.iterdir()):
        why = failure(runner(program, path))
        # One finding for each place that fails, not for each input.
        if why is None or why in seen:
            path.unlink()
            continue
        seen.add(why if why.startswith("panic") else path.name)
        findings.append((target, path, why))
    return findings


def kind(why):
    """What must agree for two failures to be one: the file that panics (its
    lines move between revisions), or the way it fails."""
    if not why:
        return None
    panic = re.match(r"panic at ([^:]+)", why)
    if panic:
        # A checkout's own directory differs between the two trees.
        return panic.group(1).rpartition("/")[2]
    return "slow" if why.startswith(("takes", "runs past")) else why


def split_by_base(findings, base_failure):
    """(brought in by the change, already in the base)."""
    new, old = [], []
    for finding in findings:
        target, path, why = finding
        same = kind(base_failure(target, path)) == kind(why)
        (old if same else new).append(finding)
    return new, old


def against_base(findings, revision, features):
    """Split the findings by whether they fail on `revision` too."""
    with tempfile.TemporaryDirectory() as scratch:
        tree = Path(scratch) / "base"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(tree), revision], cwd=ROOT, check=True
        )
        try:
            build(tree, features)
            return split_by_base(
                findings, lambda target, path: failure(runner(binary(tree, target), path))
            )
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT)


def show(level, title, findings):
    for target, path, why in findings:
        print(f"::{level} title={title}::{target}: {why} ({path.name}, {path.stat().st_size} B)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--explore", type=int, metavar="SECONDS")
    parser.add_argument("--base", help="revision a finding must not fail on to count")
    parser.add_argument("--target", action="append", choices=list(TARGETS))
    parser.add_argument("--features", default="", help="cargo feature arguments")
    args = parser.parse_args()
    features = args.features.split()

    build(ROOT, features)
    failed = False
    if args.replay:
        findings = replay(ROOT)
        show("error", "A fixed input fails again", findings)
        failed |= bool(findings)
    if args.explore:
        findings = []
        for target in args.target or TARGETS:
            findings += explore(target, args.explore)
        old = []
        if findings and args.base:
            findings, old = against_base(findings, args.base, features)
        show("warning", "Found, and already in the base", old)
        show("error", "Fuzzing found a failure", findings)
        print(f"{len(findings)} new findings, {len(old)} already in the base")
        failed |= bool(findings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
