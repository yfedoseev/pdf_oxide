#!/usr/bin/env python3
"""Run cargo-mutants over a sample that fits a time limit.

A mutant takes about two minutes, a build and a test run, so only a sample is
tested: one mutant in every N, spread evenly. When the limit is up the run is
stopped, and what was tested so far is the result.

cargo-mutants exits 2 when the tests missed a mutant and 3 when one timed out:
that is the measurement, not a failure. Any other code fails, and so does a run
that tested no mutant. `timeout` is not used: which code it returns for a
command it stopped differs between its implementations.

  python3 scripts/run_mutants.py --sample 30 --minutes 80 -- --in-diff pr.diff
"""

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


# The host-only programs and the benchmark are left out: one file a newer
# parser rejects stopped the whole run before any mutant was tested.
# `--cargo-arg`, not `-- --lib`: that one reaches the test runs only, and the
# build made a program of each integration test, a thousand of them, which
# filled the disk before any mutant was tested.
ARGS = [
    "-e",
    "src/bin/**",
    "-e",
    "bench/**",
    "--timeout",
    "300",
    "--no-shuffle",
    "--cargo-arg=--lib",
]
MEASURED = (0, 2, 3)
OUTCOMES = Path("mutants.out/outcomes.json")


def say(text):
    print(text, flush=True)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as out:
            out.write(text + "\n")


def run_for(command, seconds, grace=60):
    """The exit code of `command`, or None when it was stopped at the limit."""
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait(seconds)
    except subprocess.TimeoutExpired:
        pass
    # The builds and tests it started are stopped with it.
    os.killpg(process.pid, signal.SIGINT)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(grace)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    return None


def tested():
    try:
        return json.loads(OUTCOMES.read_text())["total_mutants"]
    except (OSError, ValueError, KeyError):
        return 0


def main(argv=None, command=("cargo", "mutants")):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, required=True, help="most mutants to test")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--rotate", action="store_true", help="another sample each week")
    parser.add_argument("args", nargs="*", help="for cargo-mutants")
    options = parser.parse_args(argv)

    mutants = [*command, *ARGS, *options.args]
    listed = subprocess.run([*mutants, "--list"], stdout=subprocess.PIPE, text=True, check=True)
    total = len(listed.stdout.splitlines())
    if total == 0:
        say("No mutants to test.")
        return 0
    shards = math.ceil(total / options.sample)
    shard = int(time.time()) // 604800 % shards if options.rotate else 0
    say(f"{total} mutants: testing sample {shard + 1} of {shards}")
    code = run_for(
        [*mutants, "--shard", f"{shard}/{shards}", "--sharding", "round-robin"],
        options.minutes * 60,
    )
    count = tested()
    if code is None:
        say(f"Stopped after {options.minutes:g} minutes, with {count} mutants tested.")
    elif code not in MEASURED:
        say(f"cargo-mutants failed with exit code {code}.")
        return code if code > 0 else 1
    if count == 0:
        say("No mutant was tested.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
