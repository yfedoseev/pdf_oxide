#!/usr/bin/env python3
"""Re-run libFuzzer's slow-unit and timeout artifacts and report each one's time.

libFuzzer writes `slow-unit-<sha1>` when one input runs longer than
`-report_slow_units` seconds and `timeout-<sha1>` when it passes `-timeout`;
the run goes on after a slow unit, so without this step they pile up in
`fuzz/artifacts/<target>/` unread. Each is an attacker-shaped input that costs
CPU time out of proportion to its size: the denial-of-service class the
library's limits exist to stop, to be triaged like a crash.

Every artifact is run once through its target's built binary, which prints
the time it took. An artifact over the budget is a finding; one under it no
longer reproduces on this tree (fixed since, or slow only on a loaded
machine) and is listed as such.

    tools/triage_fuzz_slow_units.py                  # fuzz/artifacts, 5 s
    tools/triage_fuzz_slow_units.py --budget 2 DIR   # artifact directories
    tools/triage_fuzz_slow_units.py --fail-on-any    # what the fuzz workflow runs

Exits 1 when any artifact is over the budget, 0 otherwise. With
`--fail-on-any` it exits 1 whenever there is any slow-unit or timeout
artifact at all, whatever the re-run shows: the fuzzer measured it over the
budget, and a re-run on a quieter machine does not make that go away. The
re-run times are still printed, as triage. Build the targets
first (`cargo +nightly fuzz build`); the binaries are looked for under
`fuzz/target/<triple>/release/`.
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIXES = ("slow-unit-", "timeout-")


def binary_for(target):
    found = glob.glob(os.path.join(ROOT, "fuzz", "target", "*", "release", target))
    if not found:
        sys.exit(f"no built binary for {target}: run `cargo +nightly fuzz build {target}`")
    return found[0]


def run_once(binary, artifact, limit):
    """Seconds the target took on the artifact, or None past `limit`."""
    started = time.monotonic()
    try:
        done = subprocess.run(
            [binary, f"-timeout={limit}", "-rss_limit_mb=2048", artifact],
            capture_output=True,
            text=True,
            timeout=limit + 30,
        )
    except subprocess.TimeoutExpired:
        return None, "killed"
    wall = time.monotonic() - started
    output = done.stdout + done.stderr
    if "ERROR: libFuzzer: timeout" in output:
        return None, "timeout"
    if done.returncode != 0:
        return wall, f"exit {done.returncode}"
    executed = re.search(r"Executed .* in (\d+) ms", output)
    return (int(executed.group(1)) / 1000 if executed else wall), "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--budget", type=float, default=5.0, help="seconds per input")
    parser.add_argument(
        "--fail-on-any",
        action="store_true",
        help="exit 1 when any slow-unit or timeout artifact exists",
    )
    parser.add_argument("dirs", nargs="*", default=[os.path.join(ROOT, "fuzz", "artifacts")])
    args = parser.parse_args()

    artifacts = []
    for directory in args.dirs:
        for path in sorted(glob.glob(os.path.join(directory, "**", "*"), recursive=True)):
            if os.path.isfile(path) and os.path.basename(path).startswith(PREFIXES):
                artifacts.append(path)
    if not artifacts:
        print("no slow-unit or timeout artifacts")
        return 0

    limit = max(1, int(args.budget * 4))
    over = 0
    print(f"{'target':<22} {'artifact':<52} {'bytes':>6} {'seconds':>8}  verdict")
    for path in artifacts:
        target = os.path.basename(os.path.dirname(path))
        seconds, status = run_once(binary_for(target), path, limit)
        if seconds is None:
            verdict, shown = f"OVER BUDGET ({status} at {limit} s)", "-"
        elif status != "ok":
            verdict, shown = f"FAILS ({status}): triage as a crash", f"{seconds:.2f}"
        elif seconds > args.budget:
            verdict, shown = "OVER BUDGET", f"{seconds:.2f}"
        else:
            verdict, shown = "does not reproduce", f"{seconds:.2f}"
        over += verdict != "does not reproduce"
        name = os.path.basename(path)
        print(f"{target:<22} {name:<52} {os.path.getsize(path):>6} {shown:>8}  {verdict}")
    print(f"{len(artifacts)} artifacts, {over} over the {args.budget:g} s budget or failing")
    if args.fail_on_any:
        print("--fail-on-any: every slow-unit or timeout artifact fails the run")
        return 1
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
