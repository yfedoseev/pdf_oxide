#!/usr/bin/env python3
"""Whether a macOS job has passed in an earlier attempt of this workflow run.

    passed_earlier.py JOB_NAME

GitHub cancels a job it finds no machine for, and the workflow asks for it again
under the same name with "(second attempt)" and so on behind it. "Re-run failed
jobs" starts the cancelled one again, and with it all that wait for it, although
a later one passed. So a run started again asks here first.

Only attempts from SINCE on count, the one that began with all jobs: "Re-run all
jobs" repeats everything. Writes passed=true or passed=false to GITHUB_OUTPUT;
where GitHub does not answer it is false, and the job runs.
"""

import json
import os
import re
import subprocess
import sys


AGAIN = r"( \((second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth) attempt\))?"


def passed(name, jobs):
    """Whether one of the jobs is `name`, or its later attempt, and succeeded."""
    wanted = re.compile(re.escape(name) + AGAIN)
    return any(wanted.fullmatch(job["name"]) and job["conclusion"] == "success" for job in jobs)


def jobs_of(run, attempt):
    found, page = [], 1
    while True:
        path = f"actions/runs/{run}/attempts/{attempt}/jobs?per_page=100&page={page}"
        done = subprocess.run(
            ["gh", "api", f"repos/{{owner}}/{{repo}}/{path}"],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        batch = json.loads(done.stdout)["jobs"]
        found += batch
        if len(batch) < 100:
            return found
        page += 1


def main(name, env=os.environ, listed=jobs_of):
    try:
        attempts = range(int(env["SINCE"]), int(env["GITHUB_RUN_ATTEMPT"]))
        result = any(passed(name, listed(env["GITHUB_RUN_ID"], n)) for n in attempts)
    except (subprocess.CalledProcessError, ValueError, KeyError) as why:
        print(f"::warning::cannot tell whether `{name}` passed earlier, so it runs: {why!r}")
        result = False
    print(f"{name}: {'passed earlier in this run' if result else 'has not passed yet'}")
    with open(env["GITHUB_OUTPUT"], "a") as out:
        out.write(f"passed={str(result).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
