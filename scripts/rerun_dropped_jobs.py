#!/usr/bin/env python3
"""Run a release's jobs again that GitHub found no machine for.

    rerun_dropped_jobs.py RUN_ID

GitHub cancels a job that waits too long for a hosted machine, macOS above all,
and everything after it is skipped: the release stops with nothing wrong in it.
Such a job never ran, so running it again repeats nothing.

Waits for the run to end and asks for those jobs again, ATTEMPTS times at most.
A job that ran and failed needs reading, and is not run again: where there is
one, the others are asked for by themselves, one an attempt, as GitHub takes no
more while a run is under way. A job that a person cancelled ends it all.
"""

import json
import subprocess
import sys
import time


# What GitHub notes on a job it cancels for want of a machine.
NO_MACHINE = "The job was not acquired by Runner"
# Jobs that fail because another did.
REPORTS = {"Release guard"}
ATTEMPTS = 10
PAUSE = 60
# How often a question is asked before its error counts, and how long this waits
# in all: the job that runs it (rerun-dropped.yml) has 350 minutes.
TRIES = 5
LIMIT = 330 * 60


def api(path, *options):
    # Only a question is repeated: a request to run again may have been taken.
    for left in reversed(range(1 if options else TRIES)):
        done = subprocess.run(
            ["gh", "api", *options, f"repos/{{owner}}/{{repo}}/{path}"],
            stdout=subprocess.PIPE,
            text=True,
        )
        if done.returncode == 0:
            return json.loads(done.stdout) if done.stdout.strip() else None
        if left:
            time.sleep(PAUSE)
    raise SystemExit(f"::error::GitHub does not answer for {path}")


def got_no_machine(job, annotations):
    """Whether GitHub cancelled the job before any machine took it."""
    return (
        job["conclusion"] == "cancelled"
        and not job.get("runner_id")
        and any(NO_MACHINE in (a.get("message") or "") for a in annotations(job["id"]))
    )


def verdict(jobs, annotations):
    """(jobs that got no machine, jobs that failed otherwise)."""
    dropped, failed = [], []
    for job in jobs:
        reports = job["name"] in REPORTS and job["conclusion"] == "failure"
        if job["conclusion"] in ("success", "skipped", "neutral") or reports:
            continue
        (dropped if got_no_machine(job, annotations) else failed).append(job)
    return dropped, failed


def jobs_of(run):
    found, page = [], 1
    while True:
        batch = api(f"actions/runs/{run}/jobs?per_page=100&page={page}")["jobs"]
        found += batch
        if len(batch) < 100:
            return found
        page += 1


def settle(run, call=api, listed=jobs_of, wait=time.sleep):
    """Ask for the run's dropped jobs until none is left; 0 when nothing is."""
    waited = 0

    def pause():
        nonlocal waited
        waited += PAUSE
        if waited > LIMIT:
            raise SystemExit(f"::error::run {run} is still not settled; see to it by hand")
        wait(PAUSE)

    def annotations(job):
        return call(f"check-runs/{job}/annotations")

    while True:
        state = call(f"actions/runs/{run}")
        if state["status"] != "completed":
            pause()
            continue
        dropped, failed = verdict(listed(run), annotations)
        names = ", ".join(job["name"] for job in dropped)
        others = ", ".join(job["name"] for job in failed)
        if failed:
            print(f"not run again: {others} failed for a reason of their own", flush=True)
        if any(job["conclusion"] == "cancelled" for job in failed):
            return 0
        if not dropped:
            print("no job lacks a machine")
            return 0
        if state["run_attempt"] >= ATTEMPTS:
            print(f"::error::no machine for {names} in {ATTEMPTS} attempts")
            return 1
        print(f"no machine for {names}: asking again", flush=True)
        again = f"jobs/{dropped[0]['id']}/rerun" if failed else f"runs/{run}/rerun-failed-jobs"
        call(f"actions/{again}", "-X", "POST")
        # The run reads as completed until the new attempt is under way.
        while call(f"actions/runs/{run}")["run_attempt"] == state["run_attempt"]:
            pause()


if __name__ == "__main__":
    sys.exit(settle(sys.argv[1]))
