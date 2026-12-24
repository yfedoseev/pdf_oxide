#!/usr/bin/env python3
"""Run a workflow's jobs again that GitHub found no machine for.

    rerun_dropped_jobs.py RUN_ID

GitHub cancels a job that waits too long for a hosted machine, macOS above all,
and everything after it is skipped: the run stops with nothing wrong in it.
Such a job never ran, so running it again repeats nothing.

Waits for the run to end and asks for those jobs again, each of them until
GitHub has dropped it ATTEMPTS times. A job that ran and failed needs reading,
and is not run again: where there is one, the others are asked for by
themselves, one at a time, as GitHub takes no more while a run is under way. The
macOS jobs of ci.yml and bindings.yml repeat themselves within the run and are
left to that. A job that a person cancelled ends it all.
"""

import json
import re
import subprocess
import sys
import time
import urllib.parse


# What GitHub notes on a job it cancels for want of a machine.
NO_MACHINE = "The job was not acquired by Runner"
# Jobs that fail because another did.
REPORTS = {"Release guard", "CI success", "Bindings success", "Quality success"}
# How often a job is asked for, the first time included.
ATTEMPTS = 10
# GitHub starts one run again no more often than this.
STARTS = 50
# What GitHub notes on a job it stops at its `timeout-minutes`.
TOO_LONG = "exceeded the maximum execution time"
# A job that ci.yml or bindings.yml repeats under a name of its own.
REPEATED = re.compile(r"(.*) \(\w+ attempt\)")
PAUSE = 60
# How often a question is asked before its error counts, and how long this waits
# in all: the job that runs it (rerun-dropped.yml) has 350 minutes.
TRIES = 5
LIMIT = 330 * 60


def api(path, *options):
    """The answer. A request whose answer is an error may have been taken all the
    same, so it is not repeated here; its caller looks (False)."""
    for left in reversed(range(1 if options else TRIES)):
        done = subprocess.run(
            ["gh", "api", *options, f"repos/{{owner}}/{{repo}}/{path}"],
            stdout=subprocess.PIPE,
            text=True,
        )
        if done.returncode == 0:
            return json.loads(done.stdout) if done.stdout.strip() else None
        if options:
            return False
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
    repeated = {m[1] for j in jobs if (m := REPEATED.fullmatch(j["name"]))}
    for job in jobs:
        if (REPEATED.fullmatch(job["name"]) or job["name"] in repeated) and got_no_machine(
            job, annotations
        ):
            continue
        reports = job["name"] in REPORTS and job["conclusion"] == "failure"
        if job["conclusion"] in ("success", "skipped", "neutral") or reports:
            continue
        (dropped if got_no_machine(job, annotations) else failed).append(job)
    return dropped, failed


def jobs_of(run, attempt):
    found, page = [], 1
    while True:
        path = f"actions/runs/{run}/attempts/{attempt}/jobs?per_page=100&page={page}"
        batch = api(path)["jobs"]
        found += batch
        if len(batch) < 100:
            return found
        page += 1


def times_asked(name, attempts):
    """How many jobs of that name ended without a machine, over all attempts.

    An attempt lists the jobs it did not run again as they were, by the same id.
    """
    return len(
        {
            job["id"]
            for jobs in attempts
            for job in jobs
            if job["name"] == name and job["conclusion"] == "cancelled" and not job.get("runner_id")
        }
    )


def superseded(state, call):
    """Whether a newer run of the pull request exists, or the request is closed.

    Runs of one pull request cancel each other, so an old one started again would
    stop the newer.
    """
    if state["event"] != "pull_request":
        return False
    head = state["head_repository"]
    branch = urllib.parse.quote(state["head_branch"], safe="")
    asked = f"actions/workflows/{state['workflow_id']}/runs?event=pull_request&branch={branch}"
    runs = [
        r
        for r in call(asked)["workflow_runs"]
        if (r.get("head_repository") or {}).get("id") == (head or {}).get("id")
    ]
    if any(r["run_number"] > state["run_number"] for r in runs):
        return True
    owner = ((head or {}).get("owner") or {}).get("login", "")
    asked = f"pulls?state=open&head={urllib.parse.quote(owner)}:{branch}"
    return not call(asked)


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
        attempts = [listed(run, n + 1) for n in range(state["run_attempt"])]
        dropped, failed = verdict(attempts[-1], annotations)
        given_up = [j for j in dropped if times_asked(j["name"], attempts) >= ATTEMPTS]
        dropped = [j for j in dropped if j not in given_up]
        names = ", ".join(job["name"] for job in dropped)
        others = ", ".join(job["name"] for job in failed)
        if failed:
            print(f"not run again: {others} failed for a reason of their own", flush=True)
        if any(
            job["conclusion"] == "cancelled"
            and not any(TOO_LONG in (a.get("message") or "") for a in annotations(job["id"]))
            for job in failed
        ):
            print("someone cancelled it, so it stays so")
            return 0
        if given_up:
            late = ", ".join(job["name"] for job in given_up)
            print(f"::error::no machine for {late} in {ATTEMPTS} attempts", flush=True)
        if not dropped:
            print("no job is left to ask for")
            return 1 if given_up else 0
        if state["run_attempt"] > STARTS:
            print(
                f"::error::no machine for {names}, and GitHub starts a run {STARTS} times at most"
            )
            return 1
        if superseded(state, call):
            print("a newer run of the pull request takes its place, or it is closed")
            return 0
        print(f"no machine for {names}: asking again", flush=True)
        alone = failed or given_up
        again = f"jobs/{dropped[0]['id']}/rerun" if alone else f"runs/{run}/rerun-failed-jobs"
        # The run reads as completed until the new attempt is under way. A request
        # refused is made again, once a look shows that it was not taken.
        refused = 0
        taken = call(f"actions/{again}", "-X", "POST") is not False
        while True:
            pause()
            if call(f"actions/runs/{run}")["run_attempt"] != state["run_attempt"]:
                break
            if not taken:
                refused += 1
                if refused == TRIES:
                    print(f"::error::GitHub refuses to start run {run} again; do it by hand")
                    return 1
                taken = call(f"actions/{again}", "-X", "POST") is not False


if __name__ == "__main__":
    sys.exit(settle(sys.argv[1]))
