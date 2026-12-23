"""Only jobs that never got a machine are asked for again.

python3 -m unittest scripts/test_rerun_dropped_jobs.py
"""

import importlib.util
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import yaml


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rerun", HERE / "rerun_dropped_jobs.py")
rerun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerun)

NO_MACHINE = "The job was not acquired by Runner of type hosted even after multiple attempts"


def job(name, conclusion, runner=7, note=""):
    return {"id": name, "name": name, "conclusion": conclusion, "runner_id": runner, "note": note}


DROPPED = job("mac", "cancelled", 0, NO_MACHINE)
GUARD = job("Release guard", "failure")
AFTER = job("publish", "skipped", None)


class Run:
    """A run whose attempts end with the given jobs, one list for each."""

    def __init__(self, *attempts):
        self.attempts, self.at, self.waits, self.asked = attempts, 1, 0, 0
        self.running, self.paths = True, []

    def jobs(self, _run=None):
        return self.attempts[min(self.at, len(self.attempts)) - 1]

    def call(self, path, *options):
        if path.endswith("/annotations"):
            wanted = path.split("/")[1]
            return [{"message": j["note"]} for j in self.jobs() if j["id"] == wanted]
        if path.endswith("/rerun-failed-jobs") or path.endswith("/rerun"):
            assert options == ("-X", "POST") and not self.running
            self.asked += 1
            self.paths.append(path)
            self.starting = True
            return None
        return {"status": "in_progress" if self.running else "completed", "run_attempt": self.at}

    def wait(self, _seconds):
        self.waits += 1
        assert self.waits < 100
        if getattr(self, "starting", False):
            self.at, self.starting, self.running = self.at + 1, False, True
        else:
            self.running = False

    def settle(self):
        return rerun.settle("1", self.call, self.jobs, self.wait)


class Dropped(unittest.TestCase):
    def test_a_job_without_a_machine_is_asked_for_until_it_has_one(self):
        run = Run([DROPPED, AFTER, GUARD], [DROPPED, AFTER, GUARD], [job("mac", "success")])
        self.assertEqual((run.settle(), run.asked), (0, 2))

    def test_a_job_that_failed_is_not_run_again(self):
        for other in (job("tests", "failure"), job("slow", "timed_out")):
            run = Run([other, GUARD])
            self.assertEqual((run.settle(), run.asked), (0, 0), other["name"])

    def test_beside_a_job_that_failed_the_dropped_one_is_asked_for_alone(self):
        failed = job("publish", "failure")
        run = Run([DROPPED, failed, GUARD], [job("mac", "success"), failed, GUARD])
        self.assertEqual((run.settle(), run.paths), (0, ["actions/jobs/mac/rerun"]))

    def test_a_run_a_person_stopped_stays_stopped(self):
        for other in (
            job("stopped", "cancelled", 9),
            job("stopped-in-queue", "cancelled", 0),
            job("Release guard", "cancelled", 9),
        ):
            for jobs in ([other, GUARD], [DROPPED, other, GUARD]):
                run = Run(jobs)
                self.assertEqual((run.settle(), run.asked), (0, 0), other["name"])

    def test_a_run_that_passed_is_left_alone(self):
        run = Run([job("mac", "success"), AFTER])
        self.assertEqual((run.settle(), run.asked), (0, 0))

    def test_it_stops_and_says_so_when_no_machine_comes(self):
        run = Run([DROPPED, GUARD])
        self.assertEqual((run.settle(), run.asked), (1, rerun.ATTEMPTS - 1))

    def test_it_gives_up_before_its_own_job_is_stopped(self):
        waits = []
        with self.assertRaises(SystemExit):
            rerun.settle("1", lambda *_: {"status": "in_progress"}, None, waits.append)
        self.assertEqual(sum(waits), rerun.LIMIT)

    def test_a_question_is_repeated_and_a_request_is_not(self):
        for options, times in (((), rerun.TRIES), (("-X", "POST"), 1)):
            failed = subprocess.CompletedProcess([], 1, stdout="")
            with (
                mock.patch.object(rerun.subprocess, "run", return_value=failed) as asked,
                mock.patch.object(rerun.time, "sleep"),
                self.assertRaises(SystemExit),
            ):
                rerun.api("actions/runs/1", *options)
            self.assertEqual(asked.call_count, times)

    def test_the_workflow_covers_the_releases_and_never_a_pull_request(self):
        workflows = HERE.parent / ".github/workflows"
        read = lambda name: yaml.safe_load((workflows / name).read_text())  # noqa: E731
        again = read("rerun-dropped.yml")
        names = {read(f)["name"] for f in ("release.yml", "release-fips.yml")}
        self.assertEqual(set(again[True]["workflow_run"]["workflows"]), names)
        self.assertIn("event != 'pull_request'", again["jobs"]["rerun"]["if"])
        self.assertIn(read("release.yml")["jobs"]["release-guard"]["name"], rerun.REPORTS)


if __name__ == "__main__":
    unittest.main()
