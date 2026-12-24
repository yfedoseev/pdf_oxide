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
        self.event, self.others, self.open, self.refuses = "push", [], True, ()

    def jobs(self, _run=None, attempt=None):
        """The jobs of an attempt; one without a machine is a new job each time."""
        attempt = attempt or self.at
        listed = self.attempts[min(attempt, len(self.attempts)) - 1]
        return [{**j, "id": f"{j['id']}-{attempt}"} if j["note"] else j for j in listed]

    def call(self, path, *options):
        if path.endswith("/annotations"):
            wanted = path.split("/")[1]
            return [{"message": j["note"]} for j in self.jobs() if j["id"] == wanted]
        if path.endswith("/rerun-failed-jobs") or path.endswith("/rerun"):
            assert options == ("-X", "POST") and not self.running
            self.asked += 1
            self.paths.append(path)
            if self.asked in self.refuses:
                return False
            self.starting = True
            return None
        if path.startswith("actions/workflows/9/runs?event=pull_request&branch=a%2Fb"):
            return {"workflow_runs": self.others}
        if path.startswith("pulls?state=open&head=me:a%2Fb"):
            return [{}] if self.open else []
        return {
            "status": "in_progress" if self.running else "completed",
            "run_attempt": self.at,
            "run_number": 5,
            "event": self.event,
            "workflow_id": 9,
            "head_branch": "a/b",
            "head_repository": {"id": 1, "owner": {"login": "me"}},
        }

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
        self.assertEqual((run.settle(), run.paths), (0, ["actions/jobs/mac-1/rerun"]))

    def test_a_job_that_took_too_long_is_not_a_person_stopping_it(self):
        slow = job("slow", "cancelled", 9, "The job has exceeded the maximum execution time of 5m")
        run = Run([DROPPED, slow], [job("mac", "success"), slow])
        self.assertEqual((run.settle(), run.asked), (0, 1))

    def test_a_pull_request_s_older_run_is_left_alone(self):
        def other(number, repository=1):
            return {"run_number": number, "head_repository": {"id": repository}}

        for others, is_open, asked in (
            ([other(5), other(4)], True, 1),
            ([other(6), other(5)], True, 0),
            ([other(6, repository=2), other(5)], True, 1),
            ([other(5)], False, 0),
        ):
            run = Run([DROPPED, GUARD], [job("mac", "success")])
            run.event, run.others, run.open = "pull_request", others, is_open
            self.assertEqual((run.settle(), run.asked), (0, asked), (others, is_open))

    def test_a_refused_request_is_made_again_a_few_times(self):
        run = Run([DROPPED, GUARD], [job("mac", "success")])
        run.refuses = (1, 2)
        self.assertEqual((run.settle(), run.asked), (0, 3))
        run = Run([DROPPED, GUARD])
        run.refuses = range(100)
        self.assertEqual((run.settle(), run.asked), (1, rerun.TRIES))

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
        failed = subprocess.CompletedProcess([], 1, stdout="")
        with (
            mock.patch.object(rerun.subprocess, "run", return_value=failed) as asked,
            mock.patch.object(rerun.time, "sleep"),
        ):
            self.assertIs(rerun.api("actions/runs/1/rerun", "-X", "POST"), False)
            self.assertEqual(asked.call_count, 1)
            with self.assertRaises(SystemExit):
                rerun.api("actions/runs/1")
            self.assertEqual(asked.call_count, 1 + rerun.TRIES)

    def test_each_job_has_ten_attempts_of_its_own(self):
        others = [job(n, "cancelled", 0, NO_MACHINE) for n in ("a", "b")]
        failed = job("tests", "failure")

        class OneAtATime(Run):
            """Only the job asked for is new in the next attempt."""

            def __init__(self):
                super().__init__(None)
                self.lists = [[{**o, "id": f"{o['id']}-1"} for o in others] + [failed]]

            def jobs(self, _run=None, attempt=None):
                return self.lists[(attempt or self.at) - 1]

            def call(self, path, *options):
                if path.endswith("/rerun"):
                    asked, number = path.split("/")[2], len(self.lists) + 1
                    self.lists.append(
                        [
                            {**j, "id": f"{j['name']}-{number}"} if j["id"] == asked else j
                            for j in self.lists[-1]
                        ]
                    )
                return super().call(path, *options)

        run = OneAtATime()
        self.assertEqual((run.settle(), run.asked), (1, 2 * (rerun.ATTEMPTS - 1)))
        self.assertEqual(rerun.ATTEMPTS, 10)

    def test_a_job_repeated_within_the_run_is_left_to_that(self):
        first = job("macOS, a", "cancelled", 0, NO_MACHINE)
        second = job("macOS, a (second attempt)", "cancelled", 0, NO_MACHINE)
        for last in (job("macOS, a (third attempt)", "success"), second):
            run = Run([first, second, last, job("CI success", "failure")])
            self.assertEqual((run.settle(), run.asked), (0, 0))
        run = Run(
            [first, second, DROPPED],
            [first, second, job("mac", "success")],
        )
        self.assertEqual((run.settle(), run.asked), (0, 1))

    def test_the_workflow_covers_every_run_but_an_unapproved_update(self):
        workflows = HERE.parent / ".github/workflows"
        read = lambda name: yaml.safe_load((workflows / name).read_text())  # noqa: E731
        again = read("rerun-dropped.yml")
        covered = {
            "release.yml": "release-guard",
            "ci.yml": "ci-success",
            "bindings.yml": "bindings-success",
            "quality.yml": "quality-success",
        }
        self.assertEqual(
            set(again[True]["workflow_run"]["workflows"]),
            {read(f)["name"] for f in (*covered, "publish-dart.yml")},
        )
        self.assertEqual({read(f)["jobs"][j]["name"] for f, j in covered.items()}, rerun.REPORTS)
        condition = again["jobs"]["rerun"]["if"]
        self.assertIn("workflow_run.triggering_actor.login != 'dependabot[bot]'", condition)


if __name__ == "__main__":
    unittest.main()
