"""A macOS job that passed in this run is not asked for again.

python3 -m unittest scripts/test_passed_earlier.py
"""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("passed_earlier", HERE / "passed_earlier.py")
earlier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(earlier)


def job(name, conclusion):
    return {"name": name, "conclusion": conclusion}


class PassedEarlier(unittest.TestCase):
    def test_a_later_attempt_counts_and_another_job_does_not(self):
        for jobs, passed in (
            ([job("macOS, a", "cancelled"), job("macOS, a (third attempt)", "success")], True),
            ([job("macOS, a", "success")], True),
            ([job("macOS, a", "cancelled"), job("macOS, a (second attempt)", "failure")], False),
            ([job("macOS, a and b", "success")], False),
            ([job("macOS, a (did it pass earlier?)", "success")], False),
            ([job("macOS, a", None)], False),
            ([], False),
        ):
            self.assertEqual(earlier.passed("macOS, a", jobs), passed, jobs)

    def written(self, listed, since="1", attempt="3"):
        with tempfile.NamedTemporaryFile("r") as out:
            env = {
                "SINCE": since,
                "GITHUB_RUN_ATTEMPT": attempt,
                "GITHUB_RUN_ID": "7",
                "GITHUB_OUTPUT": out.name,
            }
            earlier.main("macOS, a", env, listed)
            return out.read()

    def test_only_attempts_since_all_jobs_ran_count(self):
        asked = []

        def listed(run, attempt):
            asked.append((run, attempt))
            return [job("macOS, a", "success" if attempt == 1 else "cancelled")]

        self.assertEqual(self.written(listed), "passed=true\n")
        asked.clear()
        self.assertEqual(self.written(listed, since="2"), "passed=false\n")
        self.assertEqual(asked, [("7", 2)])

    def test_the_job_runs_when_github_does_not_answer(self):
        def silent(run, attempt):
            raise subprocess.CalledProcessError(1, "gh")

        self.assertEqual(self.written(silent), "passed=false\n")
        self.assertEqual(self.written(silent, since=""), "passed=false\n")


if __name__ == "__main__":
    unittest.main()
