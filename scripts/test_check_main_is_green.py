"""A release starts only at a commit whose checks have all passed."""

import importlib.util
import unittest
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("green", HERE / "check_main_is_green.py")
green = importlib.util.module_from_spec(spec)
spec.loader.exec_module(green)


def run(status="completed", said="success"):
    """A run whose aggregate job says `said`. GitHub marks one as failed when it
    dropped a job once, though a later attempt of the job passed."""
    return {"status": status, "conclusion": "failure", "said": said, "html_url": "a link"}


def problem(runs, changed=None):
    """The answer for commit `c3`, whose parents are `c2` and `c1`."""
    return green.problem(
        "ci.yml",
        "c3",
        runs=lambda _workflow, commit: runs.get(commit, []),
        result=lambda run, _job: run["said"],
        changed=lambda commit: (changed or {}).get(commit, ["src/lib.rs"]),
        parent=lambda commit: f"c{int(commit[1:]) - 1}",
    )


class MainIsGreen(unittest.TestCase):
    def test_only_a_run_that_passed_will_do(self):
        self.assertIsNone(problem({"c3": [run()]}))
        for bad in (
            run("in_progress", None),
            run("queued", None),
            run(said=None),
            run(said="failure"),
            run(said="cancelled"),
        ):
            self.assertIsNotNone(problem({"c3": [bad], "c2": [run()]}))

    def test_the_newest_run_counts(self):
        self.assertIsNone(problem({"c3": [run(), run(said="failure")]}))
        self.assertIsNotNone(problem({"c3": [run(said="failure"), run()]}))

    def test_a_commit_without_a_run_is_answered_for_only_if_it_is_documentation(self):
        runs = {"c1": [run()]}
        papers = {"c3": ["docs/a.txt", "README.md"], "c2": ["CHANGELOG.md"]}
        self.assertIsNone(problem(runs, papers))
        self.assertIsNotNone(problem(runs, {**papers, "c2": ["README.md", "src/lib.rs"]}))
        self.assertIsNotNone(problem(runs, {**papers, "c2": []}))

    def test_the_job_asked_waits_for_all_the_others(self):
        for name, job in green.WORKFLOWS.items():
            workflow = yaml.safe_load((HERE.parent / ".github/workflows" / name).read_text())
            self.assertIn(job, [j.get("name") for j in workflow["jobs"].values()])

    def test_the_paths_are_those_the_workflows_leave_out(self):
        for name in green.WORKFLOWS:
            on = yaml.safe_load((HERE.parent / ".github/workflows" / name).read_text())[True]
            for pattern in on["push"].get("paths-ignore") or []:
                path = pattern.replace("**/", "a/b/").replace("**", "a/b").replace("*", "x")
                self.assertTrue(green.DOCUMENTATION.fullmatch(path), pattern)
        for path in ("src/lib.rs", "php/composer.json", "src/docs/a.rs", "docs"):
            self.assertIsNone(green.DOCUMENTATION.fullmatch(path), path)


if __name__ == "__main__":
    unittest.main()
