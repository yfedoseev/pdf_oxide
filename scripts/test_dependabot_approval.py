"""A Dependabot update builds nothing, and passes nothing, before the owner approves it.

python3 -m unittest scripts/test_dependabot_approval.py
"""

import re
import unittest
from pathlib import Path

import yaml


WORKFLOWS = Path(__file__).resolve().parent.parent / ".github/workflows"
APPROVAL = WORKFLOWS / "approve-dependabot.yml"
# These judge a fix's own test and changelog entry, which an update has neither of.
NOT_FOR_UPDATES = {"changelog.yml", "revert-check.yml"}


class Approval(unittest.TestCase):
    def gated(self):
        """The workflows whose jobs skip a pull request run that Dependabot started."""
        return {
            p.name
            for p in WORKFLOWS.glob("*.yml")
            if "github.triggering_actor != 'dependabot[bot]'" in p.read_text()
        } - NOT_FOR_UPDATES

    def test_the_approval_starts_every_workflow_that_waits_for_it(self):
        started = re.search(r"for workflow in (.*); do", APPROVAL.read_text())[1].split()
        self.assertEqual(set(started), self.gated())

    def test_what_was_not_built_does_not_pass(self):
        for name in self.gated():
            jobs = yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]
            last = [j for n, j in jobs.items() if n.endswith("-success")]
            self.assertEqual(len(last), 1, name)
            first = last[0]["steps"][0]
            self.assertIn("triggering_actor == 'dependabot[bot]'", first.get("if", ""), name)
            self.assertIn("exit 1", first["run"], name)
            # Started again by a person, that job alone still finds nothing built.
            always = re.findall(r"needs\.([\w-]+)\.result == 'skipped'", first["if"])
            self.assertTrue(always, name)
            for job in always:
                self.assertEqual(
                    jobs[job]["if"], "${{ github.triggering_actor != 'dependabot[bot]' }}", job
                )

    def test_only_the_owner_approves_and_nothing_of_the_update_is_run(self):
        job = yaml.safe_load(APPROVAL.read_text())["jobs"]["start"]
        for part in (
            "review.state == 'approved'",
            "review.author_association == 'OWNER'",
            "pull_request.user.login == 'dependabot[bot]'",
            "review.commit_id == github.event.pull_request.head.sha",
        ):
            self.assertIn(part, job["if"])
        self.assertFalse([s for s in job["steps"] if "uses" in s])


if __name__ == "__main__":
    unittest.main()
