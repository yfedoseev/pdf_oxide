#!/usr/bin/env python3
"""No workflow may cancel a check that nothing newer replaces."""

import unittest
from pathlib import Path

import yaml


WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def workflows():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        yield path.name, yaml.safe_load(path.read_text(encoding="utf-8"))


class Cancellation(unittest.TestCase):
    def test_a_failed_matrix_entry_leaves_the_others_running(self):
        stops = [
            f"{name}: {job}"
            for name, workflow in workflows()
            for job, body in workflow["jobs"].items()
            if "matrix" in body.get("strategy", {})
            and body["strategy"].get("fail-fast", True) is not False
        ]
        self.assertEqual(stops, [])

    def test_builds_of_main_and_of_a_tag_are_not_cancelled(self):
        only_pull_requests = "${{ github.event_name == 'pull_request' }}"
        checked = 0
        for name, workflow in workflows():
            if name not in {
                "bindings.yml",
                "ci.yml",
                "quality.yml",
                "release.yml",
            }:
                continue
            checked += 1
            cancels = workflow["concurrency"].get("cancel-in-progress", False)
            self.assertIn(cancels, (False, only_pull_requests), name)
        self.assertEqual(checked, 4)


if __name__ == "__main__":
    unittest.main()
