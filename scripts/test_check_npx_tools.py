"""A tool that CI runs by `npx NAME` is in js/package-lock.json.

`npx` downloads a tool that is not installed, in the newest version and with the
newest version of each dependency. A build then fails with the registry, or
changes with it. `npx --yes` asks for the download and is not looked at here.
"""

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TOOL = re.compile(r"\bnpx ([a-z@][\w@/.-]*)")


def installed_tools(lock):
    """The commands that `npm ci` installs."""
    tools = set()
    for path, package in lock["packages"].items():
        commands = package.get("bin", {})
        if isinstance(commands, str):
            commands = {path.rsplit("/", 1)[-1]: commands}
        tools.update(commands)
    return tools


def tools_run_in(text):
    lines = (line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return {name for line in lines for name in TOOL.findall(line)}


class NpxToolsAreLocked(unittest.TestCase):
    def test_ci_downloads_no_tool_it_does_not_ask_for(self):
        installed = installed_tools(json.loads((ROOT / "js/package-lock.json").read_text()))
        files = sorted((ROOT / ".github").rglob("*.yml"))
        unlocked = {
            str(file.relative_to(ROOT)): sorted(missing)
            for file in files
            if (missing := tools_run_in(file.read_text()) - installed)
        }
        self.assertEqual(unlocked, {})

    def test_the_tools_of_a_step_are_found(self):
        step = "run: |\n  # npx none\n  (cd js && npx node-gyp rebuild)\n  npx --yes publint\n"
        self.assertEqual(tools_run_in(step), {"node-gyp"})


if __name__ == "__main__":
    unittest.main()
