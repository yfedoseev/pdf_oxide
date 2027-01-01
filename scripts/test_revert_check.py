"""The steps of revert-check.yml, run on small repositories made here.

python3 -m unittest scripts/test_revert_check.py
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github/workflows/revert-check.yml"
STEPS = {
    step.get("name"): step.get("run")
    for step in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["revert-check"][
        "steps"
    ]
}
FIND = STEPS["Locate the test commit and the tests it adds"]
REQUIRE = STEPS["Require each new test to fail at the test commit"]

# Stands in for cargo: notes its arguments, and a test passes while the fix is
# in src/lib.rs, or where its own file says so. It reads its input to the end,
# as a test may.
CARGO = """#!/bin/bash
echo "$*" >> "$CARGO_CALLS"
cat > /dev/null
name="${@: -1}"
grep -q "broken build" src/lib.rs && { echo "error: could not compile \\`x\\`"; exit 101; }
for file in $(grep -rlw "fn $name" tests src); do
  if grep -q "fixed" src/lib.rs || grep -q "always passes" "$file"; then
    echo "test $name ... ok"
  else
    echo "test $name ... FAILED"
    [ -n "$LONG_OUTPUT" ] && head -c 300000 /dev/zero | tr '\\0' 'x'
  fi
done
exit 0
"""


def test_file(*names, says=""):
    return "".join(f"// {says}\n#[test]\nfn {name}() {{}}\n" for name in names)


class RevertCheck(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = self.root / "repo"
        (self.root / "bin").mkdir()
        cargo = self.root / "bin/cargo"
        cargo.write_text(CARGO, encoding="utf-8")
        cargo.chmod(0o755)
        self.repo.mkdir()
        self.git("init", "--quiet")
        self.base = self.commit({"src/lib.rs": "// faulty\n"})

    def git(self, *arguments):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        done = subprocess.run(
            ["git", *identity, "-c", "commit.gpgsign=false", *arguments],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return done.stdout.strip()

    def commit(self, files):
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def step(self, script, **variables):
        environment = {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "HOME": str(self.root),
            "CARGO_CALLS": str(self.root / "calls"),
            "GITHUB_OUTPUT": str(self.root / "output"),
            **variables,
        }
        (self.root / "output").write_text("", encoding="utf-8")
        return subprocess.run(
            ["bash", "-e", "-c", script],
            cwd=self.repo,
            env=environment,
            capture_output=True,
            text=True,
        )

    def find(self):
        done = self.step(FIND, BASE_SHA=self.base, HEAD_SHA=self.git("rev-parse", "HEAD"))
        self.assertEqual(done.returncode, 0, done.stderr)
        return (self.root / "output").read_text(encoding="utf-8")

    def require(self, commit, *names, **variables):
        """The exit status, the errors reported and the calls of cargo."""
        done = self.step(REQUIRE, TEST_COMMIT=commit, NAMES="\n".join(names), **variables)
        errors = [line for line in done.stdout.splitlines() if line.startswith("::error::")]
        calls = (self.root / "calls").read_text(encoding="utf-8").splitlines()
        return done.returncode, errors, calls

    def test_the_first_commit_that_adds_a_test_is_found_however_long_it_is(self):
        self.commit({"src/other.rs": "// no test\n"})
        long = test_file("test_a", "test_b") + "// a long line of the fixture\n" * 20_000
        first = self.commit({"tests/a.rs": long})
        self.commit({"tests/b.rs": test_file("test_c")})
        found = f"test_commit={first}\nnames<<EOF\ntest_a\ntest_b\nEOF\nskip=false\n"
        self.assertEqual([self.find() for _ in range(5)], [found] * 5)

    def test_a_branch_without_a_new_test_is_skipped(self):
        self.commit({"src/other.rs": "// no test\n"})
        self.assertEqual(self.find(), "skip=true\n")

    def test_the_fix_is_taken_out_of_the_commit_that_holds_its_tests(self):
        commit = self.commit(
            {"src/lib.rs": "// fixed\n", "tests/a.rs": test_file("test_a", "test_b")}
        )
        calls = [f"test --no-fail-fast --test a {name}" for name in ("test_a", "test_b")]
        self.assertEqual(self.require(commit, "test_a", "test_b"), (0, [], calls))

    def test_a_failure_with_long_output_is_seen(self):
        commit = self.commit({"src/lib.rs": "// fixed\n", "tests/a.rs": test_file("test_a")})
        status, errors, _ = self.require(commit, "test_a", LONG_OUTPUT="yes")
        self.assertEqual((status, errors), (0, []))

    def test_a_test_that_passes_without_the_fix_is_refused(self):
        passes = test_file("test_a", says="always passes")
        commit = self.commit({"src/lib.rs": "// fixed\n", "tests/a.rs": passes})
        error = "::error::These tests PASS without the fix, so they do not prove it: test_a"
        self.assertEqual(
            self.require(commit, "test_a"), (1, [error], ["test --no-fail-fast --test a test_a"])
        )

    def test_both_tests_of_one_name_are_run(self):
        commit = self.commit(
            {
                "src/lib.rs": "// fixed\n",
                "tests/a.rs": test_file("test_x", says="always passes"),
                "tests/b.rs": test_file("test_x"),
            }
        )
        error = "::error::These tests PASS without the fix, so they do not prove it: test_x"
        call = "test --no-fail-fast --test a --test b test_x"
        self.assertEqual(self.require(commit, "test_x"), (1, [error], [call]))

    def test_a_test_that_does_not_compile_proves_nothing(self):
        self.commit({"src/lib.rs": "// broken build\n"})
        commit = self.commit({"src/lib.rs": "// fixed\n", "tests/a.rs": test_file("test_a")})
        status, errors, _ = self.require(commit, "test_a")
        error = (
            "::error::These tests do not compile at the test commit, so nothing was proved: test_a"
        )
        self.assertEqual((status, errors), (1, [error]))


if __name__ == "__main__":
    unittest.main()
