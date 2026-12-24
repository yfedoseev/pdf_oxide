"""Packagist keeps the first commit of a version; the release must notice."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_packagist", HERE / "check_packagist.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

RELEASE = yaml.safe_load((HERE.parent / ".github/workflows/release.yml").read_text())["jobs"]


HERE_URL = check.RELEASED_FROM + ".git"


def verdict(found, published=False, same=False):
    return check.verdict(found, "1.2.3", "new", published, lambda url, commit: same)[0]


class Packagist(unittest.TestCase):
    def test_a_version_is_found_with_its_repository_and_commit(self):
        entry = {"version": "v1.2.3", "source": {"url": "u", "reference": "old"}}
        metadata = {"packages": {check.PACKAGE: [entry]}}
        self.assertEqual(check.held(metadata, "1.2.3"), ("u", "old"))
        self.assertIsNone(check.held(metadata, "1.2.4"))

    def test_a_tag_made_again_with_another_package_is_an_error(self):
        for published in (False, True):
            self.assertEqual(verdict((HERE_URL, "old"), published), "error")
            self.assertEqual(verdict((HERE_URL, "old"), published, same=True), "warning")
            self.assertEqual(verdict((HERE_URL, "new"), published), "ok")

    def test_the_package_repository_has_commits_of_its_own(self):
        self.assertEqual(verdict(("https://example.com/split", "s"), True, same=True), "ok")
        self.assertEqual(verdict(("https://example.com/split", "s"), True), "error")

    def test_a_missing_version_is_an_error_only_after_the_release(self):
        self.assertEqual(verdict(None), "ok")
        self.assertEqual(verdict(None, published=True), "error")

    def test_the_package_is_compared_whichever_repository_holds_it(self):
        with tempfile.TemporaryDirectory() as scratch:

            def git(*arguments):
                identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
                return subprocess.run(
                    ["git", "-C", scratch, *identity, "-c", "commit.gpgsign=false", *arguments],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            def commit(files):
                git("rm", "-r", "-q", "--ignore-unmatch", ".")
                for name, text in files.items():
                    path = Path(scratch) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
                git("add", "-A")
                git("commit", "-q", "--allow-empty", "-m", "c")
                return git("rev-parse", "HEAD")

            git("init", "-q")
            ours = {"composer.json": "root", "php/composer.json": "p", "php/src/a.php": "1"}
            first = commit({**ours, "src/lib.rs": "a"})
            elsewhere = commit({**ours, "src/lib.rs": "b"})
            changed = commit({**ours, "php/src/a.php": "2"})
            manifest = commit({**ours, "composer.json": "other"})
            split = commit({"composer.json": "p", "src/a.php": "1", "NOTICE": "n"})
            original, check.git = check.git, lambda *a: git(*a) + "\n"
            try:
                packages = [check.package(c) for c in (first, elsewhere, changed, manifest, split)]
            finally:
                check.git = original
        same = [check.same_package(packages[0], theirs) for theirs in packages]
        self.assertEqual(same, [True, True, False, False, True])

    def test_the_release_asks_before_it_builds_and_after_it_publishes(self):
        def asks(job):
            return [
                s["run"] for s in RELEASE[job]["steps"] if "check_packagist" in s.get("run", "")
            ]

        self.assertEqual(len(asks("validate")), 1)
        self.assertNotIn("--published", asks("validate")[0])
        self.assertIn("--published", asks("verify-packagist")[0])
        self.assertIn("publish-php-split", RELEASE["verify-packagist"]["needs"])

    def test_the_split_never_moves_a_tag(self):
        pushes = [
            line
            for step in RELEASE["publish-php-split"]["steps"]
            for line in step.get("run", "").splitlines()
            if "git push" in line and "refs/tags/" in line
        ]
        self.assertEqual(len(pushes), 1)
        self.assertNotIn("--force", pushes[0])


if __name__ == "__main__":
    unittest.main()
