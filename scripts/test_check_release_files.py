"""What decides whether a release job may upload, and whether it already has."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


files, published = load("check_release_files"), load("already_published")


class ReleaseFiles(unittest.TestCase):
    def test_a_file_that_is_out_is_not_replaced_by_another(self):
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "a.zip").write_bytes(b"one")
            (Path(scratch) / "new.zip").write_bytes(b"new")
            same = "sha256:" + hashlib.sha256(b"one").hexdigest()
            for digest, names in ((same, []), ("sha256:0", ["a.zip"]), (None, ["a.zip"])):
                assets = [{"name": "a.zip", "digest": digest}, {"name": "theirs", "digest": "x"}]
                self.assertEqual(files.replaced(assets, scratch), names)
            self.assertEqual(files.replaced(None, scratch), [])


class AlreadyPublished(unittest.TestCase):
    def test_only_a_clear_answer_counts(self):
        for answers, expected in (([200], True), ([404], False), ([503, "reset", 200], True)):
            ask = mock.Mock(side_effect=answers)
            self.assertEqual(published.already("u", ask, lambda _: None), expected)

    def test_a_registry_that_is_down_is_an_error(self):
        waits = []
        with self.assertRaises(SystemExit):
            published.already("u", lambda _: 503, waits.append)
        self.assertEqual(len(waits), published.TRIES - 1)


if __name__ == "__main__":
    unittest.main()
