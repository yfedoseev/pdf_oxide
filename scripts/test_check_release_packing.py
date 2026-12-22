"""The packing check, on release.yml itself with one fault put in at a time.

python3 -m unittest scripts/test_check_release_packing.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_release_packing", HERE / "check_release_packing.py"
)
packing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packing)

WORKFLOWS = HERE.parent / ".github/workflows"


def run(changes=()):
    """The exit status with each (old, new) replaced in release.yml."""
    with tempfile.TemporaryDirectory() as scratch:
        for name in ("release.yml", "fips-packages.yml"):
            text = (WORKFLOWS / name).read_text()
            for old, new in changes if name == "release.yml" else ():
                assert old in text, old
                text = text.replace(old, new)
            (Path(scratch) / name).write_text(text)
        return packing.main(["", "--without-pwsh", scratch])


class ReleasePacking(unittest.TestCase):
    def test_the_release_steps_pack_archives_that_pass(self):
        self.assertEqual(run(), 0)

    def test_an_archive_packed_without_a_license_is_caught(self):
        for old in (
            "pdf-oxide pdf-oxide-mcp LICENSE-MIT LICENSE-APACHE NOTICE",
            "lib include LICENSE-MIT LICENSE-APACHE NOTICE",
        ):
            self.assertEqual(run([(old, old.replace(" LICENSE-APACHE", ""))]), 1, old)

    def test_a_step_that_fails_is_caught(self):
        self.assertEqual(run([("mkdir php-stage", "mkdir php-stagee")]), 1)

    def test_an_installer_platform_that_is_not_packed_is_caught(self):
        self.assertNotEqual(run([("php_key=darwin-arm64 ", "php_key=darwin-aarch64 ")]), 0)

    def test_a_new_packing_step_must_be_described(self):
        with self.assertRaises(SystemExit):
            run([("  package-go-ffi:\n", "  package-other:\n")])


if __name__ == "__main__":
    unittest.main()
