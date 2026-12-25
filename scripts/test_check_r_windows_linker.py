"""The R package refuses the Rust and GNU ld whose library would crash.

python3 -m unittest scripts/test_check_r_windows_linker.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


CONFIGURE = Path(__file__).resolve().parent.parent / "r" / "configure.win"


def configure(rust, linker, **env):
    """Run configure.win with a Rust and a GNU ld that give these versions."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copy(CONFIGURE, root)
        (root / "src").mkdir()
        (root / "configure").write_text("touch src/Makevars\n")
        programs = {
            "bin/rustc": f"echo '{rust}'",
            "bin/R.exe": "echo gcc -std=gnu17",
            "bin/gcc": f"echo '{root}/bin/ld'",
            "bin/ld": f"echo '{linker}'",
        }
        (root / "bin").mkdir()
        for name, text in programs.items():
            (root / name).write_text(f"#!/bin/sh\n{text}\n")
            (root / name).chmod(0o755)
        env = {"PATH": f"{root}/bin:{os.environ['PATH']}", "R_HOME": str(root), **env}
        run = subprocess.run(
            ["sh", "configure.win"], cwd=root, env=env, capture_output=True, text=True
        )
        return run.returncode, (root / "src/Makevars.win").exists(), run.stderr


class RefusesABrokenPair(unittest.TestCase):
    NEW, OLD = "rustc 1.101.0 (0a1b2c3d4 2026-12-20)", "rustc 1.100.1 (0a1b2c3d4 2026-11-20)"

    def test_a_new_rust_with_an_old_linker_is_refused(self):
        status, configured, told = configure(self.NEW, "GNU ld (GNU Binutils) 2.43.1")
        self.assertEqual((status, configured), (1, False))
        self.assertIn("Rust 1.101 and GNU ld 2.43", told)

    def test_pairs_that_work_are_accepted(self):
        for rust, linker in (
            (self.OLD, "GNU ld (GNU Binutils) 2.43.1"),
            (self.NEW, "GNU ld (GNU Binutils) 2.44"),
            (self.NEW, "GNU ld (Rev1, Built by MSYS2 project) 2.45"),
            (self.NEW, "GNU ld version 2.44-3"),
        ):
            self.assertEqual(configure(rust, linker)[:2], (0, True), (rust, linker))

    def test_a_linker_of_unknown_version_is_refused(self):
        self.assertEqual(configure(self.NEW, "some other linker")[0], 1)

    def test_a_library_that_is_given_needs_no_rust(self):
        given = configure(self.NEW, "GNU ld 2.43", PDF_OXIDE_LIB_DIR="lib")
        self.assertEqual(given[:2], (0, True))


if __name__ == "__main__":
    unittest.main()
