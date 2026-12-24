#!/usr/bin/env python3
"""The FIPS library packed is the one of the locked version."""

import os
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_fips_library as check  # noqa: E402


class FipsLibrary(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name)

    def put(self, folder, name, age=0):
        path = self.target / "build" / "aws-lc-fips-sys" / folder / "artifacts" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return path

    def test_the_library_an_older_cache_holds_is_not_taken(self):
        self.put("0a", "aws_lc_fips_0_14_4_crypto.dll")
        new = self.put("1b", "aws_lc_fips_0_14_6_crypto.dll", age=10)
        self.put("2c", "aws_lc_fips_0_14_5_crypto.dll")
        self.assertEqual(check.library(self.target, "dll", "0.14.6"), new)

    def test_the_later_of_two_builds_is_taken(self):
        self.put("0a", "aws_lc_fips_0_14_6_crypto.lib", age=10)
        new = self.put("1b", "aws_lc_fips_0_14_6_crypto.lib")
        self.put("2c", "aws_lc_fips_0_14_6_crypto.lib", age=20)
        self.assertEqual(check.library(self.target, "lib", "0.14.6"), new)

    def test_the_macos_library_has_a_prefix(self):
        new = self.put("0a", "libaws_lc_fips_0_14_6_crypto.dylib")
        self.assertEqual(check.library(self.target, "dylib", "0.14.6"), new)

    def test_no_library_of_the_version_is_an_error(self):
        self.put("0a", "aws_lc_fips_0_14_4_crypto.dll")
        with self.assertRaises(SystemExit) as failure:
            check.library(self.target, "dll", "0.14.6")
        self.assertEqual(
            failure.exception.code, f"aws_lc_fips_0_14_6_crypto.dll is not under {self.target}"
        )

    def test_the_version_is_the_locked_one(self):
        package = '[[package]]\nname = "aws-lc-fips-sys"\nversion = "{}"\n'
        other = '[[package]]\nname = "aws-lc-sys"\nversion = "0.48.0"\n'
        self.assertEqual(check.locked_version(other + package.format("0.14.6")), "0.14.6")
        with self.assertRaises(SystemExit) as failure:
            check.locked_version(other)
        self.assertEqual(
            failure.exception.code, "Cargo.lock names 0 versions of aws-lc-fips-sys, not one"
        )


if __name__ == "__main__":
    unittest.main()
