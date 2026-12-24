#!/usr/bin/env python3
"""Say where the FIPS crypto library this build made is.

`aws-lc-fips-sys` leaves its library under `target/`, in a folder named after
a hash, and the packages take it from there. A restored build cache holds the
library of the version before beside it after an update, so the first one found
may be the wrong one. The version is the one `Cargo.lock` names and is part of
the file's name; of two builds of that version the later is taken.

    check_fips_library.py <directory> <extension>      extension: lib, dll, dylib

Prints the path of the library, and fails when there is none.
"""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def locked_version(lock):
    """The version of aws-lc-fips-sys in the text of a `Cargo.lock`."""
    found = re.findall(r'^name = "aws-lc-fips-sys"\nversion = "(\d+\.\d+\.\d+)', lock, re.M)
    if len(found) != 1:
        sys.exit(f"Cargo.lock names {len(found)} versions of aws-lc-fips-sys, not one")
    return found[0]


def library(directory, extension, version):
    """The library of `version` under `directory`."""
    prefix = "lib" if extension == "dylib" else ""
    name = f"{prefix}aws_lc_fips_{version.replace('.', '_')}_crypto.{extension}"
    found = [path for path in Path(directory).rglob(name) if path.is_file()]
    if not found:
        sys.exit(f"{name} is not under {directory}")
    return max(found, key=lambda path: path.stat().st_mtime)


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ("lib", "dll", "dylib"):
        sys.exit(__doc__)
    version = locked_version((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    print(library(sys.argv[1], sys.argv[2], version).as_posix())


if __name__ == "__main__":
    main()
