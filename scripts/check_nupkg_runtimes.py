#!/usr/bin/env python3
"""The NuGet package packs the native library of every runtime.

The csproj packs a native library only if its file exists, so a package built
without one of them is still a valid package, one that fails for every user of
that runtime. This opens the package and fails when any of the six runtimes'
libraries is missing.

    check_nupkg_runtimes.py DIR

DIR holds exactly one .nupkg.
"""

import sys
import zipfile
from pathlib import Path


RUNTIME_LIBRARIES = (
    "runtimes/win-x64/native/pdf_oxide.dll",
    "runtimes/win-arm64/native/pdf_oxide.dll",
    "runtimes/linux-x64/native/libpdf_oxide.so",
    "runtimes/linux-arm64/native/libpdf_oxide.so",
    "runtimes/osx-x64/native/libpdf_oxide.dylib",
    "runtimes/osx-arm64/native/libpdf_oxide.dylib",
)


def missing_libraries(names):
    """The runtime libraries a package listing lacks."""
    present = set(names)
    return [path for path in RUNTIME_LIBRARIES if path not in present]


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    packages = sorted(Path(argv[1]).glob("*.nupkg"))
    if len(packages) != 1:
        print(f"expected exactly one .nupkg in {argv[1]}, found {[p.name for p in packages]}")
        return 1
    with zipfile.ZipFile(packages[0]) as package:
        missing = missing_libraries(package.namelist())
    for path in missing:
        print(f"{packages[0]} is missing {path}")
    if missing:
        return 1
    print(f"all six runtimes packed in {packages[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
