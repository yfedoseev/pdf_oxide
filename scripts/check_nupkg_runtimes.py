#!/usr/bin/env python3
"""The NuGet package packs the native library of every runtime.

The csproj packs a native library only if its file exists, so a package built
without one of them is still a valid package, one that fails for every user of
that runtime. This opens the package and fails when the library of any of the
six runtimes, or of the named ones, is missing.

    check_nupkg_runtimes.py DIR [RUNTIME ...]

DIR holds exactly one .nupkg. A RUNTIME is named as in the package: linux-x64.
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


def libraries_of(runtimes):
    """The libraries of the named runtimes, of all of them when none is named."""
    by_name = {path.split("/")[1]: path for path in RUNTIME_LIBRARIES}
    unknown = [name for name in runtimes if name not in by_name]
    if unknown:
        sys.exit(f"no such runtime: {', '.join(unknown)}")
    return [by_name[name] for name in runtimes or by_name]


def missing_libraries(names, libraries=RUNTIME_LIBRARIES):
    """The runtime libraries a package listing lacks."""
    present = set(names)
    return [path for path in libraries if path not in present]


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    libraries = libraries_of(argv[2:])
    packages = sorted(Path(argv[1]).glob("*.nupkg"))
    if len(packages) != 1:
        print(f"expected exactly one .nupkg in {argv[1]}, found {[p.name for p in packages]}")
        return 1
    with zipfile.ZipFile(packages[0]) as package:
        missing = missing_libraries(package.namelist(), libraries)
    for path in missing:
        print(f"{packages[0]} is missing {path}")
    if missing:
        return 1
    print(f"all {len(libraries)} runtimes packed in {packages[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
