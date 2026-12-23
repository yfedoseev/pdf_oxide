#!/usr/bin/env python3
"""The Linux libraries and programs of a release load on the oldest glibc it supports.

    check_glibc_floor.py DIR [DIR ...]

A program linked on a machine names the symbol versions of that machine's
glibc, and does not start on an older one. `ubuntu-latest` moves to a newer
glibc from one day to the next, and everything still builds and passes there.
This reads each ELF file under the directories, in archives too, and fails
when one asks for a glibc newer than FLOOR. A directory with no such file
fails as well: the check would have nothing to read.
"""

import io
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


# Ubuntu 22.04 and Debian 12: the machine the release links on.
FLOOR = (2, 35)

ARCHIVES = (".whl", ".tar.gz", ".tgz", ".tar", ".gem", ".nupkg", ".jar", ".zip")
NEEDED = re.compile(r"\bGLIBC_(\d+)\.(\d+)")


def elf_files(name, data):
    """(name, content) of the ELF files in `data`, itself one or an archive of some."""
    if data.startswith(b"\x7fELF"):
        yield name, data
    elif data.startswith(b"!<arch>\ndebian-binary"):
        at = 8
        while at + 60 <= len(data):
            size = int(data[at + 48 : at + 58])
            if data[at : at + 16].startswith(b"data.tar"):
                yield from elf_files(f"{name}!data.tar", data[at + 60 : at + 60 + size])
            at += 60 + size + size % 2
    elif zipfile.is_zipfile(io.BytesIO(data)) and name.endswith(ARCHIVES):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for entry in z.infolist():
                yield from elf_files(f"{name}!{entry.filename}", z.read(entry))
    elif name.endswith(ARCHIVES):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as t:
            for member in t.getmembers():
                if member.isfile():
                    yield from elf_files(f"{name}!{member.name}", t.extractfile(member).read())


def newest_glibc(data):
    """The newest glibc version the ELF file asks for, (0, 0) for none."""
    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        listed = subprocess.run(
            ["readelf", "--version-info", "--wide", f.name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    return max(((int(a), int(b)) for a, b in NEEDED.findall(listed)), default=(0, 0))


def check(roots):
    """(how many ELF files were read, a line for each that asks for too new a glibc)."""
    read, problems = 0, []
    for root in map(Path, roots):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            for name, data in elf_files(str(path), path.read_bytes()):
                read += 1
                needed = newest_glibc(data)
                if needed > FLOOR:
                    problems.append(
                        f"{name} needs glibc {needed[0]}.{needed[1]}; "
                        f"the release supports {FLOOR[0]}.{FLOOR[1]}"
                    )
    return read, problems


def main(argv):
    if not argv:
        sys.exit(__doc__)
    read, problems = check(argv)
    if not read:
        sys.exit(f"no ELF file under {', '.join(argv)}; the check has nothing to read")
    for line in problems:
        print(f"::error::{line}")
    if problems:
        return 1
    print(f"every one of {read} ELF files loads on glibc {FLOOR[0]}.{FLOOR[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
