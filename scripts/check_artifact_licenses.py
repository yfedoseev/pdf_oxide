#!/usr/bin/env python3
"""Every release artifact carries the license texts.

The library is dual-licensed (MIT or Apache-2.0), and both licenses require
their text to travel with the software. This opens each archive under the
given directories — crates, wheels, sdists, npm tarballs, gems, NuGet
packages, jars, zips and tarballs of native libraries — and fails when one
holds no MIT text or no Apache-2.0 text.

    check_artifact_licenses.py DIR [DIR ...]

A file is taken for a license text by its name (LICENSE, LICENSE-MIT,
LICENSE-APACHE, LICENSE.txt, COPYING, ...) and its content (the MIT
permission notice, the Apache License, Version 2.0 heading); one file may
carry both.
"""

import io
import sys
import tarfile
import zipfile
from pathlib import Path


ARCHIVES = (".crate", ".whl", ".tar.gz", ".tgz", ".gem", ".nupkg", ".jar", ".zip")
MIT = b"Permission is hereby granted, free of charge"
APACHE = b"Apache License"


def is_license_name(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].upper()
    return base.startswith(("LICENSE", "LICENCE", "COPYING"))


def texts_in_zip(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if is_license_name(info.filename) and info.file_size < 1_000_000:
                yield z.read(info)


def texts_in_tar(data: bytes):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as t:
        for member in t.getmembers():
            if not member.isfile() or member.size > 50_000_000:
                continue
            if is_license_name(member.name) and member.size < 1_000_000:
                f = t.extractfile(member)
                if f:
                    yield f.read()
            elif member.name.endswith("data.tar.gz"):
                # A gem is a tar holding data.tar.gz, where its files are.
                f = t.extractfile(member)
                if f:
                    yield from texts_in_tar(f.read())


def license_texts(path: Path):
    data = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(data)):
        return list(texts_in_zip(data))
    return list(texts_in_tar(data))


def main(argv):
    if not argv:
        sys.exit(__doc__)
    archives = [
        p
        for root in map(Path, argv)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name.endswith(ARCHIVES)
    ]
    if not archives:
        sys.exit(f"no release archive under {', '.join(argv)}; the check has nothing to read")
    missing = []
    for p in archives:
        try:
            texts = license_texts(p)
        except (zipfile.BadZipFile, tarfile.TarError, OSError) as e:
            missing.append(f"{p}: unreadable archive ({e})")
            continue
        has_mit = any(MIT in t for t in texts)
        has_apache = any(APACHE in t for t in texts)
        if not (has_mit and has_apache):
            lacks = [n for n, ok in (("MIT", has_mit), ("Apache-2.0", has_apache)) if not ok]
            missing.append(f"{p}: no {' or '.join(lacks)} license text")
    for line in missing:
        print(line)
    if missing:
        return 1
    print(f"every one of {len(archives)} archives carries both license texts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
