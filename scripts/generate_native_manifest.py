#!/usr/bin/env python3
"""Write the checksum manifest for the per-platform native-library archives.

    scripts/generate_native_manifest.py --version v0.3.79 --dir release-files

The PHP, Dart and Julia packages carry no native library: their installers
download `libpdf_oxide-<version>-<platform>.tar.gz` from the GitHub Release and
refuse to use it unless its SHA-256 matches the entry for that platform in
`native-manifest.json`, published next to the archives. This script computes
that manifest from the archives the release built, so the hashes describe the
bytes that are actually uploaded.

Output (written to `<dir>/native-manifest.json`):

    {
      "version": "v0.3.79",
      "platforms": {
        "linux-x86_64": {
          "file": "libpdf_oxide-v0.3.79-linux-x86_64.tar.gz",
          "sha256": "<64 lowercase hex digits>"
        },
        ...
      }
    }

Every platform in PLATFORMS must have an archive; a missing one is an error,
not an omitted entry, so a release can never publish a manifest that leaves an
installer without a hash to check.
"""

import argparse
import hashlib
import json
import pathlib
import re
import sys


# The platform keys the installers ask for. Keep in sync with the
# `Package PHP native asset` step of .github/workflows/release.yml.
PLATFORMS = (
    "linux-x86_64",
    "linux-aarch64",
    "darwin-x86_64",
    "darwin-arm64",
    "windows-x64",
)

MANIFEST_NAME = "native-manifest.json"


def archive_name(version, platform):
    return f"libpdf_oxide-{version}-{platform}.tar.gz"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(version, directory, platforms=PLATFORMS):
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", version):
        raise ValueError(f"version must look like vX.Y.Z, got {version!r}")
    entries = {}
    missing = []
    for platform in platforms:
        name = archive_name(version, platform)
        path = directory / name
        if not path.is_file():
            missing.append(name)
            continue
        if path.stat().st_size == 0:
            raise ValueError(f"{name} is empty")
        entries[platform] = {"file": name, "sha256": sha256_of(path)}
    if missing:
        raise FileNotFoundError(
            f"no archive for {len(missing)} platform(s) in {directory}: " + ", ".join(missing)
        )
    return {"version": version, "platforms": entries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="release tag, e.g. v0.3.79")
    parser.add_argument(
        "--dir", required=True, type=pathlib.Path, help="directory holding the archives"
    )
    parser.add_argument(
        "--platforms",
        help="comma-separated platform keys (default: every shipped platform)",
    )
    args = parser.parse_args(argv)
    platforms = tuple(p for p in args.platforms.split(",") if p) if args.platforms else PLATFORMS
    try:
        manifest = build_manifest(args.version, args.dir, platforms)
    except (ValueError, FileNotFoundError) as err:
        print(f"generate_native_manifest: {err}", file=sys.stderr)
        return 1
    out = args.dir / MANIFEST_NAME
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for platform, entry in manifest["platforms"].items():
        print(f"{entry['sha256']}  {entry['file']}  ({platform})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
