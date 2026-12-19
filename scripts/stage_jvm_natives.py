#!/usr/bin/env python3
"""Stage the JVM natives for a release: assets, digest table, classifier jars.

    scripts/stage_jvm_natives.py --version 0.3.79 --natives-dir DIR --require-all \\
        --digests java/src/main/resources/fyi/oxide/pdf/native/natives.sha256 \\
        --assets OUT/assets --classifier-jars OUT/classifiers --license-dir .

    scripts/stage_jvm_natives.py --host target/release/libpdf_oxide_jni.so \\
        --digests ... --release-dir "$RUNNER_TEMP/jni-release"

The Java jar carries no native library. `NativeLoader` downloads the one for
its platform from the GitHub Release of its own version, and loads it only if
its SHA-256 matches the digest table built into the jar. Everything that has to
agree is written here from the same bytes:

* `--assets DIR`: each library as `pdf_oxide_jni-<classifier><ext>`, plus
  `pdf_oxide_jni.sha256` (the digest table; `sha256sum -c` reads it).
* `--digests FILE`: the same digest table, for the jar's resources.
* `--classifier-jars DIR`: `pdf-oxide-<version>-<classifier>.jar` per platform,
  holding the library where `NativeLoader` looks on the classpath, and both
  license texts. Maven Central gets these on minor releases.

`--natives-dir` reads the `<OS>/<ARCH>/<library>` layout of the CI artifacts.
`--native OS/ARCH=PATH` names one library directly, and `--host PATH` names
the library for the machine running the script. CI uses `--host` with
`--release-dir DIR` (the assets go to `DIR/v<version>/`, the layout of a
release download URL) to test the download path with a `file:` URL.
`--version` defaults to the `Cargo.toml` package version. `--require-all` fails unless every
platform in `PLATFORMS` has a library, so a release cannot ship without one.
The output is byte-for-byte reproducible: the entries are sorted, and every
jar entry has a fixed timestamp.
"""

import argparse
import hashlib
import platform
import re
import shutil
import sys
import zipfile
from pathlib import Path


# (OS dir, ARCH dir, classifier, library file name). Kept in step with
# NativeLoader.PLATFORMS (a repository test compares them).
PLATFORMS = (
    ("Linux", "x86_64", "linux-x86_64", "libpdf_oxide_jni.so"),
    ("Linux", "aarch64", "linux-aarch64", "libpdf_oxide_jni.so"),
    ("Mac", "x86_64", "osx-x86_64", "libpdf_oxide_jni.dylib"),
    ("Mac", "aarch64", "osx-aarch64", "libpdf_oxide_jni.dylib"),
    ("Windows", "x86_64", "windows-x86_64", "pdf_oxide_jni.dll"),
)

ASSET_PREFIX = "pdf_oxide_jni-"
CHECKSUM_ASSET = "pdf_oxide_jni.sha256"
RESOURCE_ROOT = "fyi/oxide/pdf/native"
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")
# 1980-01-01, the earliest time a zip entry can carry.
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def asset_name(classifier: str, library: str) -> str:
    return ASSET_PREFIX + classifier + Path(library).suffix


def host_platform() -> tuple:
    """(OS dir, ARCH dir) of this machine, as NativeLoader names them."""
    os_dir = {"Linux": "Linux", "Darwin": "Mac", "Windows": "Windows"}.get(platform.system())
    machine = platform.machine().lower()
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}.get(
        machine
    )
    if os_dir is None or arch is None:
        sys.exit(f"error: no release platform for {platform.system()}/{platform.machine()}")
    return os_dir, arch


def cargo_version() -> str:
    text = (Path(__file__).resolve().parent.parent / "Cargo.toml").read_text()
    m = re.search(r'^\[package\]\s*$.*?^version\s*=\s*"([^"]+)"', text, re.M | re.S)
    if not m:
        sys.exit("error: no [package] version in Cargo.toml; pass --version")
    return m.group(1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def collect(args) -> dict:
    """{(os, arch): path} of the libraries given, checked against PLATFORMS."""
    known = {(p[0], p[1]): p for p in PLATFORMS}
    found = {}
    if args.natives_dir:
        for os_dir, arch, _, library in PLATFORMS:
            path = Path(args.natives_dir) / os_dir / arch / library
            if path.is_file():
                found[(os_dir, arch)] = path
    specs = list(args.native or [])
    if args.host:
        os_dir, arch = host_platform()
        specs.append(f"{os_dir}/{arch}={args.host}")
    for spec in specs:
        key, sep, path = spec.partition("=")
        os_dir, _, arch = key.partition("/")
        if not sep or (os_dir, arch) not in known:
            sys.exit(
                f"error: --native {spec!r}: expected OS/ARCH=PATH with OS/ARCH one of "
                f"{', '.join(o + '/' + a for o, a in known)}"
            )
        path = Path(path)
        if not path.is_file():
            sys.exit(f"error: --native {spec!r}: {path} is not a file")
        found[(os_dir, arch)] = path
    if not found:
        sys.exit("error: no native library given (--natives-dir or --native)")
    if args.require_all:
        missing = [f"{o}/{a}" for o, a, _, _ in PLATFORMS if (o, a) not in found]
        if missing:
            sys.exit(f"error: no library for {', '.join(missing)}; a release needs all of them")
    return found


def digest_table(version: str, found: dict) -> str:
    lines = [f"# pdf_oxide_jni {version}"]
    for os_dir, arch, classifier, library in PLATFORMS:
        if (os_dir, arch) in found:
            lines.append(f"{sha256(found[(os_dir, arch)])}  {asset_name(classifier, library)}")
    return "\n".join(lines) + "\n"


def write_classifier_jar(
    path: Path, version: str, os_dir: str, arch: str, library: str, source: Path, license_dir: Path
) -> None:
    manifest = (
        "Manifest-Version: 1.0\r\n"
        f"Implementation-Title: pdf_oxide_jni {os_dir}/{arch}\r\n"
        f"Implementation-Version: {version}\r\n"
        "\r\n"
    )
    entries = [("META-INF/MANIFEST.MF", manifest.encode())]
    for name in LICENSES:
        text = license_dir / name
        if not text.is_file():
            sys.exit(
                f"error: {text} is missing; the classifier jar redistributes the library and "
                "must carry both license texts"
            )
        entries.append((f"META-INF/{name}", text.read_bytes()))
    entries.append((f"{RESOURCE_ROOT}/{os_dir}/{arch}/{library}", source.read_bytes()))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as jar:
        for name, data in entries:
            info = zipfile.ZipInfo(name, ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            jar.writestr(info, data)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--version", help="the release version, without the leading v (default: Cargo.toml's)"
    )
    ap.add_argument("--natives-dir", help="directory in the <OS>/<ARCH>/<library> layout")
    ap.add_argument("--native", action="append", metavar="OS/ARCH=PATH", help="one library")
    ap.add_argument("--host", metavar="PATH", help="the library for this machine's platform")
    ap.add_argument(
        "--require-all", action="store_true", help="fail unless every platform has a library"
    )
    ap.add_argument("--digests", type=Path, help="write the jar's digest table here")
    ap.add_argument("--assets", type=Path, help="write the release assets into this directory")
    ap.add_argument(
        "--release-dir", type=Path, help="write the release assets into DIR/v<version>/"
    )
    ap.add_argument(
        "--classifier-jars", type=Path, help="write the classifier jars into this directory"
    )
    ap.add_argument(
        "--license-dir", type=Path, default=Path("."), help="where LICENSE-MIT/-APACHE are"
    )
    args = ap.parse_args()
    if args.version is None:
        args.version = cargo_version()
    if args.version.startswith("v"):
        sys.exit("error: --version takes the bare version (0.3.79), not the tag")

    found = collect(args)
    table = digest_table(args.version, found)

    if args.digests:
        args.digests.parent.mkdir(parents=True, exist_ok=True)
        args.digests.write_text(table)
        print(f"wrote {args.digests}")
    if args.release_dir:
        if args.assets:
            sys.exit("error: give --assets or --release-dir, not both")
        args.assets = args.release_dir / f"v{args.version}"
    if args.assets:
        args.assets.mkdir(parents=True, exist_ok=True)
        for os_dir, arch, classifier, library in PLATFORMS:
            if (os_dir, arch) in found:
                dest = args.assets / asset_name(classifier, library)
                shutil.copyfile(found[(os_dir, arch)], dest)
                print(f"wrote {dest}")
        (args.assets / CHECKSUM_ASSET).write_text(table)
        print(f"wrote {args.assets / CHECKSUM_ASSET}")
    if args.classifier_jars:
        args.classifier_jars.mkdir(parents=True, exist_ok=True)
        for os_dir, arch, classifier, library in PLATFORMS:
            if (os_dir, arch) in found:
                dest = args.classifier_jars / f"pdf-oxide-{args.version}-{classifier}.jar"
                write_classifier_jar(
                    dest,
                    args.version,
                    os_dir,
                    arch,
                    library,
                    found[(os_dir, arch)],
                    args.license_dir,
                )
                print(f"wrote {dest}")
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
