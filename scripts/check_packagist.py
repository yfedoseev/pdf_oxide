#!/usr/bin/env python3
"""Whether Packagist gives PHP users the package of this release.

    check_packagist.py VERSION COMMIT [--published] [--wait SECONDS]

Packagist reads a tag within seconds of its push and then keeps that commit for
good: a tag deleted and made again at another commit is refused, and Composer
goes on installing the first one. So:

* before a release, a version Packagist already holds with another package is
  an error: the fix needs the next version number;
* after it (`--published`), a version Packagist lacks is one too.

Another commit with the same package files is only a warning: what Composer
installs is what was released. Run from a checkout of COMMIT.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


PACKAGE = "oxide/pdf-oxide"
RELEASED_FROM = "https://github.com/yfedoseev/pdf_oxide"
METADATA = f"https://repo.packagist.org/p2/{PACKAGE}.json"
# What scripts/split_php_package.sh adds to php/ in the package repository.
ADDED_BY_THE_SPLIT = {"LICENSE-MIT", "LICENSE-APACHE", "NOTICE"}


def held(metadata, version):
    """(repository, commit) Packagist holds for the version, or None."""
    for entry in metadata["packages"][PACKAGE]:
        if entry["version"].removeprefix("v") == version:
            return entry["source"]["url"], entry["source"]["reference"]
    return None


def fetch_metadata():
    # A time in the address: the CDN may keep the answer from before the tag.
    request = urllib.request.Request(
        f"{METADATA}?t={int(time.time())}", headers={"User-Agent": "pdf_oxide-release-ci"}
    )
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.load(answer)


def git(*arguments):
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


def tree(where):
    """{name: object id} of a directory in git."""
    rows = (line.split("\t", 1) for line in git("ls-tree", where).splitlines())
    return {name: entry.split()[2] for entry, name in rows}


def package(commit):
    """The files Composer installs from a commit of either repository."""
    root = tree(commit)
    if "php" in root:
        # The root composer.json points Composer at php/.
        return {**tree(f"{commit}:php"), "(root) composer.json": root["composer.json"]}
    return {name: entry for name, entry in root.items() if name not in ADDED_BY_THE_SPLIT}


def same_package(ours, theirs):
    """The split has no root composer.json, so that one counts only if both have it."""
    if "(root) composer.json" not in theirs:
        ours = {name: entry for name, entry in ours.items() if name != "(root) composer.json"}
    return ours == theirs


def verdict(found, version, commit, published, same):
    """(status, message); `same(url, commit)` compares the package files."""
    if found is None:
        if published:
            return "error", f"Packagist has no {version} of {PACKAGE}: PHP users do not get it"
        return "ok", f"Packagist has no {version} yet"
    url, reference = found
    if reference == commit:
        return "ok", f"Packagist holds {version} at this commit"
    if same(url, reference):
        if url.removesuffix(".git") != RELEASED_FROM:
            return "ok", f"Packagist holds the package of {version}, from {url}"
        return "warning", (
            f"Packagist holds {version} at {reference}, not at {commit}, and will not move it; "
            "the PHP package is the same in both"
        )
    return "error", (
        f"Packagist holds {version} at {reference} with another PHP package, and will not move "
        "it. Release the fix under the next version; do not make the tag again"
    )


def fetched_is_same(commit):
    def same(url, reference):
        git("fetch", "--quiet", "--depth=1", url, reference)
        return same_package(package(commit), package(reference))

    return same


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("commit")
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--wait", type=int, default=0)
    arguments = parser.parse_args()
    end = time.monotonic() + arguments.wait
    while True:
        try:
            status, message = verdict(
                held(fetch_metadata(), arguments.version),
                arguments.version,
                arguments.commit,
                arguments.published,
                fetched_is_same(arguments.commit),
            )
        except (
            OSError,
            urllib.error.URLError,
            ValueError,
            KeyError,
            subprocess.CalledProcessError,
        ) as e:
            detail = getattr(e, "stderr", None) or e
            status, message = "error", f"could not compare with Packagist: {detail}"
        if status != "error" or time.monotonic() >= end:
            break
        time.sleep(30)
    print(message if status == "ok" else f"::{status}::{message}")
    return status == "error"


if __name__ == "__main__":
    sys.exit(main())
