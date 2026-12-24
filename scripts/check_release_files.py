#!/usr/bin/env python3
"""A release that is out keeps its files.

    check_release_files.py TAG DIR

Installers and the Java loader hold the SHA-256 of the files they download, so a
file replaced after the release breaks every copy already installed. A release run
again may add files that are missing; one that is there must be the same as in DIR.
A draft is not out, and GitHub does not find it by its tag.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def assets_of(tag):
    """The files of the published release, or None when there is none."""
    done = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/releases/tags/{tag}"],
        capture_output=True,
        text=True,
    )
    if done.returncode == 0:
        return json.loads(done.stdout)["assets"]
    if "HTTP 404" in done.stderr:
        return None
    raise SystemExit(f"::error::cannot read the release {tag}: {done.stderr.strip()}")


def replaced(assets, directory):
    """Names of the files that would take the place of another."""
    names = []
    for asset in assets or []:
        ours = Path(directory) / asset["name"]
        if ours.is_file():
            digest = "sha256:" + hashlib.sha256(ours.read_bytes()).hexdigest()
            if asset.get("digest") != digest:
                names.append(asset["name"])
    return names


def main(tag, directory):
    names = replaced(assets_of(tag), directory)
    if names:
        print(f"::error::{tag} is out with other files under these names: {', '.join(names)}")
        print("Its installers hold the digests of those. Release under the next version.")
        return 1
    print(f"no file of {tag} is replaced")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
