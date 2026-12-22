#!/usr/bin/env python3
"""Release preconditions a pull request can check.

A tag runs steps a pull request never does. Two of them have stopped a
release, and both can be read without building anything:

* every crate the release publishes packages with the license texts, so the
  published crate carries them (`cargo package --list`);
* the package lists the crate's build script, without which it compiles with
  cfgs the script sets (the legacy decryption algorithms) silently off;
* the Homebrew and Scoop templates have every placeholder filled by the
  release workflow, and render to valid JSON / Ruby;
* the platforms the release packages native libraries for are the ones the
  native-library manifest requires, so the manifest step cannot reject a
  release the packaging steps produced;
* `release-guard` waits on every job in release.yml, so a job added to the
  workflow cannot fail unseen.

    check_release_preflight.py

Run from the repository root.
"""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


WORKFLOW = Path(".github/workflows/release.yml")
CRATES = ("pdf_oxide", "pdf_oxide_cli", "pdf_oxide_mcp")
LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE")


def missing_sources(listing: str, crate_dir: Path):
    """The build script, if the crate has one, when a package listing lacks it."""
    names = set(listing.split())
    return [f for f in ("build.rs",) if (crate_dir / f).exists() and f not in names]


def missing_licenses(listing: str):
    """The license texts a `cargo package --list` output lacks."""
    names = set(listing.split())
    return [f for f in LICENSE_FILES if f not in names]


def jobs_unguarded(text: str):
    """Jobs the release guard does not wait on, and names it waits on that are no job."""
    body = text.split("\njobs:\n", 1)[1]
    jobs = set(re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", body, re.M)) - {"release-guard"}
    guard = body.split("\n  release-guard:", 1)[1]
    needs = set(re.findall(r"- (\S+)", re.search(r"needs:\n((?:      - .*\n)+)", guard).group(1)))
    return sorted(jobs - needs), sorted(needs - jobs)


TEMPLATES = Path(".github/templates")
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def unfilled(template: str, workflow: str):
    """Placeholders of a template that no `s/{{NAME}}/` in the workflow fills."""
    filled = set(re.findall(r"s/\{\{([A-Z0-9_]+)\}\}/", workflow))
    return sorted(set(PLACEHOLDER.findall(template)) - filled)


def php_keys(workflow: str):
    """The platform keys the `Package PHP native asset` step names."""
    return sorted(set(re.findall(r"php_key=([a-z0-9_-]+)", workflow)))


def manifest_platforms():
    """The platforms scripts/generate_native_manifest.py requires an archive for."""
    spec = importlib.util.spec_from_file_location(
        "generate_native_manifest", Path(__file__).with_name("generate_native_manifest.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sorted(module.PLATFORMS)


def main():
    problems = []
    for crate in CRATES:
        listing = subprocess.run(
            ["cargo", "package", "-p", crate, "--list", "--allow-dirty"],
            capture_output=True,
            text=True,
        )
        if listing.returncode:
            problems.append(f"{crate}: cargo package failed: {listing.stderr.strip()[-300:]}")
            continue
        crate_dir = Path(".") if crate == "pdf_oxide" else Path(crate)
        for name in missing_sources(listing.stdout, crate_dir):
            problems.append(f"{crate}: the published crate lacks {name}, which the build needs")
        lacking = missing_licenses(listing.stdout)
        if lacking:
            problems.append(f"{crate}: the published crate lacks {', '.join(lacking)}")
    workflow = WORKFLOW.read_text()
    for template in sorted(TEMPLATES.glob("pdf-oxide.*")):
        text = template.read_text()
        left = unfilled(text, workflow)
        if left:
            problems.append(f"{template}: {', '.join(left)} filled by no step of release.yml")
        rendered = PLACEHOLDER.sub("0" * 64, text)
        if template.suffix == ".json":
            try:
                json.loads(rendered)
            except ValueError as e:
                problems.append(f"{template}: does not render to JSON ({e})")
        elif template.suffix == ".rb" and shutil.which("ruby"):
            check = subprocess.run(["ruby", "-c"], input=rendered, capture_output=True, text=True)
            if check.returncode:
                problems.append(f"{template}: does not render to Ruby ({check.stderr.strip()})")
    packaged, required = php_keys(workflow), manifest_platforms()
    if packaged != required:
        problems.append(
            f"native libraries are packaged for {packaged}, but the manifest requires {required}"
        )
    unguarded, unknown = jobs_unguarded(workflow)
    if unguarded:
        problems.append(f"release-guard does not wait on: {', '.join(unguarded)}")
    if unknown:
        problems.append(f"release-guard waits on jobs that do not exist: {', '.join(unknown)}")
    for p in problems:
        print(p)
    if problems:
        return 1
    print("release preconditions hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
