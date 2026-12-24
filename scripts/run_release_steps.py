#!/usr/bin/env python3
"""Run steps of a release.yml job as the release has them.

    run_release_steps.py JOB [--matrix KEY=VALUE] [STEP ...]

Much of what a release does used to run for the first time at the tag:
installing the Go library from its packed archive, collecting the npm package,
assembling the CocoaPods framework, linking for targets no pull request
builds. Pull requests and pushes to main run those steps through this, so what
they check cannot drift from what the release does: the text comes from
release.yml.

The named steps run in order (every `run:` step of the job when none is named),
in the current directory or the step's `working-directory`, with the job's and
the step's `env:`. `--matrix` picks the entry of the job's matrix, by any of
its values. Expressions may read `matrix.*`, `runner.os`, the version and the
outputs of earlier steps; anything else, a secret above all, is an error and
not a guess, so no step that publishes can run through this.

NOT_RUN lists each step of release.yml that no pull request runs through this
script by its name, with what covers it instead or why nothing can; the tests
hold it and the workflows to each other.
"""

import argparse
import itertools
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")


def version():
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'(?m)^version = "([^"]+)"', text).group(1)


TOKEN = re.compile(
    r"\s*(?:(?P<text>'(?:[^']|'')*')|(?P<op>==|!=|&&|\|\||[(),])|(?P<name>[A-Za-z_][\w.-]*))"
)
OPERATORS = {"&&": " and ", "||": " or "}
FUNCTIONS = {"contains": lambda a, b: b in a, "startsWith": lambda a, b: a.startswith(b)}


def evaluate(expression, known, where):
    """The value of a workflow expression made of strings, names and ==, !=, &&, ||."""
    python, names, at = "", {}, 0
    while at < len(expression.rstrip()):
        token = TOKEN.match(expression, at)
        if token is None:
            raise SystemExit(f"{where}: cannot read the expression `{expression}`")
        at = token.end()
        if token["text"]:
            python += repr(token["text"][1:-1].replace("''", "'"))
        elif token["op"]:
            python += OPERATORS.get(token["op"], token["op"])
        elif token["name"] in FUNCTIONS:
            python += token["name"]
        elif token["name"] in known or token["name"].startswith("matrix."):
            # GitHub reads a key the matrix entry does not have as empty.
            key = f"v{len(names)}"
            names[key] = str(known.get(token["name"], ""))
            python += key
        else:
            raise SystemExit(f"{where} reads `{token['name']}`, which cannot be filled in")
    return str(eval(python, {"__builtins__": {}}, {**names, **FUNCTIONS}))


def fill(text, known, where):
    return EXPRESSION.sub(lambda found: evaluate(found.group(1), known, where), str(text))


def matrix_entry(definition, wanted, job):
    """The one entry of the job's matrix that has every KEY=VALUE of `wanted`."""
    matrix = (definition.get("strategy") or {}).get("matrix") or {}
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    entries = [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]
    entries = [e for e in entries if e] + matrix.get("include", [])
    if not entries:
        if wanted:
            raise SystemExit(f"release.yml's `{job}` has no matrix")
        return {}
    found = [e for e in entries if all(str(e.get(k)) == v for k, v in wanted.items())]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} entries of `{job}`'s matrix match {wanted}; name one")
    return found[0]


def read_outputs(path):
    """NAME=value lines a step wrote to its GITHUB_OUTPUT or GITHUB_ENV file."""
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return dict(pairs)


def run(job, matrix, wanted, workflow=WORKFLOW):
    definition = yaml.safe_load(Path(workflow).read_text(encoding="utf-8"))["jobs"].get(job)
    if definition is None:
        raise SystemExit(f"release.yml has no job `{job}`")
    steps = [s for s in definition["steps"] if "run" in s]
    if wanted:
        named = {s.get("name"): s for s in steps}
        missing = [w for w in wanted if w not in named]
        if missing:
            raise SystemExit(f"`{job}` has no step {', '.join(map(repr, missing))}")
        steps = [named[w] for w in wanted]
    known = {f"matrix.{k}": v for k, v in matrix_entry(definition, matrix, job).items()}
    systems = {"Darwin": "macOS", "Windows": "Windows"}
    known["runner.os"] = systems.get(platform.system(), "Linux")
    known["needs.validate.outputs.version"] = version()
    known["github.workspace"] = str(Path.cwd())
    # On a runner the variable is already set, and wins.
    environment = {"GITHUB_WORKSPACE": str(Path.cwd()), **os.environ}
    environment.update({k: fill(v, known, job) for k, v in (definition.get("env") or {}).items()})
    for step in steps:
        name = step.get("name", "a step with no name")
        with tempfile.TemporaryDirectory() as scratch:
            output, exported = Path(scratch) / "output", Path(scratch) / "env"
            output.touch()
            exported.touch()
            env = {
                **environment,
                **{k: fill(v, known, f"'{name}'") for k, v in (step.get("env") or {}).items()},
                "GITHUB_OUTPUT": str(output),
                "GITHUB_ENV": str(exported),
            }
            print(f"== {job}: {name}", flush=True)
            code = subprocess.run(
                # By its path: Windows would find its own `bash` (WSL) first.
                [
                    shutil.which("bash"),
                    "-eo",
                    "pipefail",
                    "-c",
                    fill(step["run"], known, f"'{name}'"),
                ],
                env=env,
                cwd=step.get("working-directory"),
            ).returncode
            if code:
                print(f"::error::release.yml, {job}: '{name}' fails with status {code}")
                return code
            environment.update(read_outputs(exported))
            if step.get("id"):
                prefix = f"steps.{step['id']}.outputs."
                known.update({prefix + k: v for k, v in read_outputs(output).items()})
    return 0


# Steps no workflow names in a call of this script, each with what covers it.
PUBLISHES = "publishes, or needs the registry's secret"
SAYS = "prints a message"
JAVA = "the binding's own test job installs the Java binding the same way"
TOOLS = "installs a tool; the pull-request jobs install the same one"
PACKED = "ci.yml's release-archives runs it on placeholders (check_release_packing.py)"
TARGETS = "ci.yml's release-targets runs it for its targets"
GEMS = "bindings.yml's ruby-test, linux-native, mac-native and windows do the same"
TAG = "about the tag itself"
NOT_RUN = {
    "validate": {
        "Get version from Cargo.toml": "this script reads the version itself",
        "Validate tag matches version": TAG,
        "Verify release is from main branch": TAG,
        "Check every test of main has passed for this commit": "asks GitHub about main",
        "Check Packagist can take this version": "asks the registry",
    },
    "build-binaries": {
        "Install musl tools (Linux musl)": TOOLS,
        "Install cross-compilation tools (Linux ARM64)": TOOLS,
        "Create archive (Unix)": PACKED,
        "Create archive (Windows)": PACKED,
    },
    "build-wasm": {
        "Install binaryen (wasm-opt)": TOOLS,
        "Build WASM module (release + wasm-opt + size gate)": "ci.yml's wasm-build runs the script",
        "Install matching wasm-bindgen-cli": TOOLS,
    },
    "build-native-libs": {
        "The MinGW library works with the linkers people have": TARGETS,
        "Install cross-compilation tools (Linux ARM64)": TOOLS,
        "Install cross-compilation tools (Windows GNU)": TOOLS,
        "Build cdylib + staticlib": TARGETS + "; bindings.yml's native-lib, "
        "native-lib-more and mac-native build the others",
        "Package PHP native asset": PACKED,
    },
    "build-java-native": {
        "Install cross-compilation tools (Linux ARM64)": TOOLS,
        "Build pdf_oxide_jni cdylib": TARGETS
        + "; bindings.yml's native-jni and mac-python-jvm build the others",
    },
    "build-nodejs": {"Strip .node addon": "bindings.yml's release-packages runs it off Windows"},
    "build-python-wheels": {
        "Install maturin": TOOLS,
        "Install Linux cross-compilation tools": TOOLS,
        "Build wheels (macOS / Windows)": "bindings.yml's mac-python-jvm and "
        "bindings.yml's python-build-wheels-windows build the same wheels",
        "Check the wheels carry their type stubs": "bindings.yml's package-licenses checks them",
        "Build sdist": "bindings.yml's python-build-sdist builds it",
    },
    "build-ruby-gems": {
        "Stage cdylib into ext/pdf_oxide/ (Windows)": GEMS,
    },
    "build-ruby-source-gem": {"Build source gem": "bindings.yml's ruby-source-gem builds it"},
    "license-texts": {
        "Every Linux library loads on the oldest glibc supported": "ci.yml's release-targets and "
        "rust-examples and bindings.yml's native-lib and native-jni check what they link"
    },
    "release-guard": {
        "Report every job's result and fail on a silent skip": "reads the results of the release's jobs"
    },
    "publish-maven": {
        "Decide whether the classifier jars go to Central": "reads the release's inputs",
        "Check the Central size budget": "ci.yml's release-java-profile holds the same budget",
        "See whether this version is published already": "asks the registry",
        "mvn deploy to Central Portal (published automatically)": PUBLISHES
        + "; ci.yml's release-java-profile verifies the release profile",
        "Notice — published to Maven Central": SAYS,
    },
    "tag-go-module": {"Push go/v<version> tag": PUBLISHES},
    "create-release": {
        "No file of a release that is out is replaced": "asks for the release",
        "Generate SBOM": "ci.yml's release-sbom runs the same command",
        "Say why GitHub refused the tag": SAYS,
    },
    "publish-crates": {
        "Verify crates.io readiness": "ci.yml's package-crate packages and builds every crate",
        "Publish to crates.io": PUBLISHES,
    },
    "publish-pypi": {"List wheels": SAYS},
    "ready-to-publish": {"Say what happens now": SAYS},
    "publish-fips-npm": {
        "Check the npm publish credential": "asks the registry",
        "Publish to npm": PUBLISHES + "; fips-packages.yml packs and installs the same file",
    },
    "publish-fips-nuget": {"Publish to NuGet": PUBLISHES},
    "publish-npm": {
        "List package contents": SAYS,
        "Check the npm publish credential": PUBLISHES,
        "Publish to npm": PUBLISHES + "; ci.yml's wasm-build packs and installs the package",
    },
    "publish-packaging": {
        "Download release archives": "needs a release; ci.yml's release-archives stages the files",
        "Push to Homebrew tap": PUBLISHES,
        "Push Scoop manifest": PUBLISHES,
    },
    "publish-npm-native": {
        "Check the npm publish credential": PUBLISHES,
        "Publish to npm": PUBLISHES + "; bindings.yml's npm-package packs and installs it",
    },
    "publish-nuget": {"Publish to NuGet": PUBLISHES + "; ci.yml's release-nuget packs it"},
    "publish-rubygems": {
        "List gems to publish": SAYS,
        "Configure RubyGems credentials": PUBLISHES,
        "Publish gems to RubyGems": PUBLISHES + "; bindings.yml's Ruby jobs build and install them",
    },
    "publish-kotlin": {
        "Build & install Java binding to local Maven repo": JAVA,
        "See whether this version is published already": "asks the registry",
        "Publish to Maven Central Portal (released automatically)": PUBLISHES
        + "; bindings.yml's linux-jvm publishes to a local repository",
        "Notice — published to Maven Central": SAYS,
    },
    "publish-scala": {
        "Build & install Java binding to local Maven repo": JAVA,
        "See whether this version is published already": "asks the registry",
        "Publish to Maven Central (sbt ci-release)": PUBLISHES
        + "; bindings.yml's linux-jvm publishes to a local repository",
    },
    "publish-clojure": {
        "Check the Clojars group is registered": "asks the registry about the account",
        "Build & install Java binding to local Maven repo": JAVA,
        "See whether this version is published already": "asks the registry",
        "Deploy to Clojars": PUBLISHES + "; bindings.yml's linux-jvm builds the jar",
    },
    "publish-php-split": {"Push the split and the release tag": PUBLISHES},
    "verify-packagist": {"Check Packagist holds this release": "asks the registry"},
    "publish-elixir": {
        "Build cdylib (shipped binding feature set)": "bindings.yml's native-lib builds the same",
        "See whether this version is published already": "asks the registry",
        "Publish package to Hex.pm": PUBLISHES + "; bindings.yml builds and compiles the package",
    },
    "publish-dart": {
        "Check pub.dev has the package and not this version": "asks the registry",
        "Publish to pub.dev": PUBLISHES + "; bindings.yml's linux-native does the dry run",
    },
    "package-cocoapods": {
        "Build static libs for both macOS arches": "bindings.yml's mac-native builds them",
        "Validate podspec (structural lint; no Trunk account needed)": "installs a tool; "
        "release-packages reads the podspec and links the framework instead",
        "The pod carries both license texts": "test_check_artifact_licenses.py covers the script",
        "Notice — how to consume (no Trunk)": SAYS,
    },
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job")
    parser.add_argument("steps", nargs="*")
    parser.add_argument("--matrix", action="append", default=[], metavar="KEY=VALUE")
    # Before Python 3.13, `parse_args` refuses steps that follow an option.
    return parser.parse_intermixed_args(argv)


def main():
    args = arguments()
    return run(args.job, dict(m.split("=", 1) for m in args.matrix), args.steps)


if __name__ == "__main__":
    sys.exit(main())
