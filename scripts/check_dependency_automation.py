#!/usr/bin/env python3
"""Every dependency manifest git tracks has update automation.

Each tracked file whose name is a dependency manifest (MANIFEST) must match a
rule in RULES: covered by a `.github/dependabot.yml` block for its ecosystem
and directory, by a scheduled report job in `.github/workflows/quality.yml`
for an ecosystem Dependabot does not support, or excluded with the reason. A
manifest no rule names fails, so a new binding's manifest is covered or
excluded before it merges. Exits non-zero, naming each violation.
"""

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

MANIFEST = re.compile(
    r"(^|/)(Cargo\.toml|pyproject\.toml|requirements[^/]*\.txt|go\.mod|package\.json|Gemfile|[^/]+\.gemspec|"
    r"pom\.xml|build\.gradle(\.kts)?|pubspec\.yaml|composer\.json|mix\.exs|Package\.swift|build\.sbt|"
    r"Project\.toml|DESCRIPTION|deps\.edn|project\.clj|[^/]+\.csproj|build\.zig\.zon|conanfile\.py|"
    r"rust-toolchain(\.toml)?|[^/]+\.podspec)$"
)

# (path pattern, kind, detail): kind is "dependabot" (detail = (ecosystem,
# directory)), "report" (detail = quality.yml job id) or "excluded" (detail
# = the reason).
RULES = [
    (r"Cargo\.toml", "dependabot", ("cargo", "/")),
    (r"pdf_oxide_(cli|jni|mcp)/Cargo\.toml", "dependabot", ("cargo", "/")),  # workspace members
    (r"fuzz/Cargo\.toml", "dependabot", ("cargo", "/fuzz")),  # its own workspace and lockfile
    (r"rust-toolchain\.toml", "dependabot", ("rust-toolchain", "/")),
    (r"pyproject\.toml", "dependabot", ("pip", "/")),
    (r"scripts/requirements\.txt", "dependabot", ("pip", "/scripts")),
    (r"go/go\.mod", "dependabot", ("gomod", "/go")),
    (r"js/package\.json", "dependabot", ("npm", "/js")),
    (r"wasm-pkg/package\.json", "dependabot", ("npm", "/wasm-pkg")),
    (r"examples/javascript/package\.json", "dependabot", ("npm", "/examples/javascript")),
    (r"ruby/(Gemfile|pdf_oxide\.gemspec)", "dependabot", ("bundler", "/ruby")),
    (r"csharp/[^/]+/[^/]+\.csproj", "dependabot", ("nuget", "/csharp")),
    (r"java/pom\.xml", "dependabot", ("maven", "/java")),
    (r"kotlin/build\.gradle\.kts", "dependabot", ("gradle", "/kotlin")),
    (r"dart/pubspec\.yaml", "dependabot", ("pub", "/dart")),
    (r"php/composer\.json", "dependabot", ("composer", "/php")),
    (r"elixir/mix\.exs", "dependabot", ("mix", "/elixir")),
    (r"Package\.swift", "dependabot", ("swift", "/")),
    (r"scala/build\.sbt", "report", "outdated-sbt"),
    (r"julia/Project\.toml", "report", "outdated-julia"),
    (
        r"examples/go/.+/go\.mod",
        "excluded",
        "an example requires the binding it shows, which updates as it releases",
    ),
    (
        r"examples/csharp/.+\.csproj",
        "excluded",
        "an example references the binding it shows, which updates as it releases",
    ),
    (
        r"composer\.json",
        "excluded",
        "the root package manifest requires only PHP itself and platform extensions",
    ),
    (
        r"clojure/deps\.edn",
        "excluded",
        "requires the Java binding of the same release and a test runner pinned by git SHA",
    ),
    (
        r"r/DESCRIPTION",
        "excluded",
        "imports jsonlite with no version bound, so an install always takes the newest release",
    ),
    (r"zig/build\.zig\.zon", "excluded", "links the native library only; no package dependencies"),
    (r"cpp/conanfile\.py", "excluded", "packages the native library; no third-party requirements"),
    (
        r"objc/PdfOxide\.podspec",
        "excluded",
        "a binary pod of the native library; no pod dependencies",
    ),
]


def dependabot_blocks(text):
    """(ecosystem, directory) of every update block."""
    blocks = set()
    for chunk in re.split(r"(?m)^\s*-\s+package-ecosystem:", text)[1:]:
        eco = chunk.split("\n", 1)[0].strip().strip("\"'")
        m = re.search(r"(?m)^\s*directory:\s*[\"']?([^\"'\n]+)", chunk)
        blocks.add((eco, m.group(1).strip() if m else ""))
    return blocks


def report_jobs(text):
    """Job ids of the scheduled report workflow."""
    jobs = re.search(r"(?ms)^jobs:\n(.*)", text)
    return set(re.findall(r"(?m)^  ([A-Za-z0-9_-]+):\s*$", jobs.group(1))) if jobs else set()


def main():
    dependabot = dependabot_blocks((ROOT / ".github/dependabot.yml").read_text())
    outdated = report_jobs((ROOT / ".github/workflows/quality.yml").read_text())
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True
    ).stdout.split()
    manifests = [f for f in tracked if MANIFEST.search(f) and not f.startswith("tests/fixtures/")]
    if not manifests:
        sys.exit("found no dependency manifest; the scan is broken")
    problems = []
    for f in manifests:
        rule = next((r for r in RULES if re.fullmatch(r[0], f)), None)
        if rule is None:
            problems.append(
                f"{f}: no rule covers it; add a dependabot block, a report job or an exclusion"
            )
            continue
        _, kind, detail = rule
        if kind == "dependabot" and detail not in dependabot:
            problems.append(f"{f}: no dependabot block for {detail[0]} in {detail[1]}")
        elif kind == "report" and detail not in outdated:
            problems.append(f"{f}: no `{detail}` job in .github/workflows/quality.yml")
    if problems:
        print("dependency manifests without update automation:\n  " + "\n  ".join(problems))
        return 1
    print(f"{len(manifests)} manifests covered or excluded with a reason")
    return 0


if __name__ == "__main__":
    sys.exit(main())
