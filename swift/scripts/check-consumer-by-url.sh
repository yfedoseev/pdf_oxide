#!/usr/bin/env bash
# Builds a fresh SwiftPM project that depends on this repository by URL and
# version, the way an application does. SwiftPM refuses a versioned dependency
# whose manifest uses unsafe flags, so this fails if the manifest regresses.
#
#   PKG_CONFIG_PATH=<dir with pdf_oxide.pc> swift/scripts/check-consumer-by-url.sh [WORK_DIR]
#
# The repository is cloned into WORK_DIR (a temporary directory by default) and
# tagged there, so the checkout's own tags are not touched.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="${1:-$(mktemp -d)}"
version="0.0.1"

rm -rf "$work/pkg" "$work/consumer"
git clone --quiet --depth 1 "file://$repo" "$work/pkg"
git -C "$work/pkg" -c user.name=ci -c user.email=ci@localhost tag "$version"

mkdir -p "$work/consumer/Sources/Consumer"
cat > "$work/consumer/Package.swift" <<MANIFEST
// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Consumer",
    dependencies: [
        .package(url: "file://$work/pkg", exact: "$version"),
    ],
    targets: [
        .executableTarget(
            name: "Consumer",
            dependencies: [.product(name: "PdfOxide", package: "pkg")]
        ),
    ]
)
MANIFEST
cat > "$work/consumer/Sources/Consumer/main.swift" <<'SWIFT'
import PdfOxide

let pdf = try Pdf.fromMarkdown("# Consumer\n\nBuilt from a versioned dependency.")
let doc = try Document.openFromBytes(try pdf.toBytes())
print("CONSUMER OK \(try doc.pageCount())")
SWIFT

cd "$work/consumer"
swift build
swift run Consumer | tee /dev/stderr | grep -q "CONSUMER OK"
