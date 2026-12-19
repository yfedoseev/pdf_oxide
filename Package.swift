// swift-tools-version:6.0
// pdf_oxide — Swift bindings over the C ABI. The sources live in swift/.
//
// CPdfOxide is a system-library target exposing the cbindgen C header via a
// module map; PdfOxide is the idiomatic Swift wrapper. The native library and
// the header are found through pkg-config (`pdf_oxide.pc`), so the manifest
// carries no unsafe flags and the package can be a versioned dependency.
// Write the .pc with swift/scripts/write-pkg-config.sh and point
// PKG_CONFIG_PATH at it (see swift/README.md).
import PackageDescription

let package = Package(
    name: "PdfOxide",
    products: [
        .library(name: "PdfOxide", targets: ["PdfOxide"]),
        .executable(name: "basic_extraction", targets: ["Example"]),
        .executable(name: "html_extraction", targets: ["HtmlExtraction"]),
        .executable(name: "words_geometry", targets: ["WordsGeometry"]),
        .executable(name: "tables_extraction", targets: ["TablesExtraction"]),
    ],
    targets: [
        // System-library target: wraps the C header (module.modulemap); its
        // compiler and linker flags come from pkg-config.
        .systemLibrary(name: "CPdfOxide", path: "swift/Sources/CPdfOxide", pkgConfig: "pdf_oxide"),
        .target(name: "PdfOxide", dependencies: ["CPdfOxide"], path: "swift/Sources/PdfOxide"),
        .executableTarget(name: "Example", dependencies: ["PdfOxide"], path: "swift/Sources/Example"),
        .executableTarget(
            name: "HtmlExtraction", dependencies: ["PdfOxide"], path: "swift/Sources/HtmlExtraction"),
        .executableTarget(
            name: "WordsGeometry", dependencies: ["PdfOxide"], path: "swift/Sources/WordsGeometry"),
        .executableTarget(
            name: "TablesExtraction", dependencies: ["PdfOxide"], path: "swift/Sources/TablesExtraction"),
        .testTarget(name: "PdfOxideTests", dependencies: ["PdfOxide"], path: "swift/Tests/PdfOxideTests"),
    ],
    // Tools 6.0 with the Swift 5 language mode: strict concurrency checking
    // is a change of its own, not part of the tools-version bump.
    swiftLanguageModes: [.v5]
)
