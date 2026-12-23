# pdf_oxide for Swift

Idiomatic Swift bindings over the pdf_oxide C ABI. A `CPdfOxide` system-library
module exposes the cbindgen header via a module map; `PdfOxide` is the Swift
wrapper. Handles are owned by classes (freed in `deinit`); returned C
strings/buffers are copied into Swift `String`/`[UInt8]` and freed via
`free_string`; non-success C-ABI error codes are thrown as `PdfOxideError`.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Swift's native distribution channel is SwiftPM via a git tag — no package
registry upload is required. Depend on the package by URL + version:

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/yfedoseev/pdf_oxide", from: "0.3.81"),
],
targets: [
    .target(name: "YourTarget", dependencies: [
        .product(name: "PdfOxide", package: "pdf_oxide"),
    ]),
]
```

The native `libpdf_oxide` and its header are not vendored in the package.
Install them (build them as above, or take the prebuilt library from a release)
and write `pdf_oxide.pc` for them:

```bash
swift/scripts/write-pkg-config.sh /path/to/lib /path/to/include /path/to/pkgconfig
export PKG_CONFIG_PATH=/path/to/pkgconfig
```

`/path/to/lib` holds `libpdf_oxide` and `/path/to/include` holds
`pdf_oxide_c/pdf_oxide.h`. At run time the dynamic library must be locatable
(`DYLD_LIBRARY_PATH` / `LD_LIBRARY_PATH`, or install it where the loader looks).
The package bakes no rpath into what it links. On macOS, for an app that ships
the library beside it, give the library an `@rpath` install name
(`install_name_tool -id @rpath/libpdf_oxide.dylib libpdf_oxide.dylib`) and add
the app's rpath (`-Xlinker -rpath -Xlinker @executable_path/../Frameworks`).

Resolving the package by URL clones the whole repository (every binding, not
only `swift/`); SwiftPM caches that clone, so it is paid once per version.
`swift/scripts/check-consumer-by-url.sh` builds a fresh project that depends on
the repository this way; CI runs it.

A zero-install Apple distribution would add a `binaryTarget` for a prebuilt
`PdfOxide.xcframework` (the artifact the CocoaPods release assembles, see
`../objc/PUBLISHING.md`); pkg-config covers Linux as well, which an xcframework
does not.

**Why no Swift CocoaPods podspec.** SwiftPM-by-tag is Swift's idiomatic channel
and needs no registry. A second CocoaPods spec for Swift would duplicate the
ObjC pod (`../objc/PdfOxide.podspec`) for the identical native library with no
added reach, so it is intentionally omitted.

## Quick start

<!-- quickstart: swift/Sources/Example/main.swift -->
```swift
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture).
import PdfOxide

let pdf = try Pdf.fromMarkdown("# Hello pdf_oxide\n\nThis is a **Swift** binding smoke example.\n")
let doc = try Document.openFromBytes(try pdf.toBytes())

print("pages:   \(try doc.pageCount())")
print("version: \(try doc.version())")
print("--- text (page 0) ---")
print(try doc.extractText(0))
print("--- markdown (all) ---")
print(try doc.toMarkdownAll())
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Swift casing; `swift/Sources/PdfOxide/PdfOxide.swift` lists every call. Non-success C-ABI error codes are thrown as `PdfOxideError`.

## Concurrency and async

`Document`, `Pdf`, `DocumentEditor` and the builders are synchronous: every
method blocks its thread until the native call returns. They are deliberately
**not** `Sendable`; keep each in one task, actor or queue (`close()` and
`deinit` free the handle with no check for calls in flight). The rules are the
native ones (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

**Sharing one document across tasks: `SharedDocument`.**

```swift
let shared = try SharedDocument.open(path)
async let first = shared.extractText(0)
async let markdown = shared.toMarkdownAll()
print(try await first, try await markdown)
for try await page in shared.textPages() { print(page) }   // one page per step
let compliant = try await shared.exclusive { try $0.validatePdfA(level).isCompliant() }
await shared.close()
```

- **Where calls run.** Each async method runs its blocking native call on the
  document's own concurrent `DispatchQueue` (QoS `.utility`) and resumes the
  caller through a continuation; it never blocks the caller's task or Swift's
  cooperative pool. At most `SharedDocument.maxWorkers` (the active processors)
  of a document's calls hold a thread at once; the rest wait in order without
  one, so many calls queued behind a long exclusive call (OCR, validation) do
  not grow the dispatch pool.
- **Sharing is enforced.** A reader-writer lock lets reads overlap; `close()`
  waits for the calls running and later calls throw `PdfOxideError` with code
  1. `read { doc in ... }` runs any read call; `exclusive { doc in ... }` runs
  the calls the C ABI requires to run alone (PDF/A, PDF/UA and PDF/X
  validation, PDF/A conversion, OCR, signing, form-data export, source bytes).
  The class is `@unchecked Sendable` because its lock makes the sharing safe;
  do not keep the `Document` passed to a closure past the closure.
- **Cancellation.** The native library cannot stop a running call. A call
  whose task is cancelled before the native call starts throws
  `CancellationError`; a started call runs to completion. `textPages()` checks
  before every page.
- **For parallelism over cold pages, open one `Document` per task** (from the
  same path or bytes). Handles never interact, and separate documents do not
  share the native load lock that serializes first-time object loads within
  one document.
- `DocumentEditor`, `Pdf` and the builders mutate their handle on every call:
  confine each to one task or serial queue.

## Examples

<!-- examples:begin -->
- [`swift/Sources/Example`](../swift/Sources/Example) — create, open, extract-text, convert
- [`swift/Sources/HtmlExtraction`](../swift/Sources/HtmlExtraction) — convert
- [`swift/Sources/WordsGeometry`](../swift/Sources/WordsGeometry) — extract-words
- [`swift/Sources/TablesExtraction`](../swift/Sources/TablesExtraction) — structured
<!-- examples:end -->

## Platform notes

### Build & test (macOS / Linux with Swift)

The package's manifest is `Package.swift` at the repository root (SwiftPM needs
it there to resolve the repository by URL); the sources are in `swift/`. It
finds the native library and the cbindgen header through pkg-config, as
`pdf_oxide.pc`, and carries no unsafe flags.

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. write pdf_oxide.pc for it and point pkg-config there
swift/scripts/write-pkg-config.sh target/release include target/pkgconfig
export PKG_CONFIG_PATH="$PWD/target/pkgconfig"

# 3. test + run an example from the repository root
DYLD_LIBRARY_PATH="$PWD/target/release" swift test
DYLD_LIBRARY_PATH="$PWD/target/release" swift run basic_extraction
```

(`LD_LIBRARY_PATH` on Linux.)

### Layout

```
swift/
  Package.swift
  Sources/CPdfOxide/         system-library module (module.modulemap + shim.h)
  Sources/PdfOxide/          idiomatic Swift wrapper (Document, Pdf, PdfOxideError)
  Sources/Example/main.swift runnable example (asserted in CI)
  Tests/PdfOxideTests/       XCTest api-coverage (one test per method)
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `swift-*` jobs) on macOS: build cdylib → `swift test`
(api-coverage) → `swift run basic_extraction` with an output assertion.
