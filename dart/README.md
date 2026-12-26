# pdf_oxide for Dart

Idiomatic Dart bindings over the pdf_oxide C ABI via `dart:ffi`. The native
library (`libpdf_oxide.{so,dylib,dll}`) is loaded at runtime; handles are freed
by a `NativeFinalizer` (and explicit `close()`); C strings/buffers are copied
into Dart and freed for you; C-ABI error codes are thrown as `PdfOxideError`.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Published to [pub.dev](https://pub.dev/) as `pdf_oxide`:

```bash
dart pub add pdf_oxide
```

```yaml
# or in pubspec.yaml
dependencies:
  pdf_oxide: ^0.3.83
```

The package is pure Dart; the native `libpdf_oxide.{so,dylib,dll}` is not
in it. After adding the dependency, install the library for this package's
version once per machine:

```bash
dart run pdf_oxide:install
```

It downloads `libpdf_oxide-vX.Y.Z-<platform>.tar.gz` from the GitHub Release
of this version, checks its SHA-256 against the release's
`native-manifest.json`, and installs it in your user cache
(`~/.cache/pdf_oxide/<version>/<platform>/` on Linux,
`~/Library/Caches/pdf_oxide/…` on macOS, `%LOCALAPPDATA%\pdf_oxide\…` on
Windows; set `PDF_OXIDE_CACHE_DIR` to choose another root). If the library
cannot be downloaded or verified the command fails and says why; an
unverified library is never installed. Prebuilt platforms: `linux-x86_64`,
`linux-aarch64`, `darwin-x86_64`, `darwin-arm64`, `windows-x64`. Set
`PDF_OXIDE_NATIVE_BASE_URL` to fetch from a mirror laid out as
`<url>/<tag>/<asset>`.

Without an installed library the first call throws a `StateError` that names
this command and the paths searched.

### Setup

The binding links the **default-feature cdylib** (not the Python wheel):

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. install deps + run tests (point the loader at the cdylib)
cd dart
dart pub get
PDF_OXIDE_LIB_DIR="$PWD/../target/release" dart test
PDF_OXIDE_LIB_DIR="$PWD/../target/release" dart run example/basic_extraction.dart
```

Native library resolution order: `PDF_OXIDE_LIB_PATH` (full path; an error if
it does not exist) → `PDF_OXIDE_LIB_DIR` → the library `dart run
pdf_oxide:install` installed → `target/release` of the source checkout the
package is in → system loader. Nothing is looked up relative to the current
directory.
For Flutter, ship the platform library and set `PDF_OXIDE_LIB_PATH`.

## Quick start

<!-- quickstart: dart/example/basic_extraction.dart -->
```dart
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture).
import 'package:pdf_oxide/pdf_oxide.dart';

void main() {
  final pdf = Pdf.fromMarkdown(
    '# Hello pdf_oxide\n\nThis is a **Dart** binding smoke example.\n',
  );
  final doc = PdfDocument.openFromBytes(pdf.toBytes());
  try {
    print('pages:   ${doc.pageCount}');
    print('version: ${doc.version}');
    print('--- text (page 0) ---');
    print(doc.extractText(0));
    print('--- markdown (all) ---');
    print(doc.toMarkdownAll());
  } finally {
    doc.close();
    pdf.close();
  }
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Dart casing; `dart/lib/pdf_oxide.dart` (and its generated API docs) lists every call.

## Concurrency and async

Every call is a synchronous `dart:ffi` call: it blocks the calling isolate until
the native call returns, and there is no cancellation. In Flutter that is the UI
isolate, so long calls (`toMarkdownAll`, rendering, OCR, validation) there drop
frames. The binding has no `Future` API (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

- **Offload by opening in the worker isolate.** Pass the path or the bytes, not
  a `PdfDocument`, and return plain Dart values:

  ```dart
  final md = await Isolate.run(() {
    final doc = PdfDocument.open(path);
    try {
      return doc.toMarkdownAll();
    } finally {
      doc.close();
    }
  });
  ```

- **Never use one document from two isolates.** A `PdfDocument` (or its native
  pointer) must stay in the isolate that opened it; isolates run in parallel,
  and the native document's exclusive calls and `close` would race. Within one
  isolate calls never overlap, so no locking is needed there.
- **Parallelism = one document per isolate.** Handles never interact. Each
  isolate parses the file once.
- Handles are freed by `close()` or a `NativeFinalizer`; the finalizer cannot
  run during a call on the object.

## Examples

<!-- examples:begin -->
- [`dart/example/basic_extraction.dart`](../dart/example/basic_extraction.dart) — create, open, extract-text, convert
- [`dart/example/html_extraction.dart`](../dart/example/html_extraction.dart) — convert
- [`dart/example/words_geometry.dart`](../dart/example/words_geometry.dart) — extract-words
- [`dart/example/tables_extraction.dart`](../dart/example/tables_extraction.dart) — structured
<!-- examples:end -->

## Platform notes

### Layout

```
dart/
  lib/pdf_oxide.dart            dart:ffi wrapper (PdfDocument, Pdf, PdfOxideError)
  example/basic_extraction.dart runnable example (asserted in CI)
  test/api_coverage_test.dart   one test per public method
  pubspec.yaml
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `dart-*` jobs) on Linux + macOS: build cdylib → `dart pub get` →
`dart analyze` → `dart format` check → `dart test` (api-coverage) → run example
with an output assertion.
