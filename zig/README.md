# pdf_oxide for Zig

Idiomatic Zig bindings over the pdf_oxide C ABI, the C header translated by the
build (translate-c) — first-class C interop, no shim. Handles are structs with `deinit`; returned C strings/buffers
are copied into a caller-provided allocator and the C buffer freed via
`free_string`; non-success C-ABI error codes map to `error.PdfOxide`.

> Pinned to **Zig 0.17.1** (pre-1.0 — the build/C-import API drifts between
> releases). CI uses the same version.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Zig has no central registry — depend on a release tarball by URL + content hash.
`zig fetch --save` downloads it, computes the hash, and writes the dependency
into your `build.zig.zon`:

```bash
zig fetch --save https://github.com/yfedoseev/pdf_oxide/archive/refs/tags/v0.3.83.tar.gz
```

Then in `build.zig`:

```zig
const pdf_oxide = b.dependency("pdf_oxide", .{});
exe.root_module.addImport("pdf_oxide", pdf_oxide.module("pdf_oxide"));
```

The wrapper links the native `libpdf_oxide` cdylib — see "Build & test" for
building it and pointing the build at the header + library.

## Quick start

<!-- quickstart: zig/examples/basic_extraction.zig -->
```zig
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture).
const std = @import("std");
const pdf_oxide = @import("pdf_oxide");

pub fn main(init: std.process.Init) !void {
    const a = std.heap.page_allocator;

    var pdf = try pdf_oxide.Pdf.fromMarkdown(
        "# Hello pdf_oxide\n\nThis is a **Zig** binding smoke example.\n",
    );
    defer pdf.deinit();

    const bytes = try pdf.toBytes(a);
    defer a.free(bytes);

    var doc = try pdf_oxide.Document.openFromBytes(bytes);
    defer doc.deinit();

    // stdout through a buffered File.Writer, on the process's Io.
    var buf: [4096]u8 = undefined;
    var fw = std.Io.File.stdout().writer(init.io, &buf);
    const stdout = &fw.interface;

    try stdout.print("pages:   {d}\n", .{try doc.pageCount()});
    const v = doc.version();
    try stdout.print("version: {d}.{d}\n", .{ v.major, v.minor });

    const text = try doc.extractText(a, 0);
    defer a.free(text);
    try stdout.print("--- text (page 0) ---\n{s}\n", .{text});

    const md = try doc.toMarkdownAll(a);
    defer a.free(md);
    try stdout.print("--- markdown (all) ---\n{s}\n", .{md});
    try stdout.flush();
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Zig (camelCase) casing; `zig/lib/pdf_oxide.zig` lists every call. Owned results are freed by the caller with the allocator they were made with.

## Concurrency and async

The library is synchronous: every call blocks the calling thread until it
returns, and there is no cancellation. The binding does not use `std.Io`'s
concurrency; run work on `std.Thread` (or a `std.Thread.Pool`) yourself. The binding adds no locks — the
rules below are the native ones (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

- **One `Document`, many threads: reads only.** Read calls (page count, text,
  markdown, HTML, structured JSON, search, render, images, metadata) on one
  `Document` may run concurrently. Objects a page needs for the first time are
  loaded one thread at a time per document, so the first pass scales less than
  later ones.
- **Exclusive calls.** Validation (PDF/A, PDF/UA, PDF/X), PDF/A conversion,
  OCR, signing, form-data export and source bytes take the document mutably in
  the C ABI: no other call on that `Document` may overlap them. `deinit` is
  exclusive too — join every thread using the document first. `Document` is a
  plain struct holding the pointer, so a copy shares the handle; `deinit` it
  once.
- **`DocumentEditor`, `Pdf` and the builders: one thread at a time.** Every C
  call on them mutates the handle; guard them with a `std.Thread.Mutex` if you
  share them.
- **One document per thread** is always safe (handles never interact) and avoids
  the shared load lock, at the cost of parsing the file once per thread.
- `lastErrorCode()` is thread-local: read it on the thread that caught
  `error.PdfOxide`.

## Examples

<!-- examples:begin -->
- [`zig/examples/basic_extraction.zig`](../zig/examples/basic_extraction.zig) — create, open, extract-text, convert
- [`zig/examples/html_extraction.zig`](../zig/examples/html_extraction.zig) — convert
- [`zig/examples/words_geometry.zig`](../zig/examples/words_geometry.zig) — extract-words
- [`zig/examples/tables_extraction.zig`](../zig/examples/tables_extraction.zig) — structured
<!-- examples:end -->

## Platform notes

### Build & test

The binding links the **default-feature cdylib** (not the Python wheel):

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr-ort,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. test + run the example (point at the header + cdylib)
cd zig
LD_LIBRARY_PATH="$PWD/../target/release" \
  zig build test    -DPDF_OXIDE_INCLUDE_DIR="$PWD/../include" -DPDF_OXIDE_LIB_DIR="$PWD/../target/release"
LD_LIBRARY_PATH="$PWD/../target/release" \
  zig build example -DPDF_OXIDE_INCLUDE_DIR="$PWD/../include" -DPDF_OXIDE_LIB_DIR="$PWD/../target/release"
```

### Layout

```
zig/
  lib/pdf_oxide.zig           wrapper over the translated header (Document, Pdf) + api-coverage tests
  examples/basic_extraction.zig  runnable example (asserted in CI)
  build.zig / build.zig.zon
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `zig-*` jobs) on Linux + macOS: build cdylib → pinned Zig 0.17.1 →
`zig build test` (api-coverage) → `zig build example` with an output assertion.
