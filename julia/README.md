# pdf_oxide for Julia

Idiomatic Julia bindings over the pdf_oxide C ABI via `ccall` (direct, no shim).
The native library (`libpdf_oxide`) is loaded at runtime; handles are wrapped in
mutable structs with finalizers; C strings/buffers are copied into Julia and
freed via `free_string`; non-success C-ABI error codes throw `PdfOxideError`.
Page indices are 0-based.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Once registered in Julia's General registry, the package name is `PdfOxide`:

```julia
using Pkg
Pkg.add("PdfOxide")
```

The package is pure Julia; the native `libpdf_oxide` library is not in it.
`Pkg.add` runs the package's build step (`deps/build.jl`), which downloads
`libpdf_oxide-vX.Y.Z-<platform>.tar.gz` from the GitHub Release of this
version, checks its SHA-256 against the release's `native-manifest.json`, and
installs it under `<depot>/pdf_oxide/<version>/<platform>/` (set
`PDF_OXIDE_CACHE_DIR` to choose another root). If the library cannot be
downloaded or verified the build fails and says why; an unverified library is
never installed. To retry, or after changing those variables:

```julia
import Pkg; Pkg.build("PdfOxide")
```

Prebuilt platforms: `linux-x86_64`, `linux-aarch64`, `darwin-x86_64`,
`darwin-arm64`, `windows-x64`. Set `PDF_OXIDE_NATIVE_BASE_URL` to fetch from
a mirror laid out as `<url>/<tag>/<asset>`, or `PDF_OXIDE_SKIP_DOWNLOAD=1` to
provide the library yourself. Without a library, `using PdfOxide` fails with
the command above and the paths searched.

### Setup

The binding links the **default-feature cdylib** (not the Python wheel):

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. test + run the example (point the loader at the cdylib)
cd julia
LD_LIBRARY_PATH="$PWD/../target/release" julia --project=. -e 'using Pkg; Pkg.test()'
LD_LIBRARY_PATH="$PWD/../target/release" julia --project=. examples/basic_extraction.jl
```

Native library resolution: `PDF_OXIDE_LIB_PATH` (full path; an error if it does
not exist) → `PDF_OXIDE_LIB_DIR` → the library `deps/build.jl` installed →
`target/release` of the source checkout the package is in → system loader.
Nothing is looked up relative to the current directory.

## Quick start

<!-- quickstart: julia/examples/basic_extraction.jl -->
```julia
# basic_extraction — build a PDF from Markdown, then extract it back.
# Run in CI as a smoke example (no external fixture).
using PdfOxide

pdf = from_markdown("# Hello pdf_oxide\n\nThis is a **Julia** binding smoke example.\n")
doc = open_from_bytes(to_bytes(pdf))

println("pages:   ", page_count(doc))
v = version(doc)
println("version: ", v.major, ".", v.minor)
println("--- text (page 0) ---")
println(extract_text(doc, 0))
println("--- markdown (all) ---")
println(to_markdown_all(doc))
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Julia (snake_case functions) casing; `julia/src/PdfOxide.jl` (its `export` list) lists every call.

## Concurrency and async

The binding adds no locks; it passes the native rules straight through (see the
cross-binding policy in
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

- **One document, many threads: reads only.** The native document is
  thread-safe for reads, so `Threads.@threads` / `Threads.@spawn` over the pages
  of one `PdfDocument` with `extract_text`, `to_markdown`, `to_html`,
  `to_plain_text`, search or render is supported. Objects a page needs for the
  first time are loaded one thread at a time per document, so the first pass
  over a document scales less than later ones.
- **Not while closing, not with the mutable calls.** `close!(doc)` while another
  task is inside a call on `doc` frees the handle under it (a crash or garbage).
  Validation (PDF/A, PDF/UA, PDF/X), PDF/A conversion, OCR, signing, form-data
  export and source-bytes calls take the document exclusively in the C ABI and
  must not overlap any other call on it. Serialize these yourself (for example
  a `ReentrantLock` you hold around them and around `close!`), and call
  `close!` only after every task using the document has finished. The garbage
  collector is safe: a call is handed the document itself, which keeps it
  reachable until the call returns, so the finalizer cannot close it mid-call.
- **`DocumentEditor`, `Pdf`, `DocumentBuilder`, `PageBuilder`: one task at a
  time.** Every native call on these handles mutates them.
- **Many documents, many threads.** Handles never interact, so opening one
  `PdfDocument` per task (from the same path or bytes) is always safe and has no
  shared load lock, at the cost of parsing the file once per task.
- **No async API.** Every call is a synchronous `ccall` that blocks its Julia
  thread until it returns; the task cannot yield inside it, and a garbage
  collection another thread asks for waits until it returns. Offload long
  calls (`to_markdown_all`, render, OCR) with `Threads.@spawn` on a Julia
  started with several threads. There is no cancellation: a native call runs to
  completion.

## Examples

<!-- examples:begin -->
- [`julia/examples/basic_extraction.jl`](../julia/examples/basic_extraction.jl) — create, open, extract-text, convert
- [`julia/examples/html_extraction.jl`](../julia/examples/html_extraction.jl) — convert
- [`julia/examples/words_geometry.jl`](../julia/examples/words_geometry.jl) — extract-words
- [`julia/examples/tables_extraction.jl`](../julia/examples/tables_extraction.jl) — structured
<!-- examples:end -->

## Platform notes

### Layout

```
julia/
  src/PdfOxide.jl            ccall wrapper (PdfDocument, Pdf, PdfOxideError)
  examples/basic_extraction.jl  runnable example (asserted in CI)
  test/runtests.jl           one test per public function
  Project.toml
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `julia-*` jobs) on Linux + macOS: build cdylib → `Pkg.test()`
(api-coverage) → run example with an output assertion.

### Cleanup

A `PdfDocument` is closed by its finalizer once it is unreachable, and calls keep
their document alive while the library is using it, so the collector cannot close
a document mid-call. The other handle types (`Pdf`, editors, builders, rendered
images, signature objects) are also closed by their finalizers, but a call does
not keep them alive: wrap the calls that use one in `GC.@preserve` (a local that
is not used again is not guaranteed to stay reachable). Call `close!` yourself when you are done with a
handle, and not while another task is still inside a call on it (see "Threads and
concurrency" above for what may run on one document at once).
