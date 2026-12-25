# pdf_oxide for Elixir

Idiomatic Elixir bindings for pdf_oxide via a NIF over the C ABI. CPU-bound
extraction runs on **dirty CPU schedulers** (`ERL_NIF_DIRTY_JOB_CPU_BOUND`) so
it never blocks the BEAM scheduler. Document/Pdf handles are NIF resources freed
by the GC; functions return `{:ok, value}` / `{:error, code}`. Page indices are
0-based.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Published to [Hex.pm](https://hex.pm/) as `pdf_oxide`:

```elixir
# mix.exs
def deps do
  [
    {:pdf_oxide, "~> 0.3.82"}
  ]
end
```

The NIF is built from source on install via `elixir_make`, linking the
default-feature `libpdf_oxide` cdylib.

### Native library prerequisite

**Read this before `mix deps.get`.** The published package is self-contained
for *compiling* — it ships `c_src/pdf_oxide_nif.c` and the C ABI header
`c_src/pdf_oxide_c/pdf_oxide.h` — but it does **not** ship `libpdf_oxide`
itself. That is a per-platform binary of 100 MB+, so it is provisioned
separately, the same way the Dart binding does it. Get it one of two ways:

```bash
# either: download the build for your platform from the GitHub Releases page
#   https://github.com/yfedoseev/pdf_oxide/releases
export PDF_OXIDE_LIB_DIR=/path/to/dir/containing/libpdf_oxide.so

# or: build it from a checkout
git clone https://github.com/yfedoseev/pdf_oxide
cd pdf_oxide
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts
export PDF_OXIDE_LIB_DIR="$PWD/target/release"
```

Then `mix deps.get && mix compile`. At runtime the loader must also find the
library, so set `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS) to the
same directory.

If no `libpdf_oxide.so` / `.dylib` is found in `PDF_OXIDE_LIB_DIR`,
`mix compile` stops before invoking the compiler with a message naming both
options above — not a raw linker error.

| variable | default | what it points at |
|---|---|---|
| `PDF_OXIDE_INCLUDE_DIR` | `c_src` | the directory holding `pdf_oxide_c/pdf_oxide.h`; the default is inside the package and needs no override |
| `PDF_OXIDE_LIB_DIR` | `../target/release` | the directory holding `libpdf_oxide.so` / `.dylib`; **must** be set unless you are building inside a checkout |

## Quick start

<!-- quickstart: elixir/examples/basic_extraction.exs -->
```elixir
# basic_extraction — build a PDF from Markdown, then extract it back.
# Run in CI as a smoke example: `mix run examples/basic_extraction.exs`
{:ok, pdf} =
  PdfOxide.from_markdown("# Hello pdf_oxide\n\nThis is an **Elixir** binding smoke example.\n")

{:ok, bytes} = PdfOxide.to_bytes(pdf)
{:ok, doc} = PdfOxide.open_from_bytes(bytes)

{:ok, pages} = PdfOxide.page_count(doc)
IO.puts("pages:   #{pages}")
%{major: maj, minor: min} = PdfOxide.version(doc)
IO.puts("version: #{maj}.#{min}")
{:ok, text} = PdfOxide.extract_text(doc, 0)
IO.puts("--- text (page 0) ---")
IO.puts(text)
{:ok, md} = PdfOxide.to_markdown_all(doc)
IO.puts("--- markdown (all) ---")
IO.puts(md)
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Elixir (snake_case, `{:ok, value}` / `{:error, code}` returns) casing; `elixir/lib/pdf_oxide.ex` lists every call.

## Concurrency and async

Handles are plain data and the library does no locking, so: reads on one
`Document` may run from many processes at once (the first load of a page's
objects is serialised inside the library); `prepare_search/1`,
`clear_search_index/1`, `take_structured_warnings/1` and closing a document must
not overlap any other call on it; a `DocumentEditor`, a `Pdf` and the builders
belong to one process. For parallel work give each process its own document
(`Task.async_stream/3` over paths or bytes) or put one handle behind a
`GenServer` that owns it. Every call is a dirty-scheduler NIF that runs to
completion, so a timeout does not stop a call that has begun. The rules follow
`docs/BINDING_API_CONTRACT.md`, "Async and concurrency"; `test/concurrent_reads_test.exs`
pins the first one.

## Examples

<!-- examples:begin -->
- [`elixir/examples/basic_extraction.exs`](../elixir/examples/basic_extraction.exs) — create, open, extract-text, convert
- [`elixir/examples/html_extraction.exs`](../elixir/examples/html_extraction.exs) — convert
- [`elixir/examples/words_geometry.exs`](../elixir/examples/words_geometry.exs) — extract-words
- [`elixir/examples/tables_extraction.exs`](../elixir/examples/tables_extraction.exs) — structured
<!-- examples:end -->

## Platform notes

### Build & test

This section is for a **monorepo checkout**; a Hex consumer wants "Native
library prerequisite" above.

The NIF links the **default-feature cdylib** (not the Python wheel):

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. compile the NIF + test (elixir_make builds c_src/pdf_oxide_nif.c)
cd elixir
mix deps.get
mix compile
LD_LIBRARY_PATH="$PWD/../target/release" mix test
LD_LIBRARY_PATH="$PWD/../target/release" mix run examples/basic_extraction.exs
```

### Layout

```
elixir/
  lib/pdf_oxide.ex            idiomatic API (PdfOxide, Document, Pdf, Error)
  lib/pdf_oxide/native.ex     NIF loader
  c_src/pdf_oxide_nif.c       dirty-CPU NIF over the C ABI
  c_src/pdf_oxide_c/pdf_oxide.h  vendored copy of the C ABI header, so the
                              published Hex package compiles standalone
  Makefile                    builds priv/pdf_oxide_nif.so (via elixir_make)
  examples/basic_extraction.exs  runnable example (asserted in CI)
  test/pdf_oxide_test.exs     ExUnit api-coverage (one test per function)
  mix.exs
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `elixir-*` jobs) on Linux + macOS: build cdylib → OTP/Elixir →
`mix compile` (builds the NIF) → `mix test` (api-coverage) → run example with an
output assertion.
