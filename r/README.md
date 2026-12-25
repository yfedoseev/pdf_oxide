# pdfoxide for R

Idiomatic R bindings for pdf_oxide: fast PDF text / Markdown / HTML extraction,
plus building PDFs from Markdown / HTML / text. A small C shim bridges R's
`.Call` interface to the pdf_oxide C ABI; handles are R external pointers freed
by the GC; C-ABI error codes are raised as R errors. Page indices are 0-based.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

The package builds the pdf_oxide native library from its Rust sources when it
is installed, so it needs Cargo and rustc (>= 1.88). The build runs offline,
with two jobs, from a source bundle holding the crate and every crate it
depends on: `src/rust/pdf_oxide-rsrc.tar.xz` when present, else the file the
`PDF_OXIDE_RSRC` environment variable names, else the bundle of the matching
release, downloaded and checked against the SHA-256 in `tools/rsrc.txt`.

```bash
# from a release's source tarball (as CRAN builds it)
R CMD INSTALL pdfoxide_0.3.81.tar.gz

# from this checkout: make the bundle and the tarball, then check it
r/tools/make-cran-tarball.sh /tmp/pdfoxide-cran
PDF_OXIDE_RSRC=/tmp/pdfoxide-cran/pdf_oxide-rsrc.tar.xz \
  R CMD check --as-cran /tmp/pdfoxide-cran/pdfoxide_0.3.81.tar.gz
```

For development, point the package at a library you built instead; then no
Rust build runs at install:

```bash
cargo build --release --lib
PDF_OXIDE_INCLUDE_DIR="$PWD/include" PDF_OXIDE_LIB_DIR="$PWD/target/release" \
  R CMD INSTALL r/
LD_LIBRARY_PATH="$PWD/target/release" \
  Rscript -e 'library(tinytest); print(test_package("pdfoxide"))'
```

On Windows (Rtools), `configure.win` builds for the `x86_64-pc-windows-gnu`
target (or `aarch64-pc-windows-gnullvm` on ARM). Rust 1.101 and later need GNU
ld 2.44 or later there; with the ld of an earlier Rtools, install Rust 1.100.1
and set `RUSTUP_TOOLCHAIN=1.100.1`.

## Quick start

<!-- quickstart: r/inst/examples/basic_extraction.R -->
```r
# basic_extraction — build a PDF from Markdown, then extract it back.
# Run in CI as a smoke example (no external fixture).
library(pdfoxide)

pdf <- pdf_from_markdown(
  "# Hello pdf_oxide\n\nThis is an **R** binding smoke example.\n")
doc <- pdf_open_from_bytes(pdf_to_bytes(pdf))

cat("pages:  ", pdf_page_count(doc), "\n")
v <- pdf_version(doc)
cat("version:", paste(v$major, v$minor, sep = "."), "\n")
cat("--- text (page 0) ---\n", pdf_extract_text(doc, 0), "\n", sep = "")
cat("--- markdown (all) ---\n", pdf_to_markdown_all(doc), "\n", sep = "")
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with R (`pdf_` prefix, snake_case) casing; `r/R/pdf_oxide.R` lists every call. Page indices are 0-based, as in every binding.

## Concurrency and async

R runs one thread, and every call blocks it until the native call returns;
there is no async API. Each document handle is an external pointer the garbage
collector frees. To work on several documents at once, use separate R
processes (`parallel::parLapply` on a PSOCK cluster, or `callr`) and open each
document inside the process that reads it: a handle is a native pointer and
cannot be sent to another process. See
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)
for what the core guarantees.

## Examples

<!-- examples:begin -->
- [`r/inst/examples/basic_extraction.R`](../r/inst/examples/basic_extraction.R) — create, open, extract-text, convert
- [`r/inst/examples/html_extraction.R`](../r/inst/examples/html_extraction.R) — convert
- [`r/inst/examples/words_geometry.R`](../r/inst/examples/words_geometry.R) — extract-words
- [`r/inst/examples/tables_extraction.R`](../r/inst/examples/tables_extraction.R) — structured
<!-- examples:end -->

## Platform notes

### Layout

```
r/
  R/pdf_oxide.R                 exported R functions
  src/pdf_oxide.c               C shim (.Call -> C ABI, external pointers)
  src/Makevars                  include + link the cdylib
  inst/tinytest/                api-coverage tests (one per function)
  inst/examples/                runnable example (asserted in CI)
  DESCRIPTION / NAMESPACE
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `r-*` jobs) on Linux + macOS: build cdylib → `R CMD INSTALL` →
`tinytest` (api-coverage) → run example with an output assertion.
