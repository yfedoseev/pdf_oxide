# pdf_oxide for C++

Idiomatic, header-only C++17 RAII bindings over the pdf_oxide C ABI
(`include/pdf_oxide_c/pdf_oxide.h`). Handles are move-only and freed
automatically; C strings/buffers are copied into `std::string` /
`std::vector<uint8_t>` and freed for you; C-ABI error codes are thrown as
`pdf_oxide::Error`.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Distributed via vcpkg (port `pdf-oxide`) and Conan. As a header-only library it
exposes the `pdf_oxide_cpp` CMake interface target:

```bash
# vcpkg
vcpkg install pdf-oxide
```

```cmake
# CMakeLists.txt
find_package(pdf_oxide_cpp CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE pdf_oxide_cpp)
```

```ini
# Conan — conanfile.txt
[requires]
pdf_oxide_cpp/0.3.82
```

The wrapper links the native `libpdf_oxide` cdylib (built from the Rust source);
to build directly against a local checkout instead, see "Build" below.

### Install / consume (CMake `find_package`)

The wrapper ships CMake install/export rules, so after `cmake --install` a
downstream project can locate it with `find_package`:

```cmake
find_package(pdf_oxide_cpp 0.3.82 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE pdf_oxide::pdf_oxide_cpp)
```

`pdf_oxide_cpp` is header-only, so the package contains only headers + the
CMake config. The prebuilt native `libpdf_oxide.{so,dylib,dll}` is **not**
bundled — make it available to your linker (add its dir to the link search
path, or consume it via Conan below).

### Conan / vcpkg

A Conan 2.x recipe (`cpp/conanfile.py`) packages the header-only wrapper:

```bash
# from the cpp/ directory
conan create . --build=missing
```

Consume it from a downstream `conanfile.txt`:

```ini
[requires]
pdf_oxide_cpp/0.3.82

[generators]
CMakeDeps
CMakeToolchain
```

then in your `CMakeLists.txt`:

```cmake
find_package(pdf_oxide_cpp CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE pdf_oxide::pdf_oxide_cpp)
```

The recipe declares `pdf_oxide` as a system lib (you get `-lpdf_oxide`), but it
does **not** build or ship the native library — provide the prebuilt
`libpdf_oxide` on the linker search path.

> The **vcpkg** port lives upstream in `microsoft/vcpkg` and is submitted /
> updated manually; it is not maintained in this repo.

## Quick start

<!-- quickstart: cpp/examples/01_basic_extraction.cpp -->
```cpp
// 01_basic_extraction — build a PDF from Markdown, then extract it back.
//
// Run in CI as a smoke example (no external PDF fixture needed).
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdio>
#include <iostream>

int main() {
    try {
        // Build a small PDF from Markdown.
        auto pdf = pdf_oxide::Pdf::from_markdown(
            "# Hello pdf_oxide\n\nThis is a **C++** binding smoke example.\n");

        // Serialize and re-open it.
        std::vector<std::uint8_t> bytes = pdf.to_bytes();
        auto doc = pdf_oxide::Document::open_from_bytes(bytes);

        std::cout << "pages:   " << doc.page_count() << "\n";
        auto v = doc.version();
        std::cout << "version: " << static_cast<int>(v.major) << "."
                  << static_cast<int>(v.minor) << "\n";
        std::cout << "--- text (page 0) ---\n" << doc.extract_text(0) << "\n";
        std::cout << "--- markdown (all) ---\n" << doc.to_markdown_all() << "\n";
        return 0;
    } catch (const pdf_oxide::Error& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with C++ (snake_case, `pdf_oxide::` namespace) casing; `cpp/include/pdf_oxide/pdf_oxide.hpp` lists every call. Errors are thrown as `pdf_oxide::Error`.

## Concurrency and async

All calls are synchronous and block the calling thread; there is no
cancellation. Offload long calls (`to_markdown_all`, rendering, OCR) with
`std::async` or your own thread pool. The wrapper adds no synchronization — the
rules below are the native ones (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

- **One `Document`, many threads: reads only.** Read calls (page count, text,
  markdown, HTML, structured JSON, search, render, images, metadata) on one
  `Document` may run concurrently from several threads. Objects a page needs
  for the first time are loaded one thread at a time per document, so the first
  pass scales less than later ones.
- **Exclusive calls.** Validation (PDF/A, PDF/UA, PDF/X), PDF/A conversion,
  OCR, signing, form-data export and source bytes take the document mutably in
  the C ABI: nothing else may run on that `Document` while they do. `close()`,
  destruction and moving from a `Document` are exclusive too — join every
  thread using it first. A `Document::Page` holds a plain pointer to its
  `Document`, which must outlive it.
- **`DocumentEditor`, `Pdf`, `DocumentBuilder` and the other builders: one
  thread at a time.** Every C call on them mutates the handle; wrap shared use
  in a `std::mutex`.
- **One `Document` per thread** is always safe (handles never interact) and
  avoids the shared load lock, at the cost of parsing the file once per thread.

## Examples

<!-- examples:begin -->
- [`cpp/examples/01_basic_extraction.cpp`](../cpp/examples/01_basic_extraction.cpp) — create, open, extract-text, convert
- [`cpp/examples/02_html_extraction.cpp`](../cpp/examples/02_html_extraction.cpp) — convert
- [`cpp/examples/03_words_geometry.cpp`](../cpp/examples/03_words_geometry.cpp) — extract-words
- [`cpp/examples/04_tables_extraction.cpp`](../cpp/examples/04_tables_extraction.cpp) — structured
<!-- examples:end -->

## Platform notes

### Build

The binding links the **default-feature cdylib** (not the Python wheel). Build it
once from the repo root, then build the C++ targets:

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. configure + build the C++ examples and tests
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DPDF_OXIDE_LIB_DIR="$PWD/target/release"
cmake --build cpp/build -j

# 3. run the tests (includes the api-coverage test)
ctest --test-dir cpp/build --output-on-failure
```

CMake inputs:

| variable | default | meaning |
|---|---|---|
| `PDF_OXIDE_INCLUDE_DIR` | `../include` | dir containing `pdf_oxide_c/pdf_oxide.h` |
| `PDF_OXIDE_LIB_DIR` | `../target-wheel/release` | dir containing `libpdf_oxide.{so,dylib}` |

### Layout

```
cpp/
  include/pdf_oxide/pdf_oxide.hpp   header-only RAII wrapper
  examples/                         runnable examples (asserted in CI)
  tests/                            ctest suite incl. test_api_coverage.cpp
  CMakeLists.txt
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `cpp-*` jobs) on Linux + macOS: build cdylib → CMake build →
`ctest` (unit + **api-coverage**) → run example with an output assertion →
clang-format check.
