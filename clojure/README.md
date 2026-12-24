# pdf_oxide for Clojure

Idiomatic Clojure bindings — a **thin wrapper** over the mature
[`fyi.oxide:pdf-oxide`](../java) Java binding, which owns the single JNI native
bridge (the `pdf_oxide_jni` crate). This namespace adds **zero native code**: it
calls the Java classes directly via interop and returns Clojure-friendly values
(`java.util.List` → vector, `java.util.Optional` → value-or-`nil`). The handle
types (`Pdf`, `PdfDocument`, `DocumentEditor`) are `AutoCloseable`, so use
`with-open`.

> Why a wrapper, not a separate FFI? Java and Clojure both run on the JVM, so the
> native bridge is written and tested **once** (in the Java binding); Clojure-Java
> interop is trivial.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Published to [Clojars](https://clojars.org/) as `fyi.oxide/pdf-oxide-clojure`:

```clojure
;; deps.edn
{:deps {fyi.oxide/pdf-oxide-clojure {:mvn/version "0.3.82"}}}
```

```clojure
;; Leiningen
[fyi.oxide/pdf-oxide-clojure "0.3.82"]
```

The JNI native library (`libpdf_oxide_jni`) comes through the Java artifact.
Its jar carries no library: the Java `NativeLoader` downloads the one for the
running platform (Linux x86_64 or aarch64 with glibc, macOS x86_64 or arm64,
Windows x86_64) from the GitHub Release of its version, checks its SHA-256
against the digest built into the jar, and caches it. For an offline install,
add the platform's classifier jar (`fyi.oxide:pdf-oxide:<version>:<classifier>`).
To use a library you built, set `-Dfyi.oxide.pdf.lib.path=<path>`, or set
`-Dfyi.oxide.pdf.use.systemlib=true` to load it with
`System.loadLibrary("pdf_oxide_jni")` from `java.library.path`. See the Java
README, "How the native library is found".

## Quick start

<!-- quickstart: clojure/src/pdf_oxide/example.clj -->
```clojure
;; basic_extraction — build a PDF from Markdown, then extract it back.
;; Run in CI as a smoke example (no external fixture). Uses the Java-backed API
;; through the Clojure facade (`with-open` on the AutoCloseable handles).
(ns pdf-oxide.example
  (:require [pdf-oxide.core :as pdf]))

(defn -main [& _]
  (with-open [p (pdf/from-markdown "# Hello pdf_oxide\n\nThis is a **Clojure** binding smoke example.\n")
              d (pdf/open (pdf/save p))]
    (println "pages:   " (pdf/page-count d))
    (println "producer:" (or (pdf/producer d) "(none)"))
    (println "--- text (page 0) ---")
    (println (pdf/extract-text d 0))
    (println "--- markdown (all) ---")
    (println (pdf/to-markdown d))
    (println "--- words (page 0) ---")
    (doseq [w (take 8 (pdf/words (pdf/page d 0)))]
      (println "  " (.text w) "@" (.bbox w)))))
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Clojure (kebab-case) casing; `clojure/src/pdf_oxide/core.clj` lists every call. The facade calls the Java binding through interop; see also [`java/README.md`](../java/README.md).

## Concurrency and async

This wrapper adds no native code, so it has the Java binding's behaviour (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)):

- **Every call blocks the calling thread** until the native call returns. Run
  long calls (`to-markdown`, rendering, OCR, validation) on a `future` or an
  executor; a started native call is not interrupted by `future-cancel`, it
  finishes and its result is dropped.
- **One document, many threads: reads only.** Read calls on one open document
  may run concurrently; validation takes the document mutably, so run it when
  nothing else uses that document.
- **Never leave a `with-open` (or call `.close`) while another thread is still
  calling into the document**: join the work first.
- **One document per worker** is always safe and avoids the shared load lock,
  at the cost of parsing the file once per worker.

## Examples

<!-- examples:begin -->
- [`clojure/src/pdf_oxide/example.clj`](../clojure/src/pdf_oxide/example.clj) — create, open, extract-text, convert
- [`clojure/src/pdf_oxide/example_html.clj`](../clojure/src/pdf_oxide/example_html.clj) — convert
- [`clojure/src/pdf_oxide/example_words.clj`](../clojure/src/pdf_oxide/example_words.clj) — extract-words
- [`clojure/src/pdf_oxide/example_tables.clj`](../clojure/src/pdf_oxide/example_tables.clj) — structured
<!-- examples:end -->

## Platform notes

### Build & test

```bash
# 1. build the JNI native library (full feature set)
cargo build --release -p pdf_oxide_jni --features full

# 2. install the Java binding to ~/.m2 (skip the dev profile's Rust rebuild)
( cd java && mvn -P'!dev' -DskipTests install )

# 3. test the Clojure wrapper (JNI lib located via fyi.oxide.pdf.lib.path)
cd clojure
clojure -J-Dfyi.oxide.pdf.lib.path="$PWD/../target/release/libpdf_oxide_jni.so" -M:test
clojure -J-Dfyi.oxide.pdf.lib.path="$PWD/../target/release/libpdf_oxide_jni.so" -M:example
```

The `:test`/`:example` aliases also set `-Djava.library.path=../target/release`,
so `System.loadLibrary("pdf_oxide_jni")` resolves the lib when run from this
directory; pass an absolute `-Dfyi.oxide.pdf.lib.path` to override.

### Layout

```
clojure/
  src/pdf_oxide/core.clj      idiomatic fns over the Java classes (List -> vec, Optional -> nil)
  src/pdf_oxide/example.clj   runnable example (asserted in CI)
  test/pdf_oxide/core_test.clj  coverage over the Java-backed API
  deps.edn
```

### Verification (CI)

`.github/workflows/bindings.yml` (the `clojure-*` jobs) on Linux + macOS: build the JNI cdylib → install
the Java binding to local Maven → JDK 17 + Clojure CLI → clj-kondo → `-M:test`
(api-coverage) → run example with an output assertion.
