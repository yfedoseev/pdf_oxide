# pdf_oxide for Kotlin

Idiomatic Kotlin/JVM bindings for the desktop JVM — a **thin facade** over the
mature [`fyi.oxide:pdf-oxide`](../java) Java binding, which owns the single JNI
native bridge (the `pdf_oxide_jni` crate). This module adds **zero native code**:
it re-exports the Java types (`PdfDocument`, `Pdf`, `PdfPage`, `DocumentEditor`,
`PdfSigner`, `PdfValidator`, `AutoExtractor`, the `geometry`/`text`/`table`/
`search` value types, …) and layers Kotlin sugar — `Optional<T>` → `T?`
(`producerOrNull()`, `valueOrNull()`, …) and `use { }` on the `AutoCloseable`
handles.

> Why a facade? Java, Kotlin, and Scala all run on the JVM, so the native bridge
> is written and tested **once** (in the Java binding). The Kotlin module is a
> pure-JVM library that depends on it.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Published to Maven Central as `fyi.oxide:pdf-oxide-kotlin`:

```kotlin
// build.gradle.kts
dependencies {
    implementation("fyi.oxide:pdf-oxide-kotlin:0.3.82")
}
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

**Android is not supported yet.** No Android library is built, and the loader
picks the Linux library, a glibc build that Android cannot load.

## Quick start

<!-- quickstart: kotlin/src/main/kotlin/examples/BasicExtraction.kt -->
```kotlin
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture). Uses the Java-backed API
// through the Kotlin facade (note `use { }` on the AutoCloseable handles).
package examples

import fyi.oxide.pdf.Pdf
import fyi.oxide.pdf.PdfDocument
import fyi.oxide.pdf.producerOrNull

fun main() {
    Pdf
        .fromMarkdown("# Hello pdf_oxide\n\nThis is a **Kotlin** binding smoke example.\n")
        .use { pdf ->
            PdfDocument.open(pdf.save()).use { doc ->
                println("pages:    ${doc.pageCount()}")
                println("producer: ${doc.producerOrNull() ?: "(none)"}")
                println("--- text (page 0) ---")
                println(doc.extractText(0))
                println("--- markdown (all) ---")
                println(doc.toMarkdown())
                println("--- words (page 0) ---")
                doc
                    .page(0)
                    .words()
                    .take(8)
                    .forEach { println("  ${it.text()} @ ${it.bbox()}") }
            }
        }
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Kotlin casing; the Java binding's Javadoc lists every call. The facade re-exports the Java types; `kotlin/src/main/kotlin/fyi/oxide/pdf/PdfOxide.kt` adds the Kotlin idioms (`Optional<T>` read as `T?` through `…OrNull()` extensions). See also [`java/README.md`](../java/README.md).

## Concurrency and async

This facade adds no native code, so it has the Java binding's behaviour (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)):

- **Every call is blocking JNI.** There are no `suspend` functions or `Flow`s.
  From coroutines, run long calls (`toMarkdown()`, rendering, OCR, validation)
  in `withContext(Dispatchers.IO) { … }`, never on a UI thread. Coroutine cancellation does not interrupt a native call that has
  started — it finishes, and its result is dropped.
- **One `PdfDocument`, many threads: reads only.** Read calls on one open
  document may run concurrently (pinned by the Java binding's concurrent-reads
  test, despite the "not thread-safe" note in its Javadoc). Objects a page
  needs for the first time are loaded one thread at a time per document, so the
  first pass scales less than later ones. `PdfValidator` checks take the
  document mutably: run them when nothing else uses that document.
- **Never `close()` (or leave a `use { }` block) while another thread or
  coroutine is still calling into the document** — `close()` frees the native
  handle without waiting for calls in flight. Join the work first.
- **`DocumentEditor`:** calls are serialized internally, but close it only after
  every call has returned. **`Pdf` and the builders:** one thread at a time.
- **One document per worker** is always safe (handles never interact) and
  avoids the shared load lock, at the cost of parsing the file once per worker.

## Examples

<!-- examples:begin -->
- [`kotlin/src/main/kotlin/examples/BasicExtraction.kt`](../kotlin/src/main/kotlin/examples/BasicExtraction.kt) — create, open, extract-text, convert
- [`kotlin/src/main/kotlin/examples/HtmlExtraction.kt`](../kotlin/src/main/kotlin/examples/HtmlExtraction.kt) — convert
- [`kotlin/src/main/kotlin/examples/WordsGeometry.kt`](../kotlin/src/main/kotlin/examples/WordsGeometry.kt) — extract-words
- [`kotlin/src/main/kotlin/examples/TablesExtraction.kt`](../kotlin/src/main/kotlin/examples/TablesExtraction.kt) — structured
<!-- examples:end -->

## Platform notes

### Build & test

The Java binding owns the JNI library (`pdf_oxide_jni`); build it, install the
Java artifact to your local Maven repo, then build the facade:

```bash
# 1. build the JNI native library (full feature set)
cargo build --release -p pdf_oxide_jni --features full

# 2. install the Java binding to ~/.m2 (skip the dev profile's Rust rebuild)
( cd java && mvn -P'!dev' -DskipTests install )

# 3. test the Kotlin facade (JNI lib located via fyi.oxide.pdf.lib.path)
cd kotlin
gradle test      -DPDF_OXIDE_JNI_LIB="$PWD/../target/release/libpdf_oxide_jni.so"
gradle runExample -DPDF_OXIDE_JNI_LIB="$PWD/../target/release/libpdf_oxide_jni.so"
```

`PDF_OXIDE_JNI_LIB` points the Java `NativeLoader` at the JNI library (via the
`-Dfyi.oxide.pdf.lib.path` system property); it defaults to
`../target/release/libpdf_oxide_jni.so`.

### Layout

```
kotlin/
  src/main/kotlin/fyi/oxide/pdf/PdfOxide.kt     Kotlin idioms (Optional -> nullable extensions)
  src/main/kotlin/examples/BasicExtraction.kt   runnable example (asserted in CI)
  src/test/kotlin/fyi/oxide/pdf/ApiCoverageTest.kt  coverage over the Java-backed API
  build.gradle.kts / settings.gradle.kts
```

### Verification (CI)

`.github/workflows/bindings.yml` (the `kotlin-*` jobs) on Linux + macOS: build the JNI cdylib → install
the Java binding to local Maven → JDK 17 + Gradle → ktlint + detekt → `gradle
test` (api-coverage) → run example with an output assertion.
