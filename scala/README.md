# pdf_oxide for Scala

Idiomatic Scala 3 bindings — a **thin facade** over the mature
[`fyi.oxide:pdf-oxide`](../java) Java binding, which owns the single JNI native
bridge (the `pdf_oxide_jni` crate). This module adds **zero native code**: it
uses the Java types directly and layers Scala 3 `extension` methods —
`java.util.Optional[T]` → `Option[T]` (`producerOption`, `valueOption`, …) and
`java.util.List[T]` → `Seq[T]` (`wordsSeq`, `searchSeq`, …). `scala.util.Using`
works on the `AutoCloseable` handles.

> Why a facade? Java, Kotlin, and Scala all run on the JVM, so the native bridge
> is written and tested **once** (in the Java binding). The Scala module is a
> pure-JVM library that depends on it.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

Published to Maven Central. The artifact is cross-versioned for Scala 3, so use
sbt's `%%` (which resolves the `_3` suffix → `pdf-oxide-scala_3`):

```scala
// build.sbt
libraryDependencies += "fyi.oxide" %% "pdf-oxide-scala" % "0.3.81"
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

<!-- quickstart: scala/src/main/scala/examples/BasicExtraction.scala -->
```scala
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture). Uses the Java-backed API
// through the Scala facade (`Using.resource` on the AutoCloseable handles,
// `producerOption` for Optional -> Option, `wordsSeq` for List -> Seq).
package examples

import fyi.oxide.pdf.{Pdf, PdfDocument, producerOption, wordsSeq}
import scala.util.Using

@main def basicExtraction(): Unit =
  Using.resource(
    Pdf.fromMarkdown("# Hello pdf_oxide\n\nThis is a **Scala** binding smoke example.\n")
  ): pdf =>
    Using.resource(PdfDocument.open(pdf.save())): doc =>
      println(s"pages:    ${doc.pageCount()}")
      println(s"producer: ${doc.producerOption.getOrElse("(none)")}")
      println("--- text (page 0) ---")
      println(doc.extractText(0))
      println("--- markdown (all) ---")
      println(doc.toMarkdown())
      println("--- words (page 0) ---")
      doc.page(0).wordsSeq.take(8).foreach(w => println(s"  ${w.text} @ ${w.bbox}"))
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Scala casing; the Java binding's Javadoc lists every call. The facade uses the Java types; its `extension` methods read `Optional[T]` as `Option[T]` (`…Option`) and `java.util.List[T]` as `Seq[T]` (`…Seq`). See also [`java/README.md`](../java/README.md).

## Concurrency and async

This facade adds no native code, so it has the Java binding's behaviour (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)):

- **Every call is blocking JNI.** There are no `Future`/`IO` wrappers. If you
  wrap calls, put them on a blocking-friendly context — `Future(blocking(...))`
  or a dedicated `ExecutionContext`, `IO.blocking` / `ZIO.attemptBlocking` —
  not on the global or compute pool. Cancelling or timing out the wrapper does
  not stop a native call that has started.
- **One `PdfDocument`, many threads: reads only.** Read calls on one open
  document may run concurrently (pinned by the Java binding's concurrent-reads
  test, despite the "not thread-safe" note in its Javadoc). Objects a page
  needs for the first time are loaded one thread at a time per document, so the
  first pass scales less than later ones. `PdfValidator` checks take the
  document mutably: run them when nothing else uses that document.
- **Never `close()` while a call is in flight.** `close()` frees the native
  handle without waiting, and `Using.resource` closes at the end of its block —
  so await every `Future` that reads the document *inside* the block.
- **`DocumentEditor`:** calls are serialized internally, but close it only after
  every call has returned. **`Pdf` and the builders:** one thread at a time.
- **One document per worker** is always safe (handles never interact) and
  avoids the shared load lock, at the cost of parsing the file once per worker.

## Examples

<!-- examples:begin -->
- [`scala/src/main/scala/examples/BasicExtraction.scala`](../scala/src/main/scala/examples/BasicExtraction.scala) — create, open, extract-text, convert
- [`scala/src/main/scala/examples/HtmlExtraction.scala`](../scala/src/main/scala/examples/HtmlExtraction.scala) — convert
- [`scala/src/main/scala/examples/WordsGeometry.scala`](../scala/src/main/scala/examples/WordsGeometry.scala) — extract-words
- [`scala/src/main/scala/examples/TablesExtraction.scala`](../scala/src/main/scala/examples/TablesExtraction.scala) — structured
<!-- examples:end -->

## Platform notes

### Build & test

```bash
# 1. build the JNI native library (full feature set)
cargo build --release -p pdf_oxide_jni --features full

# 2. install the Java binding to ~/.m2 (skip the dev profile's Rust rebuild)
( cd java && mvn -P'!dev' -DskipTests install )

# 3. test the Scala facade (JNI lib located via fyi.oxide.pdf.lib.path)
cd scala
sbt -DPDF_OXIDE_JNI_LIB="$PWD/../target/release/libpdf_oxide_jni.so" test
sbt -Dfyi.oxide.pdf.lib.path="$PWD/../target/release/libpdf_oxide_jni.so" 'runMain examples.basicExtraction'
```

`PDF_OXIDE_JNI_LIB` points the Java `NativeLoader` at the JNI library; it
defaults to `../target/release/libpdf_oxide_jni.so`.

### Layout

```
scala/
  src/main/scala/fyi/oxide/pdf/PdfOxide.scala   Scala idioms (Optional -> Option, List -> Seq extensions)
  src/main/scala/examples/                      runnable examples (BasicExtraction, HtmlExtraction,
                                                TablesExtraction, WordsGeometry), run in CI
  src/test/scala/fyi/oxide/pdf/ApiCoverageSpec.scala  coverage over the Java-backed API
  build.sbt
```

### Verification (CI)

`.github/workflows/bindings.yml` (the `scala-*` jobs) on Linux + macOS: build the JNI cdylib → install
the Java binding to local Maven → JDK 17 + sbt → scalafmt check → `sbt test`
(api-coverage) → run example with an output assertion.
