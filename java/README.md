# pdf_oxide for Java (`fyi.oxide:pdf-oxide`)

Native Java binding to the pdf_oxide Rust core via JNI (jni-rs 0.22). **JDK 11 LTS floor**, and the same JAR works from Kotlin.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

### Maven

```xml
<dependency>
  <groupId>fyi.oxide</groupId>
  <artifactId>pdf-oxide</artifactId>
  <version>0.3.80</version>
</dependency>
```

### Gradle

```kotlin
// Kotlin DSL
implementation("fyi.oxide:pdf-oxide:0.3.80")
```

```groovy
// Groovy
implementation 'fyi.oxide:pdf-oxide:0.3.80'
```

The JAR carries no native library. On first use, `NativeLoader` downloads the one for **linux x86_64**, **linux aarch64**, **macOS x86_64**, **macOS aarch64** or **windows x86_64** from the GitHub Release of its own version, checks it against the SHA-256 built into the JAR, caches it, and loads a UUID-named copy (multi-classloader safe). For offline installs, add the platform's classifier jar; see [How the native library is found](#how-the-native-library-is-found).

## Quick start

<!-- quickstart: examples/java/01-extract-text/ExtractText.java -->
```java
// 01 — Extract text (Java)
//
// Opens a PDF, prints the page count, then the text of each page.
//
// Compile + run against the built jar (which embeds the JNI native lib):
//   javac -cp pdf_oxide.jar ExtractText.java
//   java  -cp pdf_oxide.jar:. ExtractText ../../../tests/fixtures/simple.pdf

import fyi.oxide.pdf.PdfDocument;

public final class ExtractText {
    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("usage: java ExtractText <pdf>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            int pages = doc.pageCount();
            System.out.println("Pages: " + pages);
            for (int i = 0; i < pages; i++) {
                System.out.println("--- Page " + (i + 1) + " ---");
                System.out.println(doc.extractText(i));
            }
        }
    }
}
```

More: `MarkdownConverter.toMarkdown(doc)` converts a document, `Pdf.fromMarkdown("# Hello")` creates one, and `AutoExtractor.balanced(doc).extractText()` picks the text layer or OCR per page.

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Java casing; the Javadoc of `fyi.oxide.pdf` lists every method. The main classes:

- **`PdfDocument`** — open, authenticate, extractText (page or auto), render PNG, formFields, search, producer/creator, toMarkdown/toHtml convenience
- **`PdfPage`** — words, lines, chars, images, tables, annotations, text(BBox region)
- **`DocumentEditor`** — setFormField, addRedaction, applyRedactionsDestructive, scrubMetadata, save
- **`Pdf`** — fromMarkdown, fromHtml, fromImages, split-by-bookmarks
- **`MarkdownConverter`** — toMarkdown/toHtml × {whole-doc, per-page}
- **`AutoExtractor`** — classifyPageKind, classifyDocumentKinds, extractText, extractAutoPage with simplified `AutoResult`, plus `extractPageJson` / `extractDocumentJson` escape hatch for the full shape (typed reasons + per-region bboxes + confidence)
- **`PdfSigner`** — fromPkcs12, sign with PAdES B-B / B-T / B-LT (TSA over RFC 3161 HTTP), verify, classifyLevel
- **`PdfValidator`** — PDF/A and PDF/UA verdict
- **`PdfPolicy`** — crypto-governance set-once policy

## Exception model

`PdfException extends RuntimeException` (unchecked, per Effective Java Item 71) + 8 typed subclasses (`PdfParseException`, `PdfEncryptedException`, `PdfPermissionException`, `PdfIoException`, `PdfOcrUnavailableException`, `PdfSignatureException`, `PdfInvalidStateException`, `PdfUnsupportedException`) + a `PdfErrorKind` enum for switch-on-enum dispatch.

```java
try (PdfDocument doc = PdfDocument.open(Path.of("encrypted.pdf"))) {
    // ...
} catch (PdfEncryptedException e) {
    // Use PdfDocument.openWithPassword(path, password) instead
} catch (PdfException e) {
    switch (e.kind()) {
        case PARSE -> log.warn("malformed PDF");
        case IO    -> log.warn("io error");
        default    -> log.error("pdf error", e);
    }
}
```

## Lifecycle

`PdfDocument`, `Pdf`, and `DocumentEditor` are `AutoCloseable` with **idempotent close**:

- Calling `close()` twice is safe (no double-free).
- `AtomicLong`-shared state coordinates concurrent close so callers can call `close()` safely from any thread.
- {@link PdfDocument} additionally registers a `Cleaner` backstop that frees the native handle if you forget `close()`. **`Pdf` and `DocumentEditor` do not** — always wrap them in try-with-resources or call `close()` explicitly, or the native handle leaks for the lifetime of the JVM.

```java
try (PdfDocument doc = PdfDocument.open(file)) {
    // ... handle freed at end of try-with-resources
}
```

## Concurrency and async

Every `PdfDocument` read blocks the calling thread until the native call
returns. The `*Async` methods run the same call on an executor and return a
`CompletableFuture`:

```java
try (PdfDocument doc = PdfDocument.open(file)) {
    CompletableFuture<String> md = doc.toMarkdownAsync();               // default executor
    CompletableFuture<byte[]> png = doc.renderAsync(0, 150, myExecutor); // your executor
    CompletableFuture<List<String>> pages = doc.extractTextPagesAsync(); // one task per page
    System.out.println(md.join());
}
```

- **What runs where.** The native call blocks one executor thread for its
  whole length; it never runs on the caller's thread or on
  `ForkJoinPool.commonPool()`. `PdfExecutors.defaultExecutor()` is a shared
  pool of daemon threads (`pdf-oxide-N`), one per available processor; pass
  any `Executor` to the overloads to size your own.
- **Virtual threads (JDK 21+).** `PdfExecutors.virtualThreads()` returns
  `Executors.newVirtualThreadPerTaskExecutor()` on JDK 21+ and is empty before.
  A virtual thread in a native call stays pinned to its carrier for the call,
  so it makes waiting cheap but does not add parallel native work.
- **Cancellation is cooperative.** The native library cannot stop a running
  call. Cancelling a future before its task starts skips the call; a started
  call finishes and its result is dropped. `extractTextPagesAsync` reads one
  page per task and stops before the next page once cancelled.
- **Locks.** An async read takes the document's read lock like the
  synchronous read; `close()` waits for running reads, and a call that starts
  after `close()` fails its future with `PdfInvalidStateException`.
- **Streams.** `doc.pagesStream()` is a lazy `Stream<PdfPage>` (each page is
  made when reached; it is `AutoCloseable` like every stream). Consume it
  before closing the document.
- **Absent values are `Optional`.** Metadata (`producer()`, `creator()`,
  `documentInfo().title()`, ...), `openActionJson()`, `TextStyle.fontName()`,
  `PdfWarning.pageIndex()` and `PdfWarning.specClause()`.

## Examples

<!-- examples:begin -->
- [`examples/java/01-extract-text`](../examples/java/01-extract-text) — open, extract-text
- [`examples/java/02-convert-formats`](../examples/java/02-convert-formats) — convert
- [`examples/java/03-create-pdf`](../examples/java/03-create-pdf) — create
- [`examples/java/04-search-text`](../examples/java/04-search-text) — search
- [`examples/java/05-extract-structured`](../examples/java/05-extract-structured) — extract-words, structured
- [`examples/java/06-edit-document`](../examples/java/06-edit-document) — edit-redact, metadata
- [`examples/java/07-forms-annotations`](../examples/java/07-forms-annotations) — forms, annotations
<!-- examples:end -->

## Platform notes

### How the native library is found

The `fyi.oxide:pdf-oxide` jar holds the Java classes and a table of SHA-256 digests, one for each platform's JNI library. It does not contain the libraries themselves. `NativeLoader` tries these sources in order:

1. `-Dfyi.oxide.pdf.lib.path=<file>`: a library you built or downloaded yourself.
2. `-Dfyi.oxide.pdf.use.systemlib=true`: `System.loadLibrary("pdf_oxide_jni")` from `java.library.path`.
3. A library on the classpath. This is how offline and air-gapped installs work. Add the platform's classifier jar next to the main one:

   ```xml
   <dependency>
     <groupId>fyi.oxide</groupId>
     <artifactId>pdf-oxide</artifactId>
     <version>0.3.80</version>
     <classifier>linux-x86_64</classifier>
   </dependency>
   ```

   The classifiers are `linux-x86_64`, `linux-aarch64`, `osx-x86_64`, `osx-aarch64` and `windows-x86_64`. Maven Central carries them for minor releases (`X.Y.0`). For every release, the same jars and libraries are assets of the [GitHub Release](https://github.com/yfedoseev/pdf_oxide/releases).
4. The release download. On first use, the loader downloads `pdf_oxide_jni-<classifier>.<so|dylib|dll>` from the GitHub Release of its own version (tag `v<version>`). It loads the library only if the file's SHA-256 matches the digest in the jar; a file that does not match is never loaded. The verified file is cached at `<cache>/<version>/<classifier>/`, so later runs, and other JVMs, do not download it again. A download is written to a temporary file and moved into place atomically, so a JVM never sees a partial file.
5. If none of these works, an `UnsatisfiedLinkError` names each remedy.

Release assets also carry a build-provenance attestation. You can check one with `gh attestation verify pdf_oxide_jni-linux-x86_64.so --repo yfedoseev/pdf_oxide`.

### System properties (advanced)

| Property | Default | Purpose |
|---|---|---|
| `fyi.oxide.pdf.lib.path` | unset | Path to a native library to load directly |
| `fyi.oxide.pdf.use.systemlib` | `false` | Use `System.loadLibrary("pdf_oxide_jni")` from `java.library.path` |
| `fyi.oxide.pdf.tempdir` | `java.io.tmpdir` | Override the temp directory for extracting a classpath library (useful for read-only `/tmp` deployments) |
| `fyi.oxide.pdf.offline` | `false` | `true` never downloads; the library must come from 1–3 or the cache |
| `fyi.oxide.pdf.cache.dir` | `$XDG_CACHE_HOME/pdf-oxide` or `~/.cache/pdf-oxide` (Linux), `~/Library/Caches/pdf-oxide` (macOS), `%LOCALAPPDATA%\pdf-oxide\cache` (Windows) | Download cache |
| `fyi.oxide.pdf.download.url` | `https://github.com/yfedoseev/pdf_oxide/releases/download` | Where releases are downloaded from: an internal mirror, or a `file:` directory laid out as `<base>/v<version>/<asset>`. The SHA-256 check applies to any source. |

### Kotlin

The JAR works directly from Kotlin — no extra adapter artifact needed. All value types use record-shaped accessors (`bbox.x()`, `bbox.y()`) which become Kotlin properties (`bbox.x`, `bbox.y`).

```kotlin
import fyi.oxide.pdf.PdfDocument

PdfDocument.open(Path.of("report.pdf")).use { doc ->
    println("pages: ${doc.pageCount}")
    println(doc.extractText(0))
}
```

A future companion artifact will add Kotlin extension functions for idiomatic flow / coroutine APIs.

### FIPS 140-3

For FIPS-validated deployments, build `pdf_oxide_jni` with `--no-default-features --features fips,signatures` (excludes MD5/RC4 legacy-crypto). See [FIPS guide](../docs/FIPS_GUIDE.md).

## License

MIT OR Apache-2.0 — same as the rest of pdf_oxide.
