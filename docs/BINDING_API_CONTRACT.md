# pdf_oxide binding API contract (CORE)

The canonical CORE surface every language binding must expose, consistently.
Capability **stems** and **signatures** are uniform; only **casing** follows each
language's convention (camelCase, snake_case, kebab-case, PascalCase types).

The contract is a **per-language conformance profile**: the conventions and
stems below hold everywhere, and where a language's idiom calls for another
spelling or shape, the [conformance profile](#per-language-conformance-profile)
names it and says why. `scripts/check_binding_contract.py` (run by `make
c-header-check` in CI) reads the stem tables and the spelling table of this
document and fails when the Rust, Python or Node surface does not define a
stem's spelling, or when a stem has no row in the spelling table, so the
document and those surfaces cannot drift apart unnoticed.

Every binding's whole exposed API — its C ABI symbols and the methods it
offers — is recorded in `binding-api-manifest.json`, with the coverage tier it
declares (`full`, or `partial` with the subset stated). The lint job runs
`scripts/check_api_parity.py`, which fails when a recorded name disappears
without a `removed` entry giving the reason, or a binding falls below its
tier; on a pull request it also compares with the base branch's manifest.

## Conventions (uniform across all bindings)

- **Error payload**: every failure carries `{ code: int, op: string }` — the C-ABI
  error code and the operation name. (Exceptions, error unions, `{:error, code}`
  tuples, or `NSError` userInfo — but always both fields.)
- **Page index**: 0-based and **required** (no default-argument shortcuts).
- **Resource freeing**: an explicit, idempotent `close` is exposed in every
  binding (in addition to any RAII/finalizer/GC). Using a closed handle raises a
  uniform "handle is closed" error.
- **`version`** returns a named `{ major, minor }` value (struct/record/map/named
  list) — never a bare tuple or out-params.

## Capability stems

`Document` (opened PDF):

| stem | signature | notes |
|---|---|---|
| `open` | `(path) -> Document` | |
| `open_from_bytes` | `(bytes) -> Document` | NOT `open_bytes` / `openData` |
| `open_with_password` | `(path, password) -> Document` | dedicated entry point, NOT a password option on `open` |
| `page_count` | `() -> int` | |
| `version` | `() -> {major, minor}` | named value |
| `is_encrypted` | `() -> bool` | method form (`?`-suffix where that is the language's boolean idiom) |
| `has_structure_tree` | `() -> bool` | method form |
| `extract_text` | `(page) -> string` | page required |
| `to_plain_text` | `(page) -> string` | page required |
| `to_markdown` | `(page) -> string` | page required |
| `to_html` | `(page) -> string` | page required |
| `to_markdown_all` | `() -> string` | |
| `extract_structured_json` | `(page) -> string` | page required |
| `close` | `() -> void` | idempotent |

`Pdf` (builder):

| stem | signature |
|---|---|
| `from_markdown` | `(markdown) -> Pdf` |
| `from_html` | `(html) -> Pdf` |
| `from_text` | `(text) -> Pdf` |
| `save` | `(path) -> void` |
| `save_to_bytes` | `() -> bytes` |
| `close` | `() -> void` (idempotent) |

## Casing per language

| stem example | C++/R/Julia/Elixir | Kotlin/Swift/Dart/Scala/Zig | Clojure | Obj-C |
|---|---|---|---|---|
| `open_from_bytes` | `open_from_bytes` | `openFromBytes` | `open-from-bytes` | `openFromBytes:error:` |
| `is_encrypted` | `is_encrypted` / `encrypted?` (Elixir) | `isEncrypted` | `encrypted?` | `isEncrypted` |

Zig follows its standard library style: functions are camelCase
(`Document.openFromBytes`, `Pdf.fromMarkdown`) and types are PascalCase
(`Document`, `Pdf`).

Memory string returns free via `free_string`; byte buffers via `free_bytes`
(never `free_string` on a byte buffer).

## Extended surface (added v0.3.68, all bindings)

Document, additional canonical methods (wrap existing C ABI):

| stem | signature | C ABI |
|---|---|---|
| `to_html_all` | `() -> string` | `pdf_document_to_html_all` |
| `to_plain_text_all` | `() -> string` | `pdf_document_to_plain_text_all` |
| `authenticate` | `(password) -> bool` | `pdf_document_authenticate` (wrong password = `false`, not an error) |
| `page` | `(index) -> Page` | 0-based; Page keeps its Document alive |

`Page` (lightweight, holds its Document + index; flat per-page C calls):

| stem | signature |
|---|---|
| `text` | `() -> string` (extract_text) |
| `markdown` | `() -> string` (to_markdown) |
| `html` | `() -> string` (to_html) |
| `plain_text` | `() -> string` (to_plain_text) |

Cased per language (e.g. `toHtmlAll`/`to_html_all`/`to-html-all`/`pdf_to_html_all`;
`plainText`/`plain_text`/`plain-text`; Obj-C `toHtmlAllWithError:`, `authenticate:error:`,
`pageAtIndex:`).

## Per-language conformance profile

### Error payload

| surface | failure | `code` (C ABI taxonomy) | `op` |
|---|---|---|---|
| C ABI | `*error_code` out-parameter; message from `pdf_oxide_last_error_message` | the out-parameter | the function called |
| Rust | `Result<T, pdf_oxide::error::Error>`: the variant is the kind | derived from the variant by the C ABI (`Io` 2, parse family 3, `LayoutAnalysis` 4, `InvalidOperation` 1, unsupported 8, otherwise 5) | the method called (Rust errors carry no operation name; the caller has it) |
| Python | `PdfOxideError` and its subclasses (`PdfParseError`, `PdfIoError` — also an `OSError`, with `PdfFileNotFoundError` and `PdfPermissionError` under it —, `PdfAuthenticationError`, `PdfFeatureNotEnabledError`) | `.code`: the code the C ABI gives the same Rust error; 1 for a password that does not open the document (`PdfAuthenticationError`, whether the constructor or a later read of a still-locked document finds it; the C ABI codes `EncryptedPdf` 1 too); for a failure with no Rust error behind it, 8 for a missing capability, 5 otherwise | `.op`: the name of the native method or function that failed (`"extract_text"`, `"from_bytes"`, `"__init__"` for the constructor); an alias reports the method it delegates to (`open_from_bytes` reports `"from_bytes"`), and a failure inside a shared step reports that step (`"sync_with_edits"`) |
| Node | `PdfException` and its subclasses | `.ffiCode` (`.code` is the binding's own 4-digit code, kept for existing callers) | `.op`: the addon function that failed (`"extractText"`) |
| Swift | `PdfOxideError { code, op }` | `code` | `op` |
| WASM | a JS `Error` (`PdfAuthenticationError` for a password or key that does not open the document); an argument refused before the library is reached, or a call on a closed handle, is a `TypeError` with `op` and no `code` | `.code`: the code the C ABI gives the same Rust error, 1 for a wrong password, 8 for a missing capability, 5 for a failure with no Rust error behind it | `.op`: the JS name of the export that failed (`"extractText"`, `"constructor"`); an alias reports the export it delegates to |

Argument errors raised before the library is reached (a closed document, a
wrong type, an option a method does not know) are the language's own argument
errors (`ValueError`/`TypeError`, `TypeError`/`RangeError`, `ArgumentError`)
and carry no C ABI code. The other bindings report the code through their own
error channel (`{:error, code}` tuples in Elixir, `PdfOxideError(code, op)` in
Dart, the error domain's code in Objective-C, ...).

### Page index

0-based and required everywhere. A negative index is an argument error, never
"count from the end": the C ABI refuses it with code 1, Node's `page()` throws
`RangeError`, Elixir's document and editor functions raise `ArgumentError`,
Python's page arguments are unsigned. One deviation, Python's sequence
protocol: `doc[-1]` is the last page, as for every Python sequence; the page
methods (`extract_text(page)`, ...) still refuse a negative index.

### `version`

| surface | shape | why |
|---|---|---|
| Rust | `(u8, u8)` — `(major, minor)` | Rust has no named tuple; the tuple's ordering is what callers use (`doc.version() < (1, 5)`), and a struct would break every `let (major, minor) = doc.version()` for no gain in meaning |
| Python | `PdfVersion(major, minor)`, a `NamedTuple` | named fields, and still a tuple, so unpacking and comparison with `(1, 7)` keep working (the `sys.version_info` shape) |
| Node | `{ major, minor }` (`version()`, and `getVersion()` for existing callers) | |
| WASM | `{ major, minor }` (`version()`), a plain object | |

### Opening

| stem | Rust | Python | Node |
|---|---|---|---|
| `open` | `PdfDocument::open(path)` | `PdfDocument.open(path)`, and the constructor `PdfDocument(path)` | `PdfDocument.open(path)` |
| `open_from_bytes` | `PdfDocument::from_bytes(bytes)` (the Rust API guidelines' `from_*` constructor; `open_from_bytes` is its deprecated alias) | `PdfDocument.open_from_bytes(data)`, and `PdfDocument.from_bytes(data)` | `PdfDocument.openFromBytes(bytes)`, and `openFromBuffer` for existing callers |
| `open_with_password` | `PdfDocument::open_with_password(path, password)` — a password that does not open the file is `Error::EncryptedPdf`; the C ABI's `pdf_document_open_with_password` refuses it with code 1, Go with `ErrInvalidPassword`, Node with `InvalidPassword` | `PdfDocument.open_with_password(path, password)`, `open_with_password_from_bytes(data, password)` | `PdfDocument.openWithPassword(path, password)` |

Python also keeps the `password=` keyword of the constructor and of
`from_bytes`: it is the established convention of the Python PDF libraries,
and the dedicated entries sit beside it.

A document opened without the password it needs is locked: its text and
conversions fail with the authentication error everywhere (Rust
`Error::EncryptedPdf`, C ABI code 1), never empty output that reads as a
blank page.

### Release

Rust releases a document when it is dropped (RAII); there is no `close`. Every
binding has an explicit, idempotent `close` as well as its finalizer.
WASM's `close()` (on `WasmPdfDocument` and `WasmPdf`) is that `close`;
wasm-bindgen's `free()` beside it releases one handle, and a document's
page regions share the document, so a closed document's regions are closed
too.

### Spellings checked in CI

The spelling of every stem of the tables above in the three surfaces
`scripts/check_binding_contract.py` checks. A spelling is a function, method or
property the surface defines; `—` marks a stem the surface answers another way,
with the reason in the last column.

| stem | Rust | Python | Node | note |
|---|---|---|---|---|
| `open` | `open` | `open` | `open` | |
| `open_from_bytes` | `from_bytes` | `open_from_bytes` | `openFromBytes` | |
| `open_with_password` | `open_with_password` | `open_with_password` | `openWithPassword` | |
| `page_count` | `page_count` | `page_count` | `pageCount` | |
| `version` | `version` | `version` | `version` | |
| `is_encrypted` | `is_encrypted` | `is_encrypted` | `isEncrypted` | |
| `has_structure_tree` | `structure_tree` | `has_structure_tree` | `hasStructureTree` | Rust returns the tree itself (`Option`), which says whether there is one |
| `extract_text` | `extract_text` | `extract_text` | `extractText` | |
| `to_plain_text` | `to_plain_text` | `to_plain_text` | `toPlainText` | |
| `to_markdown` | `to_markdown` | `to_markdown` | `toMarkdown` | |
| `to_html` | `to_html` | `to_html` | `toHtml` | |
| `to_markdown_all` | `to_markdown_all` | `to_markdown_all` | `toMarkdownAll` | |
| `extract_structured_json` | `extract_structured` | `extract_structured_json` | `extractStructuredJson` | Rust returns the typed value; `serde_json::to_string` of it is the JSON the others return |
| `close` | — | `close` | `close` | Rust: dropped, see Release |
| `from_markdown` | `from_markdown` | `from_markdown` | `fromMarkdown` | |
| `from_html` | `from_html` | `from_html` | `fromHtml` | |
| `from_text` | `from_text` | `from_text` | `fromText` | |
| `save` | `save` | `save` | `save` | |
| `save_to_bytes` | `save_to_bytes` | `save_to_bytes` | `saveToBytes` | |
| `to_html_all` | `to_html_all` | `to_html_all` | `toHtmlAll` | |
| `to_plain_text_all` | `to_plain_text_all` | `to_plain_text_all` | `toPlainTextAll` | |
| `authenticate` | `authenticate` | `authenticate` | `authenticate` | |
| `page` | — | `page` | `page` | Rust has no page view; every page call takes the index |
| `text` | — | `text` | `text` | Page view |
| `markdown` | — | `markdown` | `markdown` | Page view |
| `html` | — | `html` | `html` | Page view |
| `plain_text` | — | `plain_text` | `plainText` | Page view |

## Signatures and shapes of the shared calls

The stems above fix names; these fix arguments and return shapes for the calls
the surfaces share beyond them.

### Text extraction options

`extract_text(page, options)` takes the same five options everywhere; a
surface without them lacks the capability, not a convenience.

| option | meaning | Rust | Python | Node | C ABI (`pdf_document_extract_text_with_options` JSON) |
|---|---|---|---|---|---|
| region | only the text intersecting the rectangle | `extract_text_in_rect(page, rect, mode)` | `region=(x, y, w, h)` | `region: {x, y, width, height}` | `"region": [x, y, w, h]` |
| layers left out | optional-content group names (§8.11) | `extract_text_filtered(page, layers, inks)` | `exclude_layers=[...]` | `excludeLayers: [...]` | `"exclude_layers"` |
| inks left out | Separation/DeviceN ink names (§8.6.6.4) | as above | `exclude_inks=[...]` | `excludeInks: [...]` | `"exclude_inks"` |
| table detection | whole-page extraction only; default on | `extract_text_with_options(page, &ConversionOptions)` | `extract_tables=False` | `extractTables: false` | `"extract_tables"` |
| artifacts | whole-page extraction only; default on | as above | `include_artifacts=False` | `includeArtifacts: false` | `"include_artifacts"` |

The layer and ink names come from `get_layers()` and `get_page_inks(page)`
(Node `getLayers()`, `getPageInks(page)`; C ABI `pdf_document_get_layers_json`,
`pdf_document_get_page_inks_json`). An option a surface does not know is an
error (Node `TypeError`, C ABI code 1), never ignored. Through the C ABI (and
so Node), turning off table detection or artifacts together with a region or
an exclusion is an error too, since the scoped extractions would ignore it;
Python's `extract_text` documents that it ignores those two flags there.

### Conversion options

`to_markdown` / `to_html` / `to_plain_text` and their `_all` forms take the
fields of Rust's `ConversionOptions`: Rust requires the struct
(`&ConversionOptions::default()` for the defaults), Python takes them as
keyword arguments with the defaults, Node takes an optional object whose keys
are the C ABI's JSON keys (`include_artifacts`, `extract_tables`, ...), and the
C ABI takes that JSON in the `_with_options` functions. Each is the language's
usual way of passing named options; the set of options is the same.

### Rectangles

A box is `(x, y, width, height)` in PDF user space, origin at the page's
bottom left (the coordinates of §8.3.2.3): Python returns it as a 4-tuple in
that order (`bbox`), Node as the fields `x`, `y`, `width`, `height` on the
record, the C ABI through four out-parameters. No surface returns
`(x0, y0, x1, y1)`.

### Words

| field | Rust (`Word`) | Python (`Word`) | Node (`Word`) |
|---|---|---|---|
| text | `text: String` | `text: str` | `text: string` — never `null`: a word whose text cannot be read fails the extraction |
| box | `bbox: Rect` | `bbox: (x, y, w, h)` | `x`, `y`, `width`, `height` |
| font | `dominant_font`, `avg_font_size`, `is_bold`, `is_italic` | `font_name`, `font_size`, `is_bold`, `is_italic` | `fontName`, `fontSize`, `isBold` (from `extractWords`) |
| order | `sequence` | `sequence` | `sequence` |
| rotation | `rotation_degrees` | `rotation_degrees` | `rotationDegrees` |

Rust's and Python's `chars` (the word's characters) and `is_italic` have no
Node field: the C ABI's word accessors expose neither, and Node reads
characters with `extractChars`.

### Page count

`page_count` is an integer everywhere: Rust `Result<usize>`, Python an `int`
(`PdfDocument.page_count`; calling it, the old form, still works and warns),
Node a `number` (`pageCount()`).

## Async and concurrency

Every binding answers the same five questions the same way: which calls may
overlap on one handle, what async surface exists and what it occupies, what
cancellation means, how to run extraction in parallel, and what the tests pin.
This section states what the core and the C ABI support today; where a binding
falls short of it, the binding's README says so.

### What the core guarantees

- **`PdfDocument` is `Send + Sync`.** A compile-time assertion in
  `src/document.rs` enforces it; all interior state (reader, object/font/page
  caches) sits behind `Mutex`/atomics. Read calls take `&self`, so many threads
  may read one document at once. The suites `tests/test_concurrent_reads_equal_serial_reads.rs`,
  `tests/test_shared_document_reads_match_serial.rs`,
  `tests/test_concurrent_page_reads_match_serial_reads.rs` and
  `tests/test_concurrent_document_reads.rs` pin that N threads sharing one
  document return, page by page, exactly what one thread returns.
- **Cold object loads on one document are serialized.** Each document has one
  `load_lock`. An object that is not yet in the document's object cache is
  loaded while holding it; a cache hit does not take it. So the first pass over
  a shared document (every page's content streams, fonts and resources are
  cold) runs largely one thread at a time, and later passes over cached objects
  run in parallel. The object cache is bounded (FIFO eviction), so a very large
  document can reload evicted objects under the lock. Parsing, layout and
  rendering that follow a load are not under the lock.
- **`DocumentEditor`, `Pdf` and the builders are not shareable.** Their C ABI
  entry points take the handle mutably — including getters such as
  `document_editor_get_page_count` — so every call on one of these handles must
  be serialized.
- **No cancellation.** The core has no cancellation token or progress hook. A
  native call, once entered, runs to completion (or to an error).
- **No async.** The core is synchronous by design. Every async surface in a
  binding is an offload of a blocking native call onto some thread.

### The C ABI handle contract

`src/ffi.rs` (module docs, "Handle Ownership Contract") hands out handles as raw
`Box` pointers and does **no** locking of its own. The rules a binding must
enforce, or document for its callers when it does not:

| handle | may overlap on one handle | must be serialized | exclusive |
|---|---|---|---|
| Document (`PdfDocument*`) | read calls: page count, text/markdown/html/plain-text, structured JSON, search, render, images, annotations, metadata, `authenticate` | the few `pdf_*` functions that take the document mutably: `pdf_document_sign`, `pdf_validate_pdf_a_level`, `pdf_validate_pdf_ua`, `pdf_validate_pdf_x_level`, `pdf_convert_to_pdf_a`, `pdf_document_export_form_data_to_bytes`, `pdf_document_get_source_bytes`, `pdf_ocr_page_needs_ocr`, `pdf_ocr_extract_text` — these must not overlap **any** other call on the same handle | `pdf_document_free` |
| Page view (Document + index) | as its Document | as its Document | the Document's free |
| Editor (`DocumentEditor*`) | nothing | every call | `document_editor_free` |
| Builders (`Pdf*`, `FfiDocumentBuilder*`, `FfiPageBuilder*`, …) | nothing | every call | the matching `*_free` |

Distinct handles never interact: N documents on N threads need no coordination
(the font cache they share is internally locked).

**Close/dispose is exclusive.** Freeing a handle while another thread is inside
any call on it is a use-after-free. A binding's `close` must either wait for
in-flight calls (an exclusive lock, as below) or document that the caller must
ensure no call is in flight. The same holds for finalizers/cleaners: a binding
must keep its wrapper reachable for the duration of each native call so a
finalizer cannot free the handle mid-call.

### Reference policy

The Go binding is the reference (`go/pdf_oxide.go`, `PdfDocument`): a
`sync.RWMutex` per document; read calls take the shared lock and run
concurrently; `Close` and the calls whose C functions take the document mutably
take the exclusive lock; `DocumentEditor` and the document/page builders take
an exclusive lock on every call (its `PdfCreator` builder has no lock and is
single-goroutine). A closed handle raises the uniform "handle is closed" error instead of
reaching the C ABI. C# (`ReaderWriterLockSlim` on `PdfDocument`) follows the
same shape.

A binding that does **not** guard its handles must say so in its README, in
these terms: one document may be read from many threads; the mutable calls
above, `close`, and every editor/builder call need the caller's own
serialization; and a handle must not be closed (or collected) while a call on
it is in flight.

### Async surfaces

An async method is an offload. Each one documents what it blocks, whether it can
be cancelled, and what it occupies. Today:

| binding | async surface | what it occupies | cancellation |
|---|---|---|---|
| Rust | none (sync API); `parallel` feature: `ParallelExtractor` runs on the rayon pool | rayon worker threads | none |
| Python | `AsyncPdfDocument`, `AsyncPdf`, `AsyncOfficeConverter` (`python/pdf_oxide/_async.py`): `loop.run_in_executor` on a per-document single-worker `ThreadPoolExecutor` | one pool thread per async document; calls on one document run one at a time | an awaiting task can be cancelled, but the native call already running finishes |
| C# | `*Async(…, CancellationToken)` methods: `Task.Run` around the sync call; `*PagesAsync` and `SearchAllAsync` stream pages as `IAsyncEnumerable`, one offloaded call per page | a thread-pool thread for the whole native call (per page for the streams) | the token is checked before the call starts; the streams check it before every page |
| Node | `*Async` render methods on `PdfDocument` serialize through a per-instance mutex but run the native call on the calling (main) thread; the addon has no async work items. `WorkerPool` (`js/src/workers/`) runs tasks on `worker_threads`, each opening the document from a path | the main thread (`*Async`); a worker thread per task (`WorkerPool`) | none (`WorkerPool` has a task timeout) |
| Go | none: callers use goroutines; a cgo call pins its OS thread for the call | one OS thread per in-flight call | none |
| Java | `*Async` methods returning `CompletableFuture` (`extractTextAsync`, `toMarkdownAsync`, `renderAsync`, `searchAsync`, `extractTextPagesAsync`, ...) on `PdfExecutors.defaultExecutor()` (a bounded daemon pool, one thread per processor) or an `Executor` the caller passes | one executor thread for the whole native call (per page for `extractTextPagesAsync`) | cancelling the future before its task starts skips the call; `extractTextPagesAsync` stops before the next page |
| Kotlin / Scala | none | the caller's thread | none |
| Swift | `SharedDocument` (`swift/Sources/PdfOxide/SharedDocument.swift`): `async` methods resumed through a continuation from the document's own concurrent `DispatchQueue`; a reader-writer lock lets reads overlap and makes `close()` and `exclusive { }` wait | a `DispatchQueue` thread for the whole native call | a task cancelled before the native call starts gets `CancellationError`; `textPages()` checks before every page |
| Objective-C | `POXSharedDocument`: completion-handler methods returning `NSProgress`, run on the document's own concurrent dispatch queue under a reader-writer lock; `close` and `exclusive:` wait for running calls | a dispatch-queue thread for the whole native call | cancelling the `NSProgress` before the native call starts skips it; `extractTextPages...` checks before every page |
| C++, Zig, Julia, Dart, others | none | the caller's thread (Dart: the calling isolate) | none |

Requirements for any async surface a binding adds:

1. Offload the **heavy** calls first — full-document conversion
   (`to_markdown_all` and friends), render, OCR, validation, save — onto a
   thread the language's runtime does not need for anything else: a dedicated
   or blocking pool (JVM executor, .NET thread pool, `Dispatchers.IO`, a
   `DispatchQueue`, `Isolate.run`, a dirty scheduler), never the event loop,
   UI thread or a cooperative pool.
2. State in the method's docs that it offloads a blocking call, which resource
   it holds for the call's duration, and the cancellation granularity — with no
   core cancellation, that is "before the call starts" at best.
3. Keep the handle rules above: an async wrapper over a document may run read
   calls in parallel but must not let `close` or a mutable call overlap them.
4. Release the language's global lock (GIL, GVL) for the native call where the
   language has one.

### Parallel extraction

- **One shared document, many threads** — the cheapest way to use many cores
  once the document is warm: the xref and caches are built once and shared.
  Expect the first pass to be partly serialized by the cold-load lock.
- **N documents, one per worker** — each worker opens its own handle (from the
  same path or bytes) and its loads do not contend with the others'. This costs
  N parses and N sets of caches (the font cache is shared). It is the only
  option in bindings that do not guard a shared handle, and the right one when
  each worker's pages are disjoint and cold.
- Never share an editor or builder across workers.

### Testing requirements

Each binding with a concurrent-read story carries a concurrent-reads parity
test: N threads (goroutines, tasks, workers) over **one** handle read every page
of `tests/fixtures/concurrency_hazards.pdf` and must match a serial read page by
page. Rust, Python, Go, Java, C# and Node have one today. A binding that adds an
async surface also tests that the surface leaves its event loop / UI thread /
GIL free while a native call runs. A binding that guards `close` tests that
closing during in-flight reads neither crashes nor returns a result from a freed
handle.
