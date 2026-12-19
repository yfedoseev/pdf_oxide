# Architecture Overview

How `pdf_oxide` is organised. This page describes the module layout and the
main data flow; the authoritative detail is the module documentation in the
source and on [docs.rs](https://docs.rs/pdf_oxide).

The implementation follows ISO 32000-1 (`docs/spec/pdf.md`); the places it knowingly departs from the standard are listed, with the code and tests that pin each, in [`spec-deviations.md`](spec-deviations.md).

## Table of Contents

- [High-Level Architecture](#high-level-architecture)
- [Module Organization](#module-organization)
- [Data Flow](#data-flow)
- [Concurrency](#concurrency)
- [Extension Points](#extension-points)
- [References](#references)

## High-Level Architecture

```
┌───────────────────────────────────────────────────────────┐
│  Public API                                               │
│  api (Pdf, PdfBuilder), document (PdfDocument),           │
│  editor (DocumentEditor), writer (DocumentBuilder)        │
└───────────────────────┬───────────────────────────────────┘
                        │
┌───────────────────────┴───────────────────────────────────┐
│  Extraction                                               │
│  content, fonts, extractors, text, layout, structure      │
│  → spans / elements → pipeline (reading order,            │
│    text processing) → converters (Markdown, HTML, text)   │
└───────────────────────┬───────────────────────────────────┘
                        │
┌───────────────────────┴───────────────────────────────────┐
│  Parsing                                                  │
│  lexer, parser, object, xref, objstm, decoders,           │
│  encryption / crypto                                      │
└───────────────────────────────────────────────────────────┘
```

## Module Organization

Modules live under `src/`. Optional modules are noted with the Cargo feature
that enables them (see the `[features]` table in `Cargo.toml`).

### Parsing

| Module | Role |
|--------|------|
| `lexer`, `parser`, `object` | Tokenizing and parsing PDF objects |
| `xref`, `xref_reconstruction`, `objstm` | Cross-reference tables, recovery of damaged files, object streams |
| `document` | `PdfDocument`: opening a file and the page-level extraction and conversion entry points |
| `decoders` | Stream filters (Flate, LZW, ASCII85, ASCIIHex, RunLength, CCITT, DCT, JBIG2, JPX, Brotli, predictors) |
| `encryption`, `crypto` | Standard security handler and the pluggable cryptographic backend |
| `parser_config` | Parser configuration options |

### Extraction

| Module | Role |
|--------|------|
| `content` | Content stream parsing and graphics state |
| `fonts` | Font dictionaries, encodings, CMaps, glyph-to-Unicode mapping |
| `extractors` | Text, images, paths, forms, page labels and XMP metadata extraction |
| `text` | Script, bidirectional text, ligature and word-boundary handling |
| `layout` | Spans, text blocks, clustering and font statistics |
| `structure` | Logical structure (Tagged PDF) and table extraction |
| `pipeline` | Reading-order strategies, text post-processing and output converters |
| `converters` | Markdown, HTML and Office-format conversion |
| `outline`, `annotations`, `optional_content` | Bookmarks, annotations, layers |
| `ocr` | OCR (features `ocr` or `ocr-tract`) |
| `hybrid` | Orchestration between classical and ML-based analysis |

### Creation and editing

| Module | Role |
|--------|------|
| `api` | High-level `Pdf` and `PdfBuilder` |
| `writer` | Low-level PDF generation (`DocumentBuilder`, `PdfWriter`), annotations, form widgets |
| `html_css` | HTML and CSS to PDF |
| `editor` | `DocumentEditor` and the DOM-style page API |
| `redaction` | Redaction and sanitization |
| `fdf`, `xfa` | Form data export and XFA forms |

### Other

| Module | Role |
|--------|------|
| `compliance` | PDF/A validation and conversion, with PDF/UA and PDF/X support |
| `search` | Text search |
| `signatures` | Digital signatures (feature `signatures`) |
| `rendering`, `debug` | Page rendering and debug visualization (feature `rendering`) |
| `parallel`, `batch` | Parallel and batch processing |
| `ffi`, `python`, `wasm` | Bindings entry points |

The repository also contains `tests/` (integration tests), `benches/`
(benchmarks), `examples/` (usage examples), `fuzz/` (fuzz targets) and the
per-language binding directories (`python/`, `go/`, `java/`, and others).

## Data Flow

### Opening a document

```
PdfDocument::open
  → read the file, locate the cross-reference data
  → build the object index (objects are loaded on demand)
  → read the catalog and page tree
```

### Extracting text from a page

```
doc.extract_text(page)
  → resolve the page and its content streams
  → decode the streams (decoders)
  → interpret the content stream operators (content), mapping character
    codes to Unicode through the font (fonts)
  → build positioned spans (layout)
  → order the spans for reading (pipeline::reading_order)
  → return the text
```

### Converting to Markdown or HTML

```
doc.to_markdown(page, &options)
  → extract positioned spans, structure and tables
  → order the spans for reading
  → render with the Markdown or HTML output converter (pipeline::converters)
```

## Concurrency

A `PdfDocument` is `Send + Sync`: pages can be read from several threads at
once. Its shared state sits behind two kinds of lock, taken in one order.

**Lock order.** A document's `load_lock` is the outermost lock: it is taken
when an object is loaded from the file. Every other lock in the library (the
document's caches, its logs, counters and budgets, the font and CMap caches,
the warning sink) is held briefly and released before anything that may load
an object. The rule is:

> No object may be loaded while any other lock is held.

Breaking it lets one thread hold a cache lock and wait for `load_lock` while
another holds `load_lock` and waits for the same cache: a deadlock. A cache
that has to load objects to fill itself reads the cache, releases the lock,
does the work with no lock held, and locks again to store the result (two
threads may both do the work; the first to store wins). A lock that has to be
held across loads — the object-stream recovery sweep's, which serialises the
sweep — is taken inside `load_lock`, never before it.

Some locks are held while another is taken. The inner one is then always a
lock that is taken last: the warning sink, the shared CMap cache, the object
cache, a page-span cache, or a done flag; no path takes them the other way
round. A new nesting keeps to that, or two threads taking the same two locks
in opposite orders deadlock; a cache that keeps a running total beside its
entries keeps it in an atomic rather than under a second lock (the
form-stream cache's byte budget does).

**What is checked.** Debug builds check the rule for the locks taken through
`MutexExt::lock_or_recover` and `lock_or_reset` (`src/cache.rs`), which are
the document's caches and logs: their guard counts the locks each thread
holds, and taking `load_lock` with any held fails — it panics in the
library's own unit tests and aborts the process elsewhere, so a page worker's
`catch_unwind` cannot hide it. Release builds compile the count away. Not
counted: locks a condition variable waits on (the document-wide passes, the
read-ahead queue, fonts being built), taken with `cache::lock_for_wait`
because a wait has to release them; `OnceLock` initialisers; and the locks
other modules take with a plain `lock()` (the warning sink, the cache-budget
helper, the rasterizer, font and OCR state). The rule holds for them too;
it is upheld by review, not by the check.

**Re-entrancy.** `load_lock` is not re-entrant, and loading an object can
load another (a reference inside a stream's dictionary). A thread-local list
records the load locks this thread holds, keyed by the lock's address, and a
nested load on the same thread proceeds without waiting for itself. An
address is in the list only while its guard, which borrows the lock, is
alive, so the document cannot be dropped and its address reused while it is
listed.

**Poisoning.** A lock left poisoned by a thread that panicked while holding
it is reported once per call site with `log::warn!` and its poison cleared.
`lock_or_reset` empties a pure memoisation cache so nothing half-written is
read; `lock_or_recover` keeps state that cannot be rebuilt or that other state
depends on. `src/cache.rs` says which to use.

**Warnings.** Warnings raised inside free functions (the parser, the content
stream lexer, font decoding) go to a sink that is per thread, not per
document; `PdfDocument::structured_warnings` (and its draining form) moves
this thread's into the document's own list when called.
A pool that reads one document per thread sees each document's warnings; a
caller reading two documents in turn on one thread without draining sees the
first one's tail with the second.

## Extension Points

Both traits below are defined in `pipeline` and take `Send + Sync`
implementations.

- `pipeline::ReadingOrderStrategy` decides how spans are ordered for reading.
  Built-in strategies include `SimpleStrategy`, `GeometricStrategy`,
  `XYCutStrategy` and `StructureTreeStrategy` (which follows the structure
  tree of a Tagged PDF).
- `pipeline::converters::OutputConverter` turns ordered spans into an output
  format.

## References

- **PDF Specification**: ISO 32000-1:2008 (PDF 1.7) - `docs/spec/pdf.md`
- **API documentation**: https://docs.rs/pdf_oxide
- **GitHub Issues**: https://github.com/yfedoseev/pdf_oxide/issues
- **Discussions**: https://github.com/yfedoseev/pdf_oxide/discussions
