# pdf_oxide for Node.js

Node.js bindings for the pdf_oxide Rust core, through a native N-API addon, with TypeScript types: text, Markdown, HTML and image extraction, search, forms, PDF creation and editing. MIT / Apache-2.0 licensed.

Need to run in browsers, Deno, Bun, or Cloudflare Workers? Use the [WASM build](../wasm-pkg/README.md) instead — no native binaries, and a similar but not identical API (`WasmPdfDocument`).

[![npm](https://img.shields.io/npm/v/pdf-oxide)](https://www.npmjs.com/package/pdf-oxide)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses)

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Performance, supported platforms, features and the licence are described there.

## Install

```bash
npm install pdf-oxide
```

Pre-built native addons for:

| Platform | x64 | ARM64 |
|---|---|---|
| Linux (glibc) | Yes | Yes |
| macOS         | Yes | Yes (Apple Silicon) |
| Windows       | Yes | No |

Alpine and other musl-based Linux, and Windows on ARM64, are not supported
yet: the package installs there but fails to load. Build the addon from
source, or use [`pdf-oxide-wasm`](https://www.npmjs.com/package/pdf-oxide-wasm).

Requires Node.js 22.12 or newer (the package is ES-module only). No system dependencies. No Rust toolchain required.

## Quick start

<!-- quickstart: examples/javascript/01-extract-text/index.js -->
```javascript
// Extract text from every page of a PDF and print it.
// Run: node index.js document.pdf

import { PdfDocument } from "pdf-oxide";

const path = process.argv[2];
if (!path) {
  console.error("Usage: node index.js <file.pdf>");
  process.exit(1);
}

const doc = PdfDocument.open(path);
const pages = doc.pageCount();
console.log(`Opened: ${path}`);
console.log(`Pages: ${pages}\n`);

for (let i = 0; i < pages; i++) {
  const text = doc.extractText(i);
  console.log(`--- Page ${i + 1} ---`);
  console.log(`${text}\n`);
}

doc.close();
process.exit(0);
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with JavaScript casing; the TypeScript declarations shipped in the package list every call. The tour below shows the main ones.

## API tour

### Open a document

```javascript
import { PdfDocument } from "pdf-oxide";

const doc = PdfDocument.open("report.pdf");
console.log(`Pages: ${doc.getPageCount()}`);

const { major, minor } = doc.getVersion();
console.log(`PDF version: ${major}.${minor}`);

doc.close();
```

Use `using` for automatic cleanup (Node.js 22+):

```javascript
{
  using doc = PdfDocument.open("report.pdf");
  const text = doc.extractText(0);
} // doc.close() called automatically
```

### Text extraction

```javascript
const text = doc.extractText(0);            // single page
const markdown = doc.toMarkdown(0);         // single page → Markdown
const html = doc.toHtml(0);                 // single page → HTML
const plain = doc.toPlainText(0);           // single page → plain text

const allMarkdown = doc.toMarkdownAll();    // entire document
const allHtml = doc.toHtmlAll();
```

### Iterate all pages

```javascript
const doc = PdfDocument.open("document.pdf");
const pageCount = doc.getPageCount();

const pages = [];
for (let i = 0; i < pageCount; i++) {
  pages.push(doc.extractText(i));
}

doc.close();
```

### Error handling

All methods throw on failure. Catch with try/catch:

```javascript
try {
  const text = doc.extractText(0);
} catch (err) {
  console.error("Extraction failed:", err.message);
} finally {
  doc.close();
}
```

## OCR & Auto Mode

OCR ships in the prebuilt `pdf-oxide` native addon — no
`--build-from-source` and no native runtime required: the built-in engine
reads pages on its own, and an installed `onnxruntime-node` (pointed at with
`ORT_DYLIB_PATH`) is used instead when present, several times faster.
Provision the models, then let `pdf_oxide` route per page (native text where present,
OCR where the page is image-only, graceful fallback when OCR is
unavailable):

```js
const px = await import('pdf-oxide');
px.prefetchModels(['english']);                    // one-off provisioning

const doc = px.PdfDocument.open('scanned-or-mixed.pdf');
console.log(doc.extractTextAuto(0));               // recommended
```

For manual OCR engine setup, `doc.classifyPage(0)` routing,
custom configs, the WebAssembly (`wasm-ocr`) build, and full
per-binding recipes:
**[OCR Guide](https://github.com/yfedoseev/pdf_oxide/blob/main/docs/OCR_GUIDE.md)**.

## Concurrency and async

Every `PdfDocument` call runs the native code on the calling thread and blocks it (and so the event loop) until it returns; the addon has no async work items. The `*Async` render methods (`renderPageFitAsync`, `renderPageWithOptionsAsync`, `renderToPixmapAsync`) return promises and serialise calls on one document, but still run on the calling thread.

To keep the event loop free, run the work on `worker_threads`: `WorkerPool` (`js/src/workers/`) runs tasks on a pool of workers, each opening the document from its path, with a per-task timeout. A started native call cannot be cancelled. One document per worker is always safe; never share an editor or a builder across workers. See [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency).

## Examples

<!-- examples:begin -->
- [`examples/javascript/01-extract-text`](../examples/javascript/01-extract-text) — open, extract-text
- [`examples/javascript/02-convert-formats`](../examples/javascript/02-convert-formats) — convert
- [`examples/javascript/03-create-pdf`](../examples/javascript/03-create-pdf) — create
- [`examples/javascript/04-search-text`](../examples/javascript/04-search-text) — search
- [`examples/javascript/05-extract-structured`](../examples/javascript/05-extract-structured) — extract-words, structured
- [`examples/javascript/06-edit-document`](../examples/javascript/06-edit-document) — edit-redact, metadata
- [`examples/javascript/07-forms-annotations`](../examples/javascript/07-forms-annotations) — forms, annotations
- [`examples/javascript/09-new-features/encrypted_bytes`](../examples/javascript/09-new-features/encrypted_bytes) — open
- [`examples/javascript/09-new-features/pkcs12_signing`](../examples/javascript/09-new-features/pkcs12_signing) — sign-verify
- [`examples/javascript/09-new-features/compliance_validation`](../examples/javascript/09-new-features/compliance_validation) — validate
- [`examples/javascript/09-new-features/page_extraction`](../examples/javascript/09-new-features/page_extraction) — merge-split
<!-- examples:end -->

## Platform notes

The package ships a prebuilt addon per platform, so there is nothing to locate at run time; `NODE_ENV=development` or `NAPI_DEV` lets a source checkout fall back to a locally built addon (`build/Release`).

### Documentation

- **[Full Documentation](https://pdf.oxide.fyi)** — Complete documentation site
- **[JavaScript Getting Started](https://pdf.oxide.fyi/docs/getting-started/javascript)** — Step-by-step Node.js guide
- **[Main Repository](https://github.com/yfedoseev/pdf_oxide)** — Rust core, CLI, MCP server, all bindings
- **[Performance Benchmarks](https://pdf.oxide.fyi/docs/performance)** — Full benchmark methodology and results
- **[GitHub Issues](https://github.com/yfedoseev/pdf_oxide/issues)** — Bug reports and feature requests

## License

Dual-licensed under [MIT](https://github.com/yfedoseev/pdf_oxide/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/yfedoseev/pdf_oxide/blob/main/LICENSE-APACHE) at your option. Unlike AGPL-licensed alternatives, pdf_oxide can be used freely in any project — commercial or open-source — with no copyleft restrictions.

## Citation

```bibtex
@software{pdf_oxide,
  title = {PDF Oxide: Fast PDF Toolkit for Rust, Python, Go, JavaScript, and C#},
  author = {Yury Fedoseev},
  year = {2025},
  url = {https://github.com/yfedoseev/pdf_oxide}
}
```
