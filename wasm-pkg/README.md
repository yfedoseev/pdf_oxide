# pdf_oxide for WebAssembly

The pdf_oxide Rust core compiled to WebAssembly: text, Markdown, HTML and image extraction, search, forms, PDF creation and editing in Node.js, browsers, Deno, Bun and edge runtimes, with no native binaries. MIT / Apache-2.0 licensed.

Need native speed in Node.js? [pdf-oxide](https://www.npmjs.com/package/pdf-oxide) is a native N-API addon over the same core, with a similar but not identical API: it exports `PdfDocument` and opens with static factories such as `PdfDocument.open(path)`, where this package exports `WasmPdfDocument` and opens bytes with `new WasmPdfDocument(bytes)`. Code written for one does not run against the other by changing the import; see [its README](https://github.com/yfedoseev/pdf_oxide/blob/main/js/README.md).

[![npm](https://img.shields.io/npm/v/pdf-oxide-wasm)](https://www.npmjs.com/package/pdf-oxide-wasm)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses)

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Performance, supported platforms, features and the licence are described there.

## Install

```bash
npm install pdf-oxide-wasm
```

Works without modification in:

- **Node.js** 18+ (CommonJS and ESM)
- **Browsers** — Chrome, Firefox, Safari, Edge
- **Cloudflare Workers** — runs in V8 isolates with WASM support
- **Deno** — native WASM support
- **Bun** — native WASM support

No native binaries, no system dependencies, no build step.

## Quick start

With `import { WasmPdf, WasmPdfDocument } from "pdf-oxide-wasm";` (or `require`), create a PDF and read it back:

<!-- quickstart: examples/wasm_node/extract_text.mjs -->
```javascript
const pdf = WasmPdf.fromText(
  "Hello from PDF Oxide WASM!\nThis PDF was created entirely in WebAssembly.",
  "WASM Demo",
  "pdf_oxide"
);
console.log(`Created PDF: ${pdf.size} bytes`);

const roundtripDoc = new WasmPdfDocument(pdf.toBytes());
const rtVersion = roundtripDoc.version();
console.log(`PDF version: ${rtVersion.major}.${rtVersion.minor}`);
console.log(`Pages: ${roundtripDoc.pageCount()}`);
console.log(`Extracted text: "${roundtripDoc.extractText(0).trim()}"`);
console.log(`Markdown:\n${roundtripDoc.toMarkdown(0)}`);
roundtripDoc.free();
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with JavaScript casing; the TypeScript declarations shipped in the package list every call. The tour below shows the main ones.

## API tour

### Open and extract text

```javascript
const { WasmPdfDocument } = require("pdf-oxide-wasm");
const fs = require("fs");

const bytes = new Uint8Array(fs.readFileSync("document.pdf"));
const doc = new WasmPdfDocument(bytes);

console.log(`Pages: ${doc.pageCount()}`);
console.log(doc.extractText(0));        // plain text
console.log(doc.toMarkdown(0));         // markdown
console.log(doc.toHtml(0));             // HTML

doc.free();
```

ESM / TypeScript:

```typescript
import { WasmPdfDocument } from "pdf-oxide-wasm";
import { readFile } from "fs/promises";

const bytes = new Uint8Array(await readFile("document.pdf"));
const doc = new WasmPdfDocument(bytes);

const text = doc.extractAllText();
const markdown = doc.toMarkdownAll();

doc.free();
```

### Search

```javascript
const results = doc.search("quarterly revenue", true); // case-insensitive
// Returns: [{ page, text, bbox, start_index, end_index, span_boxes, bbox_from_glyphs }]
```

### Form fields

```javascript
const fields = doc.getFormFields();
// [{ name, field_type, value, tooltip, bounds, is_readonly, is_required }]

doc.setFormFieldValue("name", "Jane Doe");
doc.setFormFieldValue("agree_terms", true);

const filledPdf = doc.saveToBytes();
```

### Create a PDF from Markdown

```javascript
import { WasmPdf } from "pdf-oxide-wasm";

const pdf = WasmPdf.fromMarkdown("# Invoice\n\nTotal: $42.00", "Invoice", "Acme Corp");
const bytes = pdf.toBytes();
```

### Encrypt a PDF (AES-256)

```javascript
const encrypted = doc.saveEncryptedToBytes(
  "user-password",
  "owner-password",
  true,  // allow print
  false, // deny copy
);
```

### Render and extract images

```javascript
const images = doc.extractImages(0);
const pngBytes = doc.extractImageBytes(0);
```

### Edit metadata, pages, and content

```javascript
doc.setTitle("Quarterly Report");
doc.setAuthor("Example Author");
doc.setPageRotation(0, 90);
doc.cropMargins(36, 36, 36, 36);
doc.eraseRegion(0, 50, 50, 200, 100); // a white cover: the text under it stays in the file
doc.flattenAllAnnotations();

const editedBytes = doc.saveToBytes();
```

`eraseRegion` is a whiteout, not redaction: the covered text stays in the saved
file and saving warns that it does. To remove content, queue redactions and
call `applyRedactionsDestructive`.

## Concurrency and async

The WebAssembly module runs on the thread that calls it, and every call is synchronous: it blocks that thread (in a browser, the main thread and so the page; in Node.js, the event loop) until it returns. There is no async API and nothing to cancel. A module instance has its own memory, so a document lives in the instance that opened it and cannot be handed to another thread.

To keep the main thread or event loop free, load the module in a Web Worker (browsers) or a `worker_threads` worker (Node.js), pass the PDF bytes to it, and open and read the document there; several workers read several documents in parallel. Call `free()` on a document when you are done with it. See [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency).

## Examples

<!-- examples:begin -->
- [`examples/wasm_node/extract_text.mjs`](../examples/wasm_node/extract_text.mjs) — create, open, extract-text, convert
<!-- examples:end -->

## Platform notes

### Documentation

- **[Full Documentation](https://pdf.oxide.fyi)** — Complete documentation site
- **[WASM Getting Started](https://github.com/yfedoseev/pdf_oxide/blob/main/docs/getting-started-wasm.md)** — Step-by-step WASM guide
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
