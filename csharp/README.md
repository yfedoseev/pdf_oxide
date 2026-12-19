# pdf_oxide for .NET (C#)

C# / .NET bindings for the pdf_oxide Rust core, through P/Invoke over its C ABI: text, Markdown, HTML and image extraction, search, forms, PDF creation and editing. MIT / Apache-2.0 licensed.

[![NuGet](https://img.shields.io/nuget/v/PdfOxide)](https://www.nuget.org/packages/PdfOxide)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses)

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Performance, supported platforms, features and the licence are described there.

## Install

```bash
dotnet add package PdfOxide
```

Pre-built native libraries for:

| Platform | x64 | ARM64 |
|---|---|---|
| Windows | Yes | Yes |
| macOS   | Yes | Yes (Apple Silicon) |
| Linux   | Yes | Yes |

The package targets .NET 10, the current long-term-support release (.NET 8 left support on 2026-11-10); .NET Framework, .NET Standard and older .NET versions are not supported. No system dependencies, no Rust toolchain required.

## Quick start

<!-- quickstart: examples/csharp/01-extract-text/Program.cs -->
```csharp
// Extract text from every page of a PDF and print it.
// Run: dotnet run -- document.pdf

using PdfOxide.Core;

if (args.Length < 1)
{
    Console.Error.WriteLine("Usage: dotnet run -- <file.pdf>");
    return 1;
}

var path = args[0];
using var doc = PdfDocument.Open(path);

Console.WriteLine($"Opened: {path}");
Console.WriteLine($"Pages: {doc.PageCount}\n");

for (int i = 0; i < doc.PageCount; i++)
{
    var text = doc.ExtractText(i);
    Console.WriteLine($"--- Page {i + 1} ---");
    Console.WriteLine($"{text}\n");
}

return 0;
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with .NET casing; the XML documentation shipped in the package lists every member. The tour below shows the main ones.

## API tour

### Open a document

```csharp
using PdfOxide.Core;

using var doc = PdfDocument.Open("report.pdf");
Console.WriteLine($"Pages: {doc.PageCount}");
Console.WriteLine($"PDF version: {doc.Version.Major}.{doc.Version.Minor}");

// From a stream
using var stream = File.OpenRead("report.pdf");
using var docFromStream = PdfDocument.Open(stream);

// Encrypted PDFs
using var encrypted = PdfDocument.OpenWithPassword("secure.pdf", "user-password");
```

### Text extraction

```csharp
using var doc = PdfDocument.Open("document.pdf");

string text = doc.ExtractText(0);          // single page
string allText = doc.ExtractAllText();     // entire document

string markdown = doc.ToMarkdown(0);
string allMarkdown = doc.ToMarkdownAll();

string html = doc.ToHtml(0);
string allHtml = doc.ToHtmlAll();
```

### Structured text

```csharp
var words = doc.ExtractWords(0);
foreach (var (text, x, y, w, h) in words)
{
    Console.WriteLine($"\"{text}\" at ({x:F1}, {y:F1})");
}

// Text inside a rectangle
string regionText = doc.ExtractTextInRect(0, x: 50, y: 700, width: 200, height: 50);

// Tables
var tables = doc.ExtractTables(0);
foreach (var (rows, cols) in tables)
{
    Console.WriteLine($"{rows}x{cols} table");
}
```

### Search

```csharp
var results = doc.SearchAll("quarterly revenue");
foreach (var (page, text, x, y, w, h) in results)
{
    Console.WriteLine($"Page {page}: \"{text}\" at ({x}, {y})");
}

// Single-page case-sensitive search
var pageResults = doc.SearchPage(0, "exact phrase", caseSensitive: true);
```

### Image extraction

```csharp
using PdfOxide.Core;

using var doc = PdfDocument.Open("document.pdf");
var images = doc.ExtractImages(0);
foreach (var img in images)
{
    Console.WriteLine($"{img.Width}x{img.Height} {img.Format} ({img.Colorspace}, {img.BitsPerComponent} bpc, {img.Data.Length} bytes)");
}
```

### Form fields

```csharp
using PdfOxide.Core;

// Read form fields from an existing PDF
using var doc = PdfDocument.Open("form.pdf");
foreach (var f in doc.GetFormFields())
{
    Console.WriteLine($"{f.Name} ({f.FieldType}) = \"{f.Value}\"");
}

// Fill and flatten form fields via DocumentEditor
using var editor = DocumentEditor.Open("form.pdf");
editor.SetFormFieldValue("employee.name", "Jane Doe");
editor.SetFormFieldValue("employee.email", "jane@example.com");
editor.FlattenForms();
editor.Save("filled-form.pdf");
```

### Document editing — metadata

```csharp
using PdfOxide.Core;

using var editor = DocumentEditor.Open("document.pdf");

// Read metadata
Console.WriteLine($"Title: {editor.Title}");
Console.WriteLine($"Author: {editor.Author}");
Console.WriteLine($"Pages: {editor.PageCount}");

// Update metadata (properties are get/set)
editor.Title = "Quarterly Report";
editor.Author = "Example Author";
editor.Subject = "Q1 2026 Results";

// Save (or save async)
editor.Save("edited.pdf");
// await editor.SaveAsync("edited.pdf");
```

> **Note:** the .NET binding currently exposes document open/read/convert/create, image extraction, form field read/fill/flatten, and metadata editing. Page operations, annotations, rendering, and signatures are available through the Rust core and other language bindings; equivalent .NET surface will be added in a future release — track progress at [issues](https://github.com/yfedoseev/pdf_oxide/issues).

### Creating PDFs

```csharp
using PdfOxide.Core;

// From Markdown, HTML, or plain text
using (var pdf = Pdf.FromMarkdown("# Invoice\n\nTotal: **$42.00**"))
{
    pdf.Save("invoice.pdf");
}

using (var pdf = Pdf.FromHtml("<h1>Report</h1><p>Generated 2026-04-09</p>"))
{
    byte[] bytes = pdf.SaveToBytes();
    File.WriteAllBytes("report.pdf", bytes);
}

// Save to a stream
using (var pdf = Pdf.FromMarkdown("# Stream Example"))
using (var file = File.Create("output.pdf"))
{
    pdf.SaveToStream(file);
}
```

### Page rendering

```csharp
using var doc = PdfDocument.Open("document.pdf");

// Render to PNG
byte[] png = doc.RenderPage(0);
File.WriteAllBytes("page0.png", png);

// Render with zoom
byte[] zoomed = doc.RenderPageZoom(0, zoom: 2.0f);

// Render as JPEG
byte[] jpeg = doc.RenderPage(0, RenderImageFormat.Jpeg);

// Thumbnail
byte[] thumb = doc.RenderThumbnail(0);
```

## OCR & Auto Mode

OCR ships in the prebuilt `PdfOxide` NuGet package — no
`--build-from-source` and no native runtime required (an ONNX Runtime
library named by `ORT_DYLIB_PATH` is used when present, several times
faster). Supply the models, then let `pdf_oxide` route per page (native text where present, OCR where the page is image-only,
graceful fallback when OCR is unavailable):

```csharp
using PdfOxide.Core;

OcrEngine.PrefetchModels("english");                   // one-off provisioning

using var doc = PdfDocument.Open("scanned-or-mixed.pdf");
string text = doc.ExtractTextAuto(0);                  // recommended
```

For manual `OcrEngine` usage (`Load(...)` + `ExtractText(doc, page)`),
page-type classification (`doc.ClassifyPage(0)`), config knobs, model
selection, and model provisioning:
**[OCR Guide](https://github.com/yfedoseev/pdf_oxide/blob/main/docs/OCR_GUIDE.md)**.

## Concurrency and async

Every synchronous call blocks the calling thread until the native call returns. A `PdfDocument` may be read from several threads at once; dispose it only after every call on it has returned. Never share a `DocumentEditor` or a builder across threads. See [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency).

### Async

```csharp
using var doc = PdfDocument.Open("document.pdf");
string text = await doc.ExtractTextAsync(0);
string markdown = await doc.ToMarkdownAllAsync(cancellationToken);

// One page at a time; the token is checked before every page.
await foreach (var page in doc.ExtractTextPagesAsync(cancellationToken))
    Console.WriteLine(page);

using var pdf = Pdf.FromMarkdown("# Async");
await pdf.SaveAsync("output.pdf");
```

Every `*Async` method offloads a blocking native call to a thread-pool thread
for the whole call; it never runs on the caller's thread. The library has no
cancellation of its own: a token is checked before each native call starts
(before every page in the `*PagesAsync` streams and `SearchAllAsync`), and a
call that has started runs to completion. A page stream takes the document lock
for one page at a time, so disposing the document mid-stream ends the stream
with `ObjectDisposedException`. Library awaits use `ConfigureAwait(false)`.

`doc.Pages` is a lazy `IReadOnlyList<Page>`: LINQ over it
(`doc.Pages.Where(p => ...).Take(2)`) makes only the pages it reaches.
`PdfDocument.Open(ReadOnlyMemory<byte>)` opens a buffer without a managed copy,
and `Pdf.SaveTo(IBufferWriter<byte>)` / `DocumentEditor.SaveTo(...)` write the
saved bytes straight from the library's buffer.

## Examples

<!-- examples:begin -->
- [`examples/csharp/01-extract-text`](../examples/csharp/01-extract-text) — open, extract-text
- [`examples/csharp/02-convert-formats`](../examples/csharp/02-convert-formats) — convert
- [`examples/csharp/03-create-pdf`](../examples/csharp/03-create-pdf) — create
- [`examples/csharp/04-search-text`](../examples/csharp/04-search-text) — search
- [`examples/csharp/05-extract-structured`](../examples/csharp/05-extract-structured) — extract-words, structured
- [`examples/csharp/06-edit-document`](../examples/csharp/06-edit-document) — edit-redact, metadata
- [`examples/csharp/07-forms-annotations`](../examples/csharp/07-forms-annotations) — forms
- [`examples/csharp/09-new-features/EncryptedBytes`](../examples/csharp/09-new-features/EncryptedBytes) — open
- [`examples/csharp/09-new-features/Pkcs12Signing`](../examples/csharp/09-new-features/Pkcs12Signing) — sign-verify
- [`examples/csharp/09-new-features/ComplianceValidation`](../examples/csharp/09-new-features/ComplianceValidation) — validate
- [`examples/csharp/09-new-features/PageExtraction`](../examples/csharp/09-new-features/PageExtraction) — merge-split
<!-- examples:end -->

## Platform notes

The package carries the native library for each supported runtime under `runtimes/<rid>/native/`. To load another build, set `PDF_OXIDE_LIB_PATH` (the file) or `PDF_OXIDE_LIB_DIR` (its directory); they are read before the package's copy and the system search path. See [`docs/ENVIRONMENT_VARIABLES.md`](../docs/ENVIRONMENT_VARIABLES.md).

### Documentation

- **[Full Documentation](https://pdf.oxide.fyi)** — Complete documentation site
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
