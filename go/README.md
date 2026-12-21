# pdf_oxide for Go

Go bindings for the pdf_oxide Rust core, through CGo **or** a pure-Go [purego](https://github.com/ebitengine/purego) backend (`CGO_ENABLED=0`): text, Markdown, HTML and image extraction, search, forms, PDF creation and editing. MIT / Apache-2.0 licensed.

[![Go Reference](https://pkg.go.dev/badge/github.com/yfedoseev/pdf_oxide/go.svg)](https://pkg.go.dev/github.com/yfedoseev/pdf_oxide/go)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses)

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Performance, supported platforms, features and the licence are described there.

## Install

```bash
go get github.com/yfedoseev/pdf_oxide/go
```

### Option A — CGo (default, maximum API coverage)

```bash
go get github.com/yfedoseev/pdf_oxide/go

# One-time per machine: download the native FFI staticlib.
# Use @latest for the newest release; or pin to a specific version:
go run github.com/yfedoseev/pdf_oxide/go/cmd/install@latest
# go run github.com/yfedoseev/pdf_oxide/go/cmd/install@v0.3.80

# The installer prints the exact CGO_* lines for the version it fetched;
# copy those. For this release on Linux they are:
export CGO_CFLAGS="-I$HOME/.cache/pdf_oxide/v0.3.80/include"
export CGO_LDFLAGS="$HOME/.cache/pdf_oxide/v0.3.80/lib/linux_amd64/libpdf_oxide.a \
  -lm -lpthread -ldl -lrt -lgcc_s -lutil -lc -Wl,-z,noexecstack"
```

The default install directory follows `os.UserCacheDir()`:
`~/.cache/pdf_oxide/` on Linux, `~/Library/Caches/pdf_oxide/` on macOS,
`%LocalAppData%\pdf_oxide\` on Windows. Override with `-dir`.

### Option B — purego (CGO_ENABLED=0, pure-Go toolchain)

If you can't use CGo (cross-compiling, Alpine/musl, plain `go build`
without a C compiler), use the purego backend. It `dlopen`s the shared
library at runtime — no build-time C linkage.

```bash
go get github.com/yfedoseev/pdf_oxide/go

# Download the shared library instead of the staticlib:
go run github.com/yfedoseev/pdf_oxide/go/cmd/install@latest -shared

# The installer prints the exact lines; for this release on Linux:
export CGO_ENABLED=0
export PDF_OXIDE_LIB_PATH=$HOME/.cache/pdf_oxide/v0.3.80/lib/linux_amd64/libpdf_oxide.so
```

The purego backend loads `PDF_OXIDE_LIB_PATH` (the file) when set, else the library in `PDF_OXIDE_LIB_DIR`, else the installer's cache, else the system search path; see [`docs/ENVIRONMENT_VARIABLES.md`](../docs/ENVIRONMENT_VARIABLES.md).

#### purego backend

The purego backend is a documented subset of the CGo API, not a stub layer. It covers:

- reading: open (path, bytes, password), text/Markdown/HTML/plain-text extraction per page and for all pages, auto and structured extraction, classification, structured warnings, fonts, annotations, page elements, search, page dimensions and rotation, document info, viewer settings, open action, split-by-bookmarks planning, page header/footer erasing;
- creating: `FromMarkdown`, `FromHtml`, `FromText`, `PdfCreator.Save`;
- editing: `OpenEditor`, `OpenEditorFromBytes`, save, redaction, sanitize, FDF/XFDF import;
- signatures: certificates, `SignPdfBytes`, `SignPdfBytesPAdES`, document `Sign` (signed bytes via `SourceBytes`) and `VerifyAllSignatures`, signature list, PAdES level, DSS, document timestamp;
- logging, crypto policy, OCR model provisioning.

Everything else — the rest of the editor, `DocumentBuilder`, barcodes, TSA, rendering, OCR, table/word/line extraction — is CGo-only. A call to a method the purego backend does not have fails at compile time under `CGO_ENABLED=0`, never at run time.

> **Why `go run ...install`?** The native Rust library is fetched from
> GitHub Release assets on demand instead of being committed to git. See `go/lib/README.md` for details
> including the `//go:generate` and `-tags pdf_oxide_dev` flows.

## Quick start

<!-- quickstart: examples/go/01-extract-text/main.go -->
```go
// Extract text from every page of a PDF and print it.
// Run: go run main.go document.pdf

package main

import (
	"fmt"
	"log"
	"os"

	"github.com/yfedoseev/pdf_oxide/go"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "Usage: go run main.go <file.pdf>")
		os.Exit(1)
	}

	path := os.Args[1]
	doc, err := pdfoxide.Open(path)
	if err != nil {
		log.Fatalf("Failed to open %s: %v", path, err)
	}
	defer doc.Close()

	pages, _ := doc.PageCount()
	fmt.Printf("Opened: %s\n", path)
	fmt.Printf("Pages: %d\n\n", pages)

	for i := 0; i < pages; i++ {
		text, err := doc.ExtractText(i)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error on page %d: %v\n", i+1, err)
			continue
		}
		fmt.Printf("--- Page %d ---\n", i+1)
		fmt.Printf("%s\n\n", text)
	}
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Go casing; [pkg.go.dev](https://pkg.go.dev/github.com/yfedoseev/pdf_oxide/go) lists every call. The tour below shows the main ones.

## API tour

### Open a document

```go
doc, err := pdfoxide.Open("report.pdf")
if err != nil {
    log.Fatal(err)
}
defer doc.Close()

count, _ := doc.PageCount()
major, minor, _ := doc.Version()
fmt.Printf("%d pages, PDF %d.%d\n", count, major, minor)

// Or open from bytes / with a password
doc, _ = pdfoxide.OpenFromBytes(pdfBytes)
doc, _ = pdfoxide.OpenWithPassword("encrypted.pdf", "secret")
```

### Text extraction

```go
text, _    := doc.ExtractText(0)
markdown, _ := doc.ToMarkdown(0)
html, _    := doc.ToHtml(0)
plain, _   := doc.ToPlainText(0)

allText, _     := doc.ExtractAllText()
allMarkdown, _ := doc.ToMarkdownAll()
```

### Structured text

```go
words, _ := doc.ExtractWords(0)
for _, w := range words {
    fmt.Printf("%q @ (%.1f, %.1f)\n", w.Text, w.X, w.Y)
}

lines, _ := doc.ExtractTextLines(0)
chars, _ := doc.ExtractChars(0)

tables, _ := doc.ExtractTables(0)
for _, t := range tables {
    fmt.Printf("%dx%d table\n", t.RowCount, t.ColCount)
}

// Text inside a rectangle
region, _ := doc.ExtractTextInRect(0, 100, 100, 400, 200)
```

### Search

```go
hits, _ := doc.SearchAll("invoice", false)
for _, h := range hits {
    fmt.Printf("page %d: %s\n", h.Page, h.Text)
}

// Single-page search
pageHits, _ := doc.SearchPage(0, "total", false)
```

### Fonts, images, annotations, elements

```go
fonts, _ := doc.Fonts(0)
for _, f := range fonts {
    fmt.Println(f.Name, f.IsEmbedded)
}

images, _ := doc.Images(0)
for _, img := range images {
    fmt.Printf("%dx%d %s (%d bytes)\n", img.Width, img.Height, img.Format, len(img.Data))
}

anns, _ := doc.Annotations(0)
for _, a := range anns {
    fmt.Printf("%s by %s: %s\n", a.Subtype, a.Author, a.Content)
}

elements, _ := doc.PageElements(0)
```

### Form fields

```go
fields, _ := doc.FormFields()
for _, f := range fields {
    fmt.Printf("%s = %s\n", f.Name, f.Value)
}

// Editing form fields requires a DocumentEditor
editor, _ := pdfoxide.OpenEditor("form.pdf")
defer editor.Close()

editor.SetFormFieldValue("employee_name", "Jane Doe")
editor.Save("filled.pdf")
```

### Document editing

```go
editor, err := pdfoxide.OpenEditor("input.pdf")
if err != nil {
    log.Fatal(err)
}
defer editor.Close()

// Apply several metadata fields in one call
_ = editor.ApplyMetadata(pdfoxide.Metadata{
    Title:  "Quarterly Report",
    Author: "Example Author",
})

// Page operations
_ = editor.SetPageRotation(0, 90)
_ = editor.MovePage(2, 0)
_ = editor.DeletePage(5)
_ = editor.CropMargins(36, 36, 36, 36)
_ = editor.FlattenAllAnnotations()

// Save (or save encrypted)
_ = editor.Save("output.pdf")
_ = editor.SaveEncrypted("secure.pdf", "user-pw", "owner-pw")
```

### Creating PDFs

```go
// From Markdown, HTML, plain text, or images
md, _ := pdfoxide.FromMarkdown("# Title\n\nHello, world.")
defer md.Close()
md.Save("from-md.pdf")

html, _ := pdfoxide.FromHtml("<h1>Title</h1>")
html.Save("from-html.pdf")

txt, _ := pdfoxide.FromText("Hello, world.")
txt.Save("from-txt.pdf")

img, _ := pdfoxide.FromImage("photo.jpg")
img.Save("from-img.pdf")

// Merge several PDFs
merged, _ := pdfoxide.Merge([]string{"a.pdf", "b.pdf", "c.pdf"})
```

### Page rendering

```go
// Render page 0 to PNG (format: 0 = PNG, 1 = JPEG)
img, _ := doc.RenderPage(0, 0)
defer img.Close()
img.SaveToFile("page0.png")

zoomed, _ := doc.RenderPageZoom(0, 2.0, 0)
thumb, _  := doc.RenderThumbnail(0, 200, 0)
```

### Error handling

All operations return errors explicitly. Sentinel errors are exposed as package-level variables — use `errors.Is` to check for specific conditions:

```go
text, err := doc.ExtractText(0)
if err != nil {
    switch {
    case errors.Is(err, pdfoxide.ErrDocumentClosed):
        log.Print("document is closed")
    case errors.Is(err, pdfoxide.ErrInvalidPageIndex):
        log.Print("invalid page index")
    case errors.Is(err, pdfoxide.ErrExtractionFailed):
        log.Print("extraction failed")
    default:
        log.Printf("unexpected error: %v", err)
    }
}
```

Available sentinels: `ErrInvalidPath`, `ErrDocumentNotFound`, `ErrInvalidFormat`, `ErrExtractionFailed`, `ErrParseError`, `ErrInvalidPageIndex`, `ErrSearchFailed`, `ErrInternal`, `ErrDocumentClosed`, `ErrEditorClosed`, `ErrCreatorClosed`, `ErrIndexOutOfBounds`, `ErrEmptyContent`.

## Concurrency and async

Read operations on a `PdfDocument` are protected by an internal `sync.RWMutex`, so multiple goroutines can read concurrently. Writes on a `DocumentEditor` are serialized.

```go
var wg sync.WaitGroup
pageCount, _ := doc.PageCount()

for i := 0; i < pageCount; i++ {
    wg.Add(1)
    go func(page int) {
        defer wg.Done()
        text, _ := doc.ExtractText(page)
        _ = text
    }(i)
}
wg.Wait()
```

Every call into the native library blocks the calling goroutine's OS thread until it returns. Long calls (rendering, OCR, whole-document extraction) cannot be cancelled with a `context.Context`; run them in their own goroutine and stop waiting on the result if you need a deadline. A document or editor you forget to `Close` is closed by the garbage collector as a backstop, but that happens at an unpredictable time, so close what you open.

## Examples

<!-- examples:begin -->
- [`examples/go/01-extract-text`](../examples/go/01-extract-text) — open, extract-text
- [`examples/go/02-convert-formats`](../examples/go/02-convert-formats) — convert
- [`examples/go/03-create-pdf`](../examples/go/03-create-pdf) — create
- [`examples/go/04-search-text`](../examples/go/04-search-text) — search
- [`examples/go/05-extract-structured`](../examples/go/05-extract-structured) — extract-words, structured
- [`examples/go/06-edit-document`](../examples/go/06-edit-document) — edit-redact, metadata
- [`examples/go/07-forms-annotations`](../examples/go/07-forms-annotations) — forms, annotations
- [`examples/go/09-new-features/encrypted_bytes`](../examples/go/09-new-features/encrypted_bytes) — open
- [`examples/go/09-new-features/pkcs12_signing`](../examples/go/09-new-features/pkcs12_signing) — sign-verify
- [`examples/go/09-new-features/compliance_validation`](../examples/go/09-new-features/compliance_validation) — validate
- [`examples/go/09-new-features/page_extraction`](../examples/go/09-new-features/page_extraction) — merge-split
<!-- examples:end -->

## Platform notes

See `go/lib/README.md` for the `//go:generate` and `-tags pdf_oxide_dev` flows used when building from a checkout.

### Documentation

- **[Full Documentation](https://pdf.oxide.fyi)** — Complete documentation site
- **[Go API Reference](https://pkg.go.dev/github.com/yfedoseev/pdf_oxide/go)** — Full Go API on pkg.go.dev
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
