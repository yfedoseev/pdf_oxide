# pdf_oxide for Python

Python bindings for the pdf_oxide Rust core, built with PyO3: text, Markdown, HTML and image extraction, search, forms, PDF creation and editing. MIT / Apache-2.0 licensed.

[![PyPI](https://img.shields.io/pypi/v/pdf_oxide.svg)](https://pypi.org/project/pdf_oxide/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pdf-oxide)](https://pypi.org/project/pdf-oxide/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses)

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Performance, supported platforms, features and the licence are described there.

## Install

```bash
pip install pdf_oxide
```

Pre-built wheels for Linux (x86_64, aarch64, musl), macOS (x86_64, arm64), and Windows (x86_64). Python 3.11 through 3.15. No system dependencies, no Rust toolchain required.

## Quick start

<!-- quickstart: examples/python/01-extract-text/main.py -->
```python
# Extract text from every page of a PDF and print it.
# Run: python main.py document.pdf

import sys

from pdf_oxide import PdfDocument


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <file.pdf>", file=sys.stderr)
        sys.exit(1)

    path = sys.argv[1]
    doc = PdfDocument(path)

    print(f"Opened: {path}")
    print(f"Pages: {doc.page_count}\n")

    for i in range(doc.page_count):
        text = doc.extract_text(i)
        print(f"--- Page {i + 1} ---")
        print(f"{text}\n")


if __name__ == "__main__":
    main()
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Python casing; `help(pdf_oxide)` and the docstrings list every call. The tour below shows the main ones.

## API tour

### Open a document

```python
from pdf_oxide import PdfDocument

# Path can be str or pathlib.Path
doc = PdfDocument("report.pdf")
print(f"Pages: {len(doc)}")
print(f"PDF version: {doc.version()}")

# Context manager — closes automatically
with PdfDocument("report.pdf") as doc:
    for page in doc:
        print(page.text)

# From bytes or with a password
doc = PdfDocument.from_bytes(pdf_bytes)
doc = PdfDocument("encrypted.pdf", password="secret")
```

### Page objects

`PdfDocument` is a sequence of `Page` objects. Pages are cheap to create; all
extraction is lazy and computed only when the property or method is accessed.

```python
with PdfDocument("report.pdf") as doc:
    print(len(doc))                  # page count

    # Iterate all pages
    for page in doc:
        print(f"Page {page.index}: {page.width:.0f}×{page.height:.0f} pts")
        text   = page.text           # str
        chars  = page.chars          # list[TextChar]
        words  = page.words          # list[PyWord]
        lines  = page.lines          # list[TextLine]
        spans  = page.spans          # list[TextSpan]
        tables = page.tables         # list[Table]
        images = page.images         # list[dict]
        annots = page.annotations    # list[dict]
        paths  = page.paths          # list[dict]

        md   = page.markdown(detect_headings=True)
        html = page.html()
        txt  = page.plain_text()

        # Render to PNG/JPEG bytes
        png_bytes = page.render(dpi=150, format="png")

        # Search within this page
        hits = page.search("revenue", case_insensitive=True)

    # Index access (negative indices supported)
    first = doc[0]
    last  = doc[-1]
```

### Text extraction (document-level)

```python
text = doc.extract_text(0)            # single page
all_text = doc.to_plain_text_all()    # all pages joined

# Character-level
chars = doc.extract_chars(0)
for ch in chars:
    print(f"{ch.char} at ({ch.x:.1f}, {ch.y:.1f}) size={ch.font_size:.1f}")

# Word-level
words = doc.extract_words(0)
for w in words:
    print(f"{w.text} at {w.bbox}")

# Line-level
lines = doc.extract_text_lines(0)
for line in lines:
    print(f"Line: {line.text}")

# Override the adaptive word/line gap thresholds (in PDF points)
words = doc.extract_words(0, word_gap_threshold=2.5)
lines = doc.extract_text_lines(0, word_gap_threshold=2.5, line_gap_threshold=4.0)
```

### Format conversion (document-level)

```python
# Markdown with optional heading detection and form-field inclusion
md = doc.to_markdown(0, detect_headings=True)
md_all = doc.to_markdown_all()

# HTML with optional CSS layout preservation
html = doc.to_html(0, preserve_layout=False)
html_all = doc.to_html_all()

# Plain text with automatic reading order
text = doc.to_plain_text(0)
text_all = doc.to_plain_text_all()
```

### Scoped extraction

Extract content from a region of a page using `within()`. The region is `(x, y, width, height)` in PDF points.

```python
header = doc.within(0, (0, 700, 612, 92)).extract_text()

region = doc.within(0, (50, 400, 500, 200))
region_words = region.extract_words()
region_images = region.extract_images()
```

### Tables

```python
tables = doc.extract_tables(0)
for table in tables:
    print(f"Table with {table.row_count} rows")
```

### Search

```python
results = doc.search("quarterly revenue", case_insensitive=True)
for r in results:
    print(f"Page {r['page']}: '{r['text']}' at {r['bbox']}")

# Single-page literal search
results = doc.search_page(0, "total", case_insensitive=True, literal=True)
```

### Extraction profiles

Pre-tuned profiles adjust how raw text is parsed into words and lines for different document types.

```python
from pdf_oxide import ExtractionProfile

words = doc.extract_words(0, profile=ExtractionProfile.form())
lines = doc.extract_text_lines(0, profile=ExtractionProfile.academic())

# Combine a profile with manual overrides
words = doc.extract_words(0, word_gap_threshold=1.5, profile=ExtractionProfile.aggressive())
```

### Form fields

```python
# Read all form fields
fields = doc.get_form_fields()
for f in fields:
    print(f"{f.name} ({f.field_type}) = {f.value}")

# Fill and save
doc.set_form_field_value("employee_name", "Jane Doe")
doc.set_form_field_value("wages", "85000.00")
doc.set_form_field_value("retirement_plan", True)
doc.save("filled.pdf")

# Export form data as FDF or XFDF
doc.export_form_data("data.fdf")
doc.export_form_data("data.xfdf", format="xfdf")
```

### Images

```python
images = doc.extract_images(0)
for i, img in enumerate(images):
    print(f"{img['width']}x{img['height']} {img['color_space']}")
    img.save(f"image_{i}.png")
```

### PDF creation

```python
from pdf_oxide import Pdf, PdfBuilder, PageSize

# From Markdown, HTML, plain text, or images
Pdf.from_markdown("# Report\n\nHello **world**.").save("report.pdf")
Pdf.from_html("<h1>Invoice</h1><p>Total: $42</p>").save("invoice.pdf")
Pdf.from_text("Simple document content.").save("notes.pdf")
Pdf.from_image("photo.jpg").save("photo.pdf")
Pdf.from_images(["page1.jpg", "page2.png"]).save("album.pdf")

# Builder pattern for advanced control
pdf = (PdfBuilder()
    .title("Annual Report 2025")
    .author("Company Inc.")
    .page_size(PageSize.A4)
    .margins(72.0, 72.0, 72.0, 72.0)
    .from_markdown("# Annual Report\n\n..."))
pdf.save("annual-report.pdf")

# Encryption
pdf = Pdf.from_markdown("# Confidential")
pdf.save_encrypted("secure.pdf", "user-password", "owner-password")
```

## OCR & Auto Mode

The published Python wheel ships with `ocr` built in. Install ONNX
Runtime, drop the models in `PDF_OXIDE_MODEL_DIR`, then let
`pdf_oxide` route per page (native text where present, OCR where the
page is image-only, graceful fallback when OCR is unavailable):

```python
from pdf_oxide import PdfDocument

doc = PdfDocument("scanned-or-mixed.pdf")
text = doc.extract_text_auto(0)         # recommended
```

For manual `OcrEngine(det, rec, dict)` usage,
`doc.extract_text_ocr(page, engine)`, OCR of a page with a text layer
from `doc.extract_text_ocr_only(page, engine)`, OCR lines with a bbox
from `doc.extract_spans_ocr(page, engine)`, page-type classification, model
selection, and ONNX Runtime install recipes:
**[OCR Guide](https://github.com/yfedoseev/pdf_oxide/blob/main/docs/OCR_GUIDE.md)**.

## Concurrency and async

| You want | Use | Notes |
|---|---|---|
| Every page of one file, fast | `extract_all_text_parallel(path)` / `extract_all_markdown_parallel(path)` | One document per worker thread, so even a cold document is read in parallel. Returns one string per page. |
| Several threads reading one document | one shared `PdfDocument` | Read calls (`extract_*`, `to_plain_text`, `search`, rendering) share the document and may overlap; the first load of a page is serialised. Calls that edit or save need exclusive use: do not run them beside other calls on the same document. |
| Maximum parallelism over many files | one `PdfDocument` per thread or per process | Memory is one document per worker. Long calls release the GIL, so threads scale; use processes if you also do heavy Python work per page. |
| Reading beside an editing call | await the edit first | A read that starts while an edit runs raises; with `AsyncPdfDocument` the message says to await the call first. |

`AsyncPdfDocument.open(path, max_workers=4)` lets concurrent reads overlap; the default of one worker runs awaited calls one after another.

### Async

`AsyncPdfDocument` and `AsyncPdf` run their operations in a background thread, keeping your event loop free. Every method of `PdfDocument` and `Pdf` is available as an `async` method of the same name; the module-level functions (`split_by_bookmarks`, `sign_pdf_bytes*`, `prefetch_models`, `extract_all_*_parallel`) and `TsaClient` have no async wrapper, so call them with `loop.run_in_executor` (they release the GIL).

```python
import asyncio
from pdf_oxide import AsyncPdfDocument, AsyncPdf

async def main():
    doc = await AsyncPdfDocument.open("report.pdf")
    text = await doc.extract_text(0)
    md = await doc.to_markdown(0, detect_headings=True)

    pdf = await AsyncPdf.from_markdown("# Hello")
    await pdf.save("hello.pdf")

asyncio.run(main())
```

## Examples

<!-- examples:begin -->
- [`examples/python/01-extract-text`](../examples/python/01-extract-text) — open, extract-text
- [`examples/python/02-convert-formats`](../examples/python/02-convert-formats) — convert
- [`examples/python/03-create-pdf`](../examples/python/03-create-pdf) — create
- [`examples/python/04-search-text`](../examples/python/04-search-text) — search
- [`examples/python/05-extract-structured`](../examples/python/05-extract-structured) — extract-words, structured
- [`examples/python/06-edit-document`](../examples/python/06-edit-document) — edit-redact, metadata
- [`examples/python/07-forms-annotations`](../examples/python/07-forms-annotations) — forms, annotations
- [`examples/python/09-new-features/encrypted_bytes`](../examples/python/09-new-features/encrypted_bytes) — open
- [`examples/python/09-new-features/pkcs12_signing`](../examples/python/09-new-features/pkcs12_signing) — sign-verify
- [`examples/python/09-new-features/compliance_validation`](../examples/python/09-new-features/compliance_validation) — validate
- [`examples/python/09-new-features/page_extraction`](../examples/python/09-new-features/page_extraction) — merge-split
<!-- examples:end -->

## Platform notes

The wheel bundles the native library, so there is nothing to locate at run time. OCR needs ONNX Runtime (`ORT_DYLIB_PATH`) and the models (`PDF_OXIDE_MODEL_DIR`); see [`docs/ENVIRONMENT_VARIABLES.md`](../docs/ENVIRONMENT_VARIABLES.md).

### Documentation

- **[Full Documentation](https://pdf.oxide.fyi)** — Complete documentation site
- **[Python Getting Started](https://pdf.oxide.fyi/docs/getting-started/python)** — Step-by-step Python guide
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
