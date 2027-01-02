# Changelog

## 0.3.84 - 2027-01-03
- Built on the pdf_oxide 0.3.84 core; see the main CHANGELOG.

## 0.3.83 - 2027-01-01
- Built on the pdf_oxide 0.3.83 core; see the main CHANGELOG.

## 0.3.82 - 2026-12-25
- Built on the pdf_oxide 0.3.82 core; see the main CHANGELOG.

## 0.3.81 - 2026-12-24
- Built on the pdf_oxide 0.3.81 core; see the main CHANGELOG.

## 0.3.80 - 2026-12-22
- Built on the pdf_oxide 0.3.80 core. The 0.3.79 changes below ship in this
  release; see the main CHANGELOG.

## 0.3.79 - 2026-12-21
- Structured diagnostics: `structuredWarnings()` returns each warning as a
  record with its category, page, message and ISO 32000 section (#1192).
- The document information dictionary is readable (title, author, subject,
  keywords, creator, producer, dates) (#1534).
- Each extracted image reports its bounding box, rotation and transformation
  matrix (#1089).
- Unknown compliance levels are refused rather than ignored (#994); a page
  handle whose commit fails stays owned by the caller (#2014).
- Built on the pdf_oxide 0.3.79 core: see the main CHANGELOG for extraction,
  markdown, HTML and rendering fixes.

## 0.3.77 - 2026-07-27
- `PdfDocument.prepareSearch()`/`clearSearchIndex()` — build the per-page
  search-index cache up front (instead of paying for it lazily on the
  first `search()`/`searchAll()` call) or free it before heavy extraction
  on the same document object.

## 0.3.69 - 2026-06-27
- Initial release of the Dart/Flutter bindings for pdf_oxide over the C ABI via
  `dart:ffi`: PDF text, Markdown and HTML extraction, page rendering, element and
  table extraction, document building, and more. Native handles are freed via
  `NativeFinalizer`; C-ABI errors surface as `PdfOxideError`.
