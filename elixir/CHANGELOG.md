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
- Structured diagnostics: `structured_warnings/1` returns each warning as a
  record with its category, page, message and ISO 32000 section, instead of
  only being logged (#1192).
- `document_info/1` reads the document information dictionary (title, author, subject,
  keywords, creator, producer, dates) (#1534).
- Each extracted image reports its bounding box, rotation and transformation
  matrix (#1089); the image format names the data encoding, not the colour
  space (#1578).
- The catalog's viewer settings and requirements are readable (#1695, #1710).
- PDF/UA levels are passed as the C ABI accepts them, and an unknown level is
  refused rather than ignored (#994).
- The editor can set a check box form field (#1571); a page handle whose
  commit fails stays owned by the caller (#2014).
- The Hex package ships the C ABI header the NIF is built against (#972).
- Built on the pdf_oxide 0.3.79 core: see the main CHANGELOG for extraction,
  markdown, HTML and rendering fixes.

## 0.3.77 - 2026-07-27
- `PdfOxide.prepare_search/1`/`clear_search_index/1` — build the per-page
  search-index cache up front (instead of paying for it lazily on the
  first `search/4`/`search_all/3` call) or free it before heavy
  extraction on the same document.

## 0.3.69 - 2026-06-27
- Initial release of the Elixir bindings for pdf_oxide over the C ABI as a
  dirty-scheduler NIF (CPU-bound work never blocks the BEAM): PDF text, Markdown
  and HTML extraction, page rendering, element and table extraction, document
  building, and more. Errors surface as `{:error, code}` tuples.
