# pdf_oxide Examples

Runnable examples demonstrating pdf_oxide across every supported language. The
**core scenarios (01–07)** are mirrored in each language and exercised in CI on
Linux, macOS, and Windows; the **09-new-features** showcases run on Linux.

## Layout

```
examples/
  rust/        01..08 + 09-new-features/   (also registered as cargo --example targets)
  python/      01..08 + 09-new-features/
  javascript/  01..08 + 09-new-features/
  go/          01..08 + 09-new-features/
  csharp/      01..08 + 09-new-features/
  java/        01..07                      (core scenarios)
  ruby/        01..07                      (core scenarios)
  php/         01..07                      (core scenarios)
  wasm_node/   extract_text.mjs            (WASM on a Node host)
```

## Core scenarios (01–07)

| # | Scenario | What it shows |
|---|----------|---------------|
| 01 | extract-text | open a PDF, page count, per-page text |
| 02 | convert-formats | page → Markdown / HTML / plain text |
| 03 | create-pdf | build a PDF from Markdown/HTML/text |
| 04 | search-text | full-text search across pages |
| 05 | extract-structured | words + bounding boxes, lines, tables |
| 06 | edit-document | metadata edit, page delete, merge |
| 07 | forms-annotations | extract form fields + annotations |

08 (batch-processing) and the `09-new-features` showcases (barcodes, signing,
PDF/A & PDF/UA, encryption, image embedding, …) are demonstrated per language
where supported.

## Top-level Rust examples

The curated scenarios above are the tutorials. The `.rs` files directly under
`examples/` are separate: cargo auto-discovers each one as an example target, so
they also appear in `cargo run --example`. They are small single-purpose tools,
not tutorials, and fall into three groups.

- **Writer and editor samples**: `create_pdf_from_markdown`,
  `create_pdf_with_custom_font`, `create_pdf_with_images`, `edit_existing_pdf`,
  `edit_text_content`, `html_to_pdf`, `ocr_scanned_pdf`.
- **Inspection and debugging aids** (take a PDF path): `dump_text`,
  `dump_one`, `dump_all_formats`, `dump_page_spans`, `span_dump`, `table_dump`,
  `dump_font`, `ink_bbox`, `extract_markdown`, `extract_markdown_clean`,
  `extract_structured`, `render_png`, `render_page_simple`.
- **Regression-sweep instruments** that read a manifest or fixed paths of
  documents you supply (the project corpus is private) and write one result row
  per document, so two builds can be compared: `dump_corpus`, `extract_pages`,
  `extract_text_simple`, `extract_markdown_simple`, `extract_html_simple`,
  `render_pages`, `render_sig`, `render_timing`, `timing_sig`,
  `timing_isolated`, `html_to_pdf_arg`. Each takes its inputs as arguments
  and fails without them.

## Running

```bash
# Rust
cargo run --example tutorial_extract_text -- tests/fixtures/simple.pdf

# Python
cd examples/python/01-extract-text && python main.py ../../../tests/fixtures/simple.pdf

# Node.js
node examples/javascript/01-extract-text/index.js tests/fixtures/simple.pdf

# Go
cd examples/go/01-extract-text && go run main.go ../../../tests/fixtures/simple.pdf

# C#
dotnet run --project examples/csharp/01-extract-text/ExtractText.csproj -- tests/fixtures/simple.pdf
```

## Documentation

- API docs: https://docs.rs/pdf_oxide
- Main README: [../README.md](../README.md)
- Contributing guide: [../CONTRIBUTING.md](../CONTRIBUTING.md)

## License

All examples are licensed under MIT OR Apache-2.0, same as the main library.
