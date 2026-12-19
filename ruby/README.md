# pdf_oxide for Ruby

Idiomatic Ruby bindings for [PDF Oxide](https://github.com/yfedoseev/pdf_oxide),
the same `libpdf_oxide` cdylib that powers the Python, Java, Node, Go, C#,
and PHP bindings.

Status: production gem. Reading and extraction (text, characters, words,
lines, spans, paths, fonts, annotations, every page box), conversion to
Markdown, HTML, plain text and Word/PowerPoint/Excel, search, rendering,
auto-extraction with typed reasons, building documents page by page,
destructive redaction with metadata scrub, PDF/A · PDF/UA validation, PAdES
B/T/LT/LTA signing, certificate, signature, timestamp and DSS reads, and the
crypto policy and provider queries are reachable through idiomatic Ruby
classes.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

```bash
gem install pdf_oxide
```

Or in a Gemfile:

```ruby
gem 'pdf_oxide', '~> 0.3.79'
```

RubyGems picks the most-specific platform-tagged gem for your runtime; the
prebuilt `libpdf_oxide.{so,dylib,dll}` ships inside the gem at
`ext/pdf_oxide/`.  No system-wide install of the native library is needed.

**Supported platforms** (each Ruby 3.3, 3.4, 4.0):

- `x86_64-linux`
- `aarch64-linux`
- `x86_64-darwin` (Intel Mac)
- `arm64-darwin` (Apple Silicon)
- `x64-mingw-ucrt` (Windows, Ruby 3.3+)

## Quick start

<!-- quickstart: examples/ruby/01-extract-text/main.rb -->
```ruby
# frozen_string_literal: true

# 01 — Extract text (Ruby)
#
# Opens a PDF, prints the page count, then the text of each page.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf

require 'pdf_oxide'

path = ARGV[0] or abort 'usage: ruby main.rb <pdf>'

PdfOxide.open(path) do |doc|
  puts "Pages: #{doc.page_count}"
  doc.page_count.times do |i|
    puts "--- Page #{i + 1} ---"
    puts doc.extract_text(i)
  end
end
```

The block form closes the document; an explicit `doc.close` also works (it is idempotent).

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Ruby casing; `binding-api-manifest.json` records every bound call.

| Class                            | Role                                                       |
| -------------------------------- | ---------------------------------------------------------- |
| `PdfOxide::PdfDocument`          | open / extract / search / render / metadata                |
| `PdfOxide::PdfPage`              | lightweight per-page view                                  |
| `PdfOxide::Pdf`                  | create + transform (markdown / html / text → PDF)          |
| `PdfOxide::DocumentEditor`       | form-fill, destructive redaction, save                     |
| `PdfOxide::AutoExtractor`        | typed-reason auto-extraction                |
| `PdfOxide::MarkdownConverter`    | PDF → Markdown / HTML                                      |
| `PdfOxide::PdfValidator`         | PDF/A · PDF/UA compliance                                  |
| `PdfOxide::PdfSigner`            | PAdES B-B / B-T / B-LT / B-LTA signing                     |
| `PdfOxide::PdfPolicy`            | process-global crypto policy and provider queries          |
| `PdfOxide::DocumentBuilder`      | build a PDF page by page (`PageBuilder`, `EmbeddedFont`)   |
| `PdfOxide::Certificate`          | signing credentials (PKCS#12 / PEM); CMS signing           |
| `PdfOxide::Signature`            | a document's signature: signer, time, verdicts             |
| `PdfOxide::Timestamp`            | RFC 3161 timestamp token                                   |
| `PdfOxide::TsaClient`            | RFC 3161 time-stamping authority client                    |

### What is not bound

The gem binds most of the C ABI, not all of it (`binding-api-manifest.json`
records the exact set and holds it in CI). Not reachable from Ruby: the
document editor's page operations (move, delete, rotate, crop, page boxes),
merging, flattening, embedded files, metadata getters and encrypted or
option-driven saves; the in-rectangle extraction variants, tables, layers,
inks, page labels, the outline, XMP, the source bytes and the text-extraction
options; header/footer erasure and removal; the table-aware conversions;
HTML+CSS creation, a PDF from an image file, and merging; the reusable renderer
and raw pixel renders; form-data import; and the log level. A signature's own timestamp (`Signature#timestamp?`,
`#timestamp`, `#add_timestamp`, `TsaClient.add_timestamp`) is bound but the
library does not implement it yet, so those calls raise
`UnsupportedFeatureError`.

## More usage

### 1. Markdown → PDF

```ruby
PdfOxide::Pdf.from_markdown("# Hello\n\nworld.") do |pdf|
  pdf.save('hello.pdf')
end
```

### 2. Auto-extraction with typed reasons

```ruby
PdfOxide::PdfDocument.open('scan.pdf') do |doc|
  result = doc.auto_extractor.extract_page(0)
  puts result[:text]
  warn "degraded: #{result[:reason]}" unless result[:reason] == :ok
  # When OCR is needed but the build lacks the `ocr` feature, the reason
  # is :ocr_requested_but_unavailable — extraction NEVER raises an
  # "OCR unavailable" error (graceful-fallback contract).
end
```

### 3. Destructive redaction

```ruby
PdfOxide::DocumentEditor.open('source.pdf') do |ed|
  ed.add_redaction(page: 0, rect: [100, 200, 300, 250])
  ed.apply_redactions!(scrub_metadata: true)
  ed.save_to('redacted.pdf')
end
# Security op: any non-zero return from the cdylib fails closed —
# no silent under-redaction.
```

### 4. Build a document page by page

```ruby
bytes = PdfOxide::DocumentBuilder.create do |b|
  b.set_title('Report')
  b.a4_page do |pg|
    pg.font('Helvetica', 12).at(72, 760).heading(1, 'Report')
      .paragraph('Body text.')
      .table(widths: [120, 80], aligns: %i[left right], rows: [%w[Item Qty], %w[Bolts 4]], header: true)
  end
  b.build
end
```

### 5. PAdES signing

```ruby
cert = PdfOxide::Certificate.load(File.binread('signer.p12'), 'password')
signer = PdfOxide::PdfSigner.new(cert)
signed_bytes = signer.sign(
  File.binread('source.pdf'),
  level:    :t,                              # :b, :t, :lt, :lta
  tsa_url:  'http://timestamp.example.com',  # required for >= :t
  reason:   'Approved',
  location: 'Berlin, DE'
)
File.binwrite('signed.pdf', signed_bytes)
```

## Concurrency and async

Native calls release the GVL (`blocking: true` in the ffi bindings), so one
thread extracting a long document no longer stops the other Ruby threads (a
Puma request thread, a Sidekiq heartbeat). The library does no locking of its
own, so `PdfDocument`, `Pdf` and `DocumentEditor` take a per-object monitor
around every public method: calls on **one** object run one at a time, and
objects do not share a lock, so different documents are read in parallel. For
parallel work over many files give each thread its own document. Closing an
object from one thread while another thread is inside a call on it waits for
that call to finish. `spec/gvl_spec.rb` pins this.

There is no async API: run long calls on a thread (or a job queue) of your own.

## Examples

<!-- examples:begin -->
- [`examples/ruby/01-extract-text`](../examples/ruby/01-extract-text) — open, extract-text
- [`examples/ruby/02-convert-formats`](../examples/ruby/02-convert-formats) — convert
- [`examples/ruby/03-create-pdf`](../examples/ruby/03-create-pdf) — create
- [`examples/ruby/04-search-text`](../examples/ruby/04-search-text) — search
- [`examples/ruby/05-extract-structured`](../examples/ruby/05-extract-structured) — extract-words
- [`examples/ruby/06-edit-document`](../examples/ruby/06-edit-document) — edit-redact, metadata
- [`examples/ruby/07-forms-annotations`](../examples/ruby/07-forms-annotations) — forms
<!-- examples:end -->

## Platform notes

The gem loads the native library from `PDF_OXIDE_LIB_PATH` (the file) or `PDF_OXIDE_LIB_DIR` (its directory) when set, else the copy inside the platform gem, else the system search path; see [`docs/ENVIRONMENT_VARIABLES.md`](../docs/ENVIRONMENT_VARIABLES.md).

### Cross-binding parity

The Ruby surface follows the Java binding's class shape; the underlying `libpdf_oxide` cdylib is the same C ABI exercised by the
Python, PHP, Node, Go, C#, Java, and WASM bindings.  Bug fixes and new
features in the upstream cdylib reach Ruby on the next gem release.

## License

Dual-licensed Apache-2.0 OR MIT.  See `LICENSE`.
