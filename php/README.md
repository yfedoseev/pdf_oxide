# pdf_oxide for PHP

PHP binding for [pdf_oxide](https://github.com/yfedoseev/pdf_oxide) — a
Rust-backed PDF processing toolkit. This package is pure PHP code on top
of PHP's built-in FFI extension; the heavy lifting happens in the same
`libpdf_oxide` cdylib used by the Python, Node, Go, C#, Ruby, and Java
bindings.

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

```bash
composer require oxide/pdf-oxide
```

The package is pure PHP; the native `libpdf_oxide` library is fetched for
your platform by the package's Composer plugin. On the first install
Composer asks whether to trust `oxide/pdf-oxide` to run code — answer `y`,
or allow it up front (required for non-interactive installs such as CI):

```bash
composer config allow-plugins.oxide/pdf-oxide true
composer require oxide/pdf-oxide
```

After every `composer install` / `composer update` the plugin runs
`scripts/download-native-lib.php` (in the package), which downloads
`libpdf_oxide-vX.Y.Z-<platform>.tar.gz` from the GitHub Release of the
installed version, checks its SHA-256 against the release's
`native-manifest.json`, and installs it into
`vendor/oxide/pdf-oxide/lib/<platform>/`. If the library cannot be
downloaded or verified the Composer command fails and says why; an
unverified library is never installed. Five platforms ship:

- `linux-x86_64`
- `linux-aarch64`
- `darwin-x86_64`
- `darwin-arm64`
- `windows-x64`

If the plugin did not run (plugins not allowed, `--no-plugins`,
`--no-scripts`), the first use of the library in the CLI runs the same
installer once and, if it fails, the exception carries its report. You can
also run it yourself:

```bash
php vendor/oxide/pdf-oxide/scripts/download-native-lib.php
```

Environment variables:

- `PDF_OXIDE_SKIP_DOWNLOAD=1` (or `true`; `0`/`false` downloads, any other
  value is an error) — neither the installer nor the first use downloads anything (you provide the library through `PDF_OXIDE_LIB_PATH` or
  `PDF_OXIDE_LIB_DIR`; offline / corp-proxy hosts).
- `PDF_OXIDE_NATIVE_VERSION=vX.Y.Z` — fetch another release.
- `PDF_OXIDE_NATIVE_BASE_URL=<url>` — fetch from a mirror laid out as
  `<url>/<tag>/<asset>` (it must serve `native-manifest.json` too).
- `PDF_OXIDE_AUTO_DOWNLOAD=0` — deprecated; read as `PDF_OXIDE_SKIP_DOWNLOAD=1`
  when that is unset.

The runtime library search order is:

1. The path in `PDF_OXIDE_LIB_PATH` (env var override; an error if it
   is set but not a readable file).
2. The library under the directory in `PDF_OXIDE_LIB_DIR`.
3. `vendor/oxide/pdf-oxide/lib/<platform>/libpdf_oxide.{so,dylib,dll}`
4. System library directories (`/usr/lib`, `/usr/local/lib`, …) and
   `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` / `PATH`.

### Prerequisites

- **PHP 8.3+** — supported versions: 8.3, 8.4, 8.5, 8.6 (CI matrix).
- **`ext-ffi` enabled.** Confirm with `php -m | grep -i ffi`. Some
  managed PHP hosts (shared cPanel, Plesk) disable `ext-ffi` at the
  `php.ini` level for security reasons; use a Docker image such as
  `php:8.3-cli` if unsure.
- **`ffi.enable=true` outside the CLI.** The binding loads the library with
  `FFI::cdef` at run time, and PHP's default `ffi.enable=preload` allows that
  only in the CLI. Under php-fpm, mod_php or any other web SAPI, set
  `ffi.enable=true` in that SAPI's `php.ini`; otherwise the first call fails
  with `FFI API is restricted by "ffi.enable" configuration directive`. Check
  the value from the same SAPI with `ini_get('ffi.enable')` (`php -m` passes
  either way).
- **`ext-mbstring`** (almost always already enabled).
- A platform with one of the five published native binaries above. If
  you're on a different platform, build `libpdf_oxide` from source
  (`cargo build --release --lib` against the root crate) and point
  `PDF_OXIDE_LIB_PATH` at it.

## Quick start

With Composer's autoloader loaded (`require 'vendor/autoload.php';`):

<!-- quickstart: examples/php/01-extract-text/main.php -->
```php
use PdfOxide\PdfDocument;

$path = $argv[1] ?? null;
if ($path === null) {
    fwrite(STDERR, "usage: php main.php <pdf>\n");
    exit(1);
}

$doc = PdfDocument::open($path);
$pages = $doc->pageCount();
echo "Pages: {$pages}\n";
for ($i = 0; $i < $pages; $i++) {
    echo '--- Page ' . ($i + 1) . " ---\n";
    echo $doc->extractText($i) . "\n";
}
```

`$doc->toMarkdownAll()` converts the whole document; `$doc->close()` frees it early (or rely on `__destruct()`).

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with PHP casing; `binding-api-manifest.json` records every bound call. The PHP binding follows the Java binding's class shape, under the
`PdfOxide\` namespace:

| Class                       | Purpose                                                      |
| --------------------------- | ------------------------------------------------------------ |
| `PdfOxide\PdfDocument`      | open/read/extract/page-iterate                               |
| `PdfOxide\Pdf`              | create PDFs (markdown→PDF, html→PDF), `version()`, prefetch  |
| `PdfOxide\PdfPage`          | per-page lightweight view                                    |
| `PdfOxide\MarkdownConverter`| static markdown/HTML conversion                              |
| `PdfOxide\AutoExtractor`    | typed-reason extraction + classification             |
| `PdfOxide\AutoExtractResult`| readonly result value-object for `AutoExtractor`             |
| `PdfOxide\DocumentEditor`   | edit / form-fill / destructive redaction / save              |
| `PdfOxide\PdfSigner`        | PAdES B-B / B-T / B-LT / B-LTA signing                       |
| `PdfOxide\PdfValidator`     | PDF/A and PDF/UA compliance checks                           |
| `PdfOxide\PdfPolicy`        | crypto policy, provider, inventory and CBOM                  |
| `PdfOxide\DocumentBuilder`  | build a PDF page by page (`PageBuilder`, `StreamingTable`, `EmbeddedFont`) |
| `PdfOxide\Certificate`      | signing credentials (PKCS#12 / PEM); CMS signing             |
| `PdfOxide\Signature`        | a document's signature: signer, time, verdicts               |
| `PdfOxide\Timestamp`        | RFC 3161 timestamp token                                     |
| `PdfOxide\TsaClient`        | RFC 3161 time-stamping authority client                      |

`PdfDocument` reads text, characters, words, lines, spans, paths, tables,
form fields, fonts, annotations, every page box (`mediaBox` … `trimBox`),
signatures and the DSS, converts to Markdown, HTML, plain text and Office
formats, searches and renders.

### What is not bound

The binding covers most of the C ABI, not all of it
(`binding-api-manifest.json` records the exact set and holds it in CI). Not
reachable from PHP: most of the document editor (page operations, page boxes,
merging, flattening, embedded files, metadata other than the producer,
encrypted or option-driven saves, opening from bytes, form-field setters); the
in-rectangle extraction variants, layers, inks, page labels, XMP, the source
bytes and the text-extraction options; header/footer erasure and removal; the
table-aware conversions;
HTML+CSS and image creation and merging; the reusable renderer and raw pixel
renders; barcode reads; form-data import and export; the PDF/X validator and
the PDF/UA detail reads; and the log level. A signature's own timestamp
(`Signature::hasTimestamp`, `timestamp`, `addTimestamp`,
`TsaClient::addTimestamp`) is bound but the library does not implement it yet,
so those calls throw `UnsupportedException`.

The FFI / exception infrastructure lives under `PdfOxide\FFI\…` and
`PdfOxide\Exceptions\…`.

## More usage

### 1. Auto-extraction with typed reasons

```php
use PdfOxide\AutoExtractor;
use PdfOxide\AutoExtractResult;
use PdfOxide\PdfDocument;

$doc = PdfDocument::open('mixed.pdf');
$ex  = AutoExtractor::of($doc);

$result = $ex->extractAutoPage(0);
echo $result->text;
if (!$result->isOk()) {
    error_log("[pdf_oxide] degraded extraction: {$result->reason}");
}

$doc->close();
```

### 2. Create a PDF from Markdown

```php
use PdfOxide\Pdf;

$pdf = Pdf::fromMarkdown("# Invoice\n\n**Total:** $42.00\n");
file_put_contents('invoice.pdf', $pdf->save());
$pdf->close();
```

### 3. Build a document page by page

```php
use PdfOxide\DocumentBuilder;
use PdfOxide\PageBuilder;

$b = DocumentBuilder::create();
$b->setTitle('Report')->a4Page(fn (PageBuilder $pg) => $pg
    ->font('Helvetica', 12)->at(72, 760)->heading(1, 'Report')
    ->paragraph('Body text.')
    ->table([120, 80], ['left', 'right'], [['Item', 'Qty'], ['Bolts', '4']], true));
file_put_contents('report.pdf', $b->build());
$b->close();
```

### 4. Destructive redaction (security operation — fails closed)

```php
use PdfOxide\DocumentEditor;

$editor = DocumentEditor::open('in.pdf');
$editor->addRedaction(0, 100.0, 700.0, 300.0, 720.0);  // x1,y1,x2,y2 in points
$editor->applyRedactionsDestructive();
$editor->saveTo('redacted.pdf');
$editor->close();
```

### 5. PAdES B-T signature

```php
use PdfOxide\PdfSigner;

$signer = PdfSigner::fromPkcs12('certs/sign.p12', 'p12-password');
$signed = $signer->sign(
    pdfBytes: file_get_contents('contract.pdf'),
    level:    PdfSigner::LEVEL_B_T,
    tsaUrl:   'https://freetsa.org/tsr',
    reason:   'Final contract',
);
file_put_contents('signed.pdf', $signed);
$signer->close();
```

### 6. Crypto-governance policy (set-once)

```php
use PdfOxide\PdfPolicy;

// MUST run before opening any PDF.
PdfPolicy::set(PdfPolicy::STRICT);
echo PdfPolicy::current();   // → "strict"
```

## Concurrency and async

PHP runs one request per process (or per thread under ZTS), and every call blocks it until the native call returns; there is no async API. A `PdfDocument`, `Pdf` or `DocumentEditor` belongs to the request that made it: do not share one across threads under ZTS or parallel extensions, and open each document in the worker that reads it (a `pcntl_fork` child must open its own: a handle is a native pointer). Different documents are independent, so separate processes or workers read in parallel. `PdfPolicy` settings are process-wide and set once. See [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency) for what the core guarantees.

## Examples

<!-- examples:begin -->
- [`examples/php/01-extract-text`](../examples/php/01-extract-text) — open, extract-text
- [`examples/php/02-convert-formats`](../examples/php/02-convert-formats) — convert
- [`examples/php/03-create-pdf`](../examples/php/03-create-pdf) — create
- [`examples/php/04-search-text`](../examples/php/04-search-text) — search
- [`examples/php/05-extract-structured`](../examples/php/05-extract-structured) — extract-words
- [`examples/php/06-edit-document`](../examples/php/06-edit-document) — edit-redact, metadata
<!-- examples:end -->

## Platform notes

### Testing

```bash
composer test                  # full suite
composer test:unit             # unit suite only (no cdylib required)
composer test:integration      # integration suite (cdylib required)
vendor/bin/phpunit --testsuite=Packaging  # consumer install via Composer (cdylib, tar, python3)
composer lint                  # php -l on every PHP file
```

The integration suite reads `PDF_OXIDE_LIB_PATH` if set; otherwise it
falls back to `target/release/libpdf_oxide.{so,dylib,dll}` relative to
the repo root. Tests self-skip when the cdylib isn't reachable so the
unit suite still runs on any box.

### Links

- Root project: https://github.com/yfedoseev/pdf_oxide
- Rust source: https://github.com/yfedoseev/pdf_oxide/tree/main/src
- Packagist: https://packagist.org/packages/oxide/pdf-oxide
- Other bindings: Python (`pip install pdf_oxide`), Node
  (`npm i pdf_oxide`), Ruby (`gem install pdf_oxide`), Go (`go get
  github.com/yfedoseev/pdf_oxide/go`), C# (`dotnet add package
  PdfOxide`), Java (`fyi.oxide:pdf-oxide` on Maven Central).

## License

Dual-licensed under MIT or Apache-2.0 at your option, matching the root
project.
