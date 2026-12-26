<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

use FFI\CData;
use PdfOxide\Exceptions\EncryptionException;
use PdfOxide\Exceptions\InvalidStateException;
use PdfOxide\Exceptions\IoException;
use PdfOxide\FFI\FunctionBindings;
use PdfOxide\FFI\Native;

/**
 * The primary read-only entry point to a PDF.
 *
 * Mirrors `fyi.oxide.pdf.PdfDocument` from the Java binding. Owns a
 * native handle that MUST be released via {@see close()}. PHP doesn't
 * have try-with-resources; rely on `__destruct()` cleanup or call
 * `close()` explicitly.
 *
 * Lifecycle:
 *   - `__destruct()` is best-effort — explicit `close()` is preferred.
 *   - `close()` is idempotent; calling more than once is a no-op.
 *
 * Thread safety: instances are NOT safe to share across threads. PHP
 * is single-threaded by default; this matters only if you're using
 * pthreads/parallel.
 *
 * Convenience helpers `extractTextOnce()` open + extract + close in a
 * single call.
 */
final class PdfDocument
{
    private ?CData $handle = null;

    private readonly FunctionBindings $bindings;

    /** @var string|null absolute path or `null` when opened from bytes */
    private readonly ?string $sourcePath;

    /**
     * Internal: use one of the static factories.
     */
    private function __construct(CData $handle, ?string $sourcePath)
    {
        $this->bindings = new FunctionBindings();
        $this->handle = $handle;
        $this->sourcePath = $sourcePath;
    }

    // ────────────────────── factories ──────────────────────

    /**
     * Open a PDF from a filesystem path.
     *
     * @throws IoException when the file is missing
     * @throws \PdfOxide\Exceptions\ParseException on malformed PDF bytes
     * A PDF that needs a password still opens; its content reads as empty
     * until {@see authenticate()} accepts one (or use {@see openWithPassword()}).
     */
    public static function open(string $path): self
    {
        if (! is_file($path)) {
            throw new IoException("PDF file not found: {$path}", ['file' => $path]);
        }
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpen($path);
        if ($handle === null) {
            throw new IoException("Failed to open PDF: {$path}", ['file' => $path]);
        }
        return new self($handle, $path);
    }

    /**
     * Open a PDF from an in-memory byte string.
     *
     * @throws \PdfOxide\Exceptions\ParseException on malformed PDF bytes
     */
    public static function openBytes(string $bytes): self
    {
        $bindings = new FunctionBindings();
        $handle = $bindings->pdfDocumentOpenFromBytes($bytes);
        if ($handle === null) {
            throw new IoException('Failed to open the in-memory PDF');
        }
        return new self($handle, null);
    }

    /**
     * Open a PDF and unlock it with a password.
     *
     * @throws IoException when the file is missing
     * @throws EncryptionException when the password does not open the document
     */
    public static function openWithPassword(string $path, string $password): self
    {
        $doc = self::open($path);
        try {
            if (! $doc->authenticate($password)) {
                throw new EncryptionException('The password does not open the document', ['file' => $path]);
            }
            return $doc;
        } catch (\Throwable $e) {
            $doc->close();
            throw $e;
        }
    }

    /**
     * What the checks that need no trust store say of every signature in the
     * file taken together; one of the {@see SignatureVerdict} constants.
     *
     * @throws \PdfOxide\Exceptions\PdfException when the library cannot give a
     *         verdict (a signature it cannot check, or a build without
     *         signature support)
     */
    public function verifyAllSignatures(): string
    {
        return match ($this->bindings->pdfDocumentVerifyAllSignatures($this->requireHandle())) {
            1 => SignatureVerdict::INTACT,
            2 => SignatureVerdict::MODIFIED,
            0 => SignatureVerdict::INVALID,
            -1 => SignatureVerdict::NO_SIGNATURES,
            default => throw new \PdfOxide\Exceptions\InternalError('Unexpected signature verdict from the library'),
        };
    }

    /**
     * The words of a page in reading order, each with its text, box and font.
     *
     * @return list<PdfWord>
     * @throws \PdfOxide\Exceptions\ParseException when the page does not exist
     * @throws InvalidStateException when the document has been closed
     */
    public function words(int $pageIndex): array
    {
        $list = $this->bindings->pdfDocumentExtractWords($this->requireHandle(), $pageIndex);
        try {
            // One native call for the whole list; the strings are borrowed
            // from it until it is freed.
            [$records, $n] = Native::records('pdf_oxide_word_list_records', $list, 'words');
            $words = [];
            for ($i = 0; $i < $n; $i++) {
                $r = $records[$i];
                $words[] = new PdfWord(
                    (string) Native::borrowedString($r->text),
                    $r->x,
                    $r->y,
                    $r->width,
                    $r->height,
                    (string) Native::borrowedString($r->font_name),
                    $r->font_size,
                    $r->is_bold !== 0,
                );
            }
            return $words;
        } finally {
            $this->bindings->pdfOxideWordListFree($list);
        }
    }

    /** Whether the PDF carries an encryption dictionary. */
    public function isEncrypted(): bool
    {
        return $this->bindings->pdfDocumentIsEncrypted($this->requireHandle());
    }

    /**
     * Try a password against the document's encryption.
     *
     * @return bool true when the password is accepted
     */
    public function authenticate(string $password): bool
    {
        return $this->bindings->pdfDocumentAuthenticate($this->requireHandle(), $password);
    }

    // ─────────── static one-shot convenience ───────────────

    /**
     * Convenience: open + `extractText(0)` + close in a single call.
     */
    public static function extractTextOnce(string $path): string
    {
        $doc = self::open($path);
        try {
            return $doc->extractText(0);
        } finally {
            $doc->close();
        }
    }

    // ─────────────────────── instance ──────────────────────

    /** @return int the number of pages in the document */
    public function pageCount(): int
    {
        return $this->bindings->pdfDocumentGetPageCount($this->requireHandle());
    }

    /**
     * Extract plain text from a single page.
     *
     * @throws \OutOfBoundsException when `$pageIndex` is out of range
     * @throws InvalidStateException when the document has been closed
     */
    public function extractText(int $pageIndex): string
    {
        return $this->bindings->pdfDocumentExtractText($this->requireHandle(), $pageIndex);
    }

    /**
     * Extract a structured layout view of a single page.
     *
     * Returns the deserialized `StructuredPage` as an associative array:
     * `['page_index' => int, 'page_width' => float, 'page_height' => float,
     *   'regions' => [['kind' => string, 'text' => string, 'bbox' => [...],
     *                  'spans' => [...], 'column_index' => int], ...]]`.
     *
     * @return array<string, mixed>
     *
     * @throws \OutOfBoundsException when `$page` is out of range
     * @throws InvalidStateException when the document has been closed
     */
    public function extractStructured(int $page): array
    {
        $json = $this->bindings->pdfDocumentExtractStructuredToJson($this->requireHandle(), $page);
        return json_decode($json, true);
    }

    /**
     * Auto-routed extraction (v0.3.51). Returns native text when
     * present, OCR text for scanned regions when the `ocr` feature is
     * available, and gracefully falls back to native text + a logged
     * warning when OCR is unavailable — NEVER throws on the
     * graceful-fallback path.
     */
    public function extractTextAuto(int $pageIndex): string
    {
        return $this->bindings->pdfDocumentExtractTextAuto($this->requireHandle(), $pageIndex);
    }

    /**
     * This document's structured diagnostics as a raw JSON array string
     * (`"[]"` when there are none). Non-destructive: a later call returns the
     * same entries plus any raised since.
     *
     * Prefer `structuredWarnings()`, which returns records; this is for callers
     * forwarding the wire format verbatim.
     */
    public function structuredWarningsJson(): string
    {
        return $this->bindings->pdfDocumentStructuredWarnings($this->requireHandle());
    }

    /**
     * As `structuredWarningsJson()`, but drains: the returned entries are
     * removed, so a batch pipeline can read per document without the sink
     * growing across the run.
     */
    public function takeStructuredWarningsJson(): string
    {
        return $this->bindings->pdfDocumentTakeStructuredWarnings($this->requireHandle());
    }

    /**
     * The document's structured diagnostics as records. Non-destructive: a
     * later call returns the same entries plus any raised since.
     *
     * Each `category` is an open string, never an enum: the underlying set
     * gains variants in minor releases, and an unrecognised token is returned
     * verbatim rather than rejected.
     *
     * @return list<PdfWarning>
     */
    public function structuredWarnings(): array
    {
        return PdfWarning::parseList($this->structuredWarningsJson());
    }

    /**
     * As `structuredWarnings()`, but drains: the returned entries are removed,
     * so a batch pipeline can read per document without the sink growing
     * across the run.
     *
     * @return list<PdfWarning>
     */
    public function takeStructuredWarnings(): array
    {
        return PdfWarning::parseList($this->takeStructuredWarningsJson());
    }

    /** PDF version as `['major' => int, 'minor' => int]`. */
    public function version(): array
    {
        return $this->bindings->pdfDocumentGetVersion($this->requireHandle());
    }

    /**
     * The document information dictionary (`/Info`): title, author,
     * subject, keywords, creator, producer, creation and modification
     * dates. Entries the document does not carry are `null`.
     *
     * @throws InvalidStateException when the document has been closed
     */
    public function documentInfo(): DocumentInfo
    {
        return DocumentInfo::fromJson($this->bindings->pdfDocumentGetInfoJson($this->requireHandle()));
    }

    /**
     * The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
     * Table 150) in the C ABI's JSON shape: `page_mode`, `page_layout`,
     * `preferences` (`hide_toolbar`, `fit_window`, `right_to_left`, ...),
     * `uri_base`, `needs_rendering`, `requirements`, `permissions`, `legal`
     * and `collection`. An entry the document leaves out reads as its default.
     *
     * @return array<string, mixed>
     * @throws InvalidStateException when the document has been closed
     */
    public function viewerSettings(): array
    {
        $settings = json_decode(
            $this->bindings->pdfDocumentGetViewerSettings($this->requireHandle()),
            true,
            512,
            JSON_THROW_ON_ERROR,
        );
        if (!is_array($settings)) {
            throw new \UnexpectedValueException('viewer settings are not a JSON object');
        }
        return $settings;
    }

    /**
     * What the document does when opened (the catalog's `/OpenAction`), or
     * `null` when it has none: `kind` is `destination` (with a `destination`
     * whose `type` is `explicit`, with a 0-based `page`, `fit` and `params`,
     * or `named`, with a `name`) or `action` (with an `action` whose `type`
     * is the PDF action name, e.g. `URI`).
     *
     * @return array<string, mixed>|null
     * @throws InvalidStateException when the document has been closed
     */
    public function openAction(): ?array
    {
        $action = json_decode(
            $this->bindings->pdfDocumentGetOpenAction($this->requireHandle()),
            true,
            512,
            JSON_THROW_ON_ERROR,
        );
        if ($action !== null && !is_array($action)) {
            throw new \UnexpectedValueException('the open action is not a JSON object');
        }
        return $action;
    }

    // ─────────────────────── page boxes ─────────────────────

    /**
     * The page's /MediaBox (ISO 32000-1 §14.11.2) as `x`, `y`, `width`,
     * `height` in PDF points.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function mediaBox(int $pageIndex): array
    {
        $ffi = Native::ffi();
        [$x, $y, $w, $h, $err] = self::boxOut();
        $ffi->pdf_page_get_media_box($this->requireHandle(), Native::pageIndex($pageIndex, 'mediaBox'), \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
        Native::check($err, 'mediaBox');
        return Native::box($x, $y, $w, $h);
    }

    /**
     * The page's /CropBox (default: the media box), clipped to the media box.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function cropBox(int $pageIndex): array
    {
        $ffi = Native::ffi();
        [$x, $y, $w, $h, $err] = self::boxOut();
        $ffi->pdf_page_get_crop_box($this->requireHandle(), Native::pageIndex($pageIndex, 'cropBox'), \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
        Native::check($err, 'cropBox');
        return Native::box($x, $y, $w, $h);
    }

    /**
     * The page's /ArtBox (default: the crop box), clipped to the media box.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function artBox(int $pageIndex): array
    {
        $ffi = Native::ffi();
        [$x, $y, $w, $h, $err] = self::boxOut();
        $ffi->pdf_page_get_art_box($this->requireHandle(), Native::pageIndex($pageIndex, 'artBox'), \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
        Native::check($err, 'artBox');
        return Native::box($x, $y, $w, $h);
    }

    /**
     * The page's /BleedBox (default: the crop box), clipped to the media box.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function bleedBox(int $pageIndex): array
    {
        $ffi = Native::ffi();
        [$x, $y, $w, $h, $err] = self::boxOut();
        $ffi->pdf_page_get_bleed_box($this->requireHandle(), Native::pageIndex($pageIndex, 'bleedBox'), \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
        Native::check($err, 'bleedBox');
        return Native::box($x, $y, $w, $h);
    }

    /**
     * The page's /TrimBox (default: the crop box), clipped to the media box.
     *
     * @return array{x: float, y: float, width: float, height: float}
     */
    public function trimBox(int $pageIndex): array
    {
        $ffi = Native::ffi();
        [$x, $y, $w, $h, $err] = self::boxOut();
        $ffi->pdf_page_get_trim_box($this->requireHandle(), Native::pageIndex($pageIndex, 'trimBox'), \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
        Native::check($err, 'trimBox');
        return Native::box($x, $y, $w, $h);
    }

    /** @return array{0: \FFI\CData, 1: \FFI\CData, 2: \FFI\CData, 3: \FFI\CData, 4: \FFI\CData} */
    private static function boxOut(): array
    {
        $ffi = Native::ffi();
        return [$ffi->new('float'), $ffi->new('float'), $ffi->new('float'), $ffi->new('float'), Native::err()];
    }

    // ─────────────── lines, paths, tables, forms ─────────────

    /**
     * The text lines of a page: each `text`, `bbox` and `word_count`.
     *
     * @return list<array{text: string, bbox: array{x: float, y: float, width: float, height: float}, word_count: int}>
     */
    public function textLines(int $pageIndex): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_extract_text_lines($this->requireHandle(), Native::pageIndex($pageIndex, 'textLines'), \FFI::addr($err));
        Native::check($err, 'textLines');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            [$records, $n] = Native::records('pdf_oxide_line_list_records', $list, 'textLines');
            $lines = [];
            for ($i = 0; $i < $n; $i++) {
                $r = $records[$i];
                $lines[] = ['text' => (string) Native::borrowedString($r->text), 'bbox' => Native::recordBox($r), 'word_count' => $r->word_count];
            }
            return $lines;
        } finally {
            $ffi->pdf_oxide_line_list_free($list);
        }
    }

    /**
     * The vector paths of a page: each `bbox`, `stroke_width`, `stroke`,
     * `fill` and `operation_count`.
     *
     * @return list<array<string, mixed>>
     */
    public function paths(int $pageIndex): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_extract_paths($this->requireHandle(), Native::pageIndex($pageIndex, 'paths'), \FFI::addr($err));
        Native::check($err, 'paths');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            $paths = [];
            for ($i = 0, $n = (int) $ffi->pdf_oxide_path_count($list); $i < $n; $i++) {
                [$x, $y, $w, $h] = self::boxOut();
                $ffi->pdf_oxide_path_get_bbox($list, $i, \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
                Native::check($err, 'paths');
                $width = (float) $ffi->pdf_oxide_path_get_stroke_width($list, $i, \FFI::addr($err));
                Native::check($err, 'paths');
                $stroke = (bool) $ffi->pdf_oxide_path_has_stroke($list, $i, \FFI::addr($err));
                Native::check($err, 'paths');
                $fill = (bool) $ffi->pdf_oxide_path_has_fill($list, $i, \FFI::addr($err));
                Native::check($err, 'paths');
                $ops = (int) $ffi->pdf_oxide_path_get_operation_count($list, $i, \FFI::addr($err));
                Native::check($err, 'paths');
                $paths[] = [
                    'bbox' => Native::box($x, $y, $w, $h),
                    'stroke_width' => $width,
                    'stroke' => $stroke,
                    'fill' => $fill,
                    'operation_count' => $ops,
                ];
            }
            return $paths;
        } finally {
            $ffi->pdf_oxide_path_list_free($list);
        }
    }

    /**
     * The images a page paints, in paint order, read without decoding any of
     * them: the size, colour space and depth each image dictionary declares
     * and where the page paints it. An Indexed image reports the colour space
     * `Indexed`.
     *
     * @return list<array{width: int, height: int, color_space: string, bits_per_component: int, bbox: array{x: float, y: float, width: float, height: float}, rotation: int, matrix: list<float>, inline: bool}>
     */
    public function pageImageHandles(int $pageIndex): array
    {
        $op = 'page_image_handles';
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_get_image_handles($this->requireHandle(), Native::pageIndex($pageIndex, $op), \FFI::addr($err));
        Native::check($err, $op, Native::isNull($list));
        try {
            $images = [];
            for ($i = 0, $n = (int) $ffi->pdf_oxide_image_handle_count($list); $i < $n; $i++) {
                $width = (int) $ffi->pdf_oxide_image_handle_get_width($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                $height = (int) $ffi->pdf_oxide_image_handle_get_height($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                $space = $ffi->pdf_oxide_image_handle_get_colorspace($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                $space = (string) Native::takeString($space);
                $bpc = (int) $ffi->pdf_oxide_image_handle_get_bits_per_component($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                [$x, $y, $w, $h] = self::boxOut();
                $ffi->pdf_oxide_image_handle_get_bbox($list, $i, \FFI::addr($x), \FFI::addr($y), \FFI::addr($w), \FFI::addr($h), \FFI::addr($err));
                Native::check($err, $op);
                $rotation = (int) $ffi->pdf_oxide_image_handle_get_rotation($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                $m = $ffi->new('float[6]');
                $ffi->pdf_oxide_image_handle_get_matrix($list, $i, $m, \FFI::addr($err));
                Native::check($err, $op);
                $inline = (bool) $ffi->pdf_oxide_image_handle_is_inline($list, $i, \FFI::addr($err));
                Native::check($err, $op);
                $matrix = [];
                for ($k = 0; $k < 6; $k++) {
                    $matrix[] = (float) $m[$k];
                }
                $images[] = [
                    'width' => $width,
                    'height' => $height,
                    'color_space' => $space,
                    'bits_per_component' => $bpc,
                    'bbox' => Native::box($x, $y, $w, $h),
                    'rotation' => $rotation,
                    'matrix' => $matrix,
                    'inline' => $inline,
                ];
            }
            return $images;
        } finally {
            $ffi->pdf_oxide_image_handle_list_free($list);
        }
    }

    /**
     * The tables detected on a page: each `rows` (lists of cell text) and
     * `header` (whether the first row is a header).
     *
     * @return list<array{rows: list<list<string>>, header: bool}>
     */
    public function tables(int $pageIndex): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_extract_tables($this->requireHandle(), Native::pageIndex($pageIndex, 'tables'), \FFI::addr($err));
        Native::check($err, 'tables');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            [$records, $n] = Native::records('pdf_oxide_table_list_records', $list, 'tables');
            $tables = [];
            for ($t = 0; $t < $n; $t++) {
                $table = $records[$t];
                $cols = $table->col_count;
                $cells = [];
                for ($r = 0; $r < $table->row_count; $r++) {
                    $row = [];
                    for ($c = 0; $c < $cols; $c++) {
                        // A cell past the end of its row reads as empty, in
                        // every binding.
                        $row[] = (string) Native::borrowedString($table->cells[$r * $cols + $c]);
                    }
                    $cells[] = $row;
                }
                $tables[] = ['rows' => $cells, 'header' => $table->has_header !== 0];
            }
            return $tables;
        } finally {
            $ffi->pdf_oxide_table_list_free($list);
        }
    }

    /**
     * The form fields: each `name`, `type`, `value`, `read_only` and
     * `required`.
     *
     * @return list<array{name: string, type: string, value: ?string, read_only: bool, required: bool}>
     */
    public function formFields(): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_get_form_fields($this->requireHandle(), \FFI::addr($err));
        Native::check($err, 'formFields');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            $fields = [];
            for ($i = 0, $n = (int) $ffi->pdf_oxide_form_field_count($list); $i < $n; $i++) {
                $name = $ffi->pdf_oxide_form_field_get_name($list, $i, \FFI::addr($err));
                Native::check($err, 'formFields');
                $type = $ffi->pdf_oxide_form_field_get_type($list, $i, \FFI::addr($err));
                Native::check($err, 'formFields');
                $value = $ffi->pdf_oxide_form_field_get_value($list, $i, \FFI::addr($err));
                Native::check($err, 'formFields');
                $readOnly = (bool) $ffi->pdf_oxide_form_field_is_readonly($list, $i, \FFI::addr($err));
                Native::check($err, 'formFields');
                $required = (bool) $ffi->pdf_oxide_form_field_is_required($list, $i, \FFI::addr($err));
                Native::check($err, 'formFields');
                $fields[] = [
                    'name' => (string) Native::takeString($name),
                    'type' => (string) Native::takeString($type),
                    'value' => Native::takeString($value),
                    'read_only' => $readOnly,
                    'required' => $required,
                ];
            }
            return $fields;
        } finally {
            $ffi->pdf_oxide_form_field_list_free($list);
        }
    }

    /**
     * The fonts a page uses, in the C ABI's JSON shape (`name`, `type`,
     * `encoding`, `isEmbedded`, `isSubset`), read with one native call.
     *
     * @return list<array<string, mixed>>
     */
    public function fonts(int $pageIndex): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_get_embedded_fonts($this->requireHandle(), Native::pageIndex($pageIndex, 'fonts'), \FFI::addr($err));
        Native::check($err, 'fonts');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            $json = $ffi->pdf_oxide_fonts_to_json($list, \FFI::addr($err));
            Native::check($err, 'fonts', Native::isNull($json));
            return self::decodeList((string) Native::takeString($json), 'fonts');
        } finally {
            $ffi->pdf_oxide_font_list_free($list);
        }
    }

    /**
     * The annotations of a page, in the C ABI's JSON shape (subtype, rect,
     * contents, author, dates, flags, colour, link URI, ...), read with one
     * native call.
     *
     * @return list<array<string, mixed>>
     */
    public function annotations(int $pageIndex): array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $list = $ffi->pdf_document_get_page_annotations($this->requireHandle(), Native::pageIndex($pageIndex, 'annotations'), \FFI::addr($err));
        Native::check($err, 'annotations');
        if (Native::isNull($list)) {
            return [];
        }
        try {
            $json = $ffi->pdf_oxide_annotations_to_json($list, \FFI::addr($err));
            Native::check($err, 'annotations', Native::isNull($json));
            return self::decodeList((string) Native::takeString($json), 'annotations');
        } finally {
            $ffi->pdf_oxide_annotation_list_free($list);
        }
    }

    /** @return list<array<string, mixed>> */
    private static function decodeList(string $json, string $op): array
    {
        // A list the library returns that is not a JSON array is an internal
        // failure of the library, raised as the contract's PdfException.
        try {
            $list = json_decode($json, true, 512, JSON_THROW_ON_ERROR);
        } catch (\JsonException) {
            throw \PdfOxide\FFI\ErrorHandler::createException(\PdfOxide\FFI\ErrorHandler::INTERNAL, $op);
        }
        if (!is_array($list) || !array_is_list($list)) {
            throw \PdfOxide\FFI\ErrorHandler::createException(\PdfOxide\FFI\ErrorHandler::INTERNAL, $op);
        }
        return $list;
    }

    // ─────────────────── signatures and the DSS ───────────────

    /** The number of signatures in the document. */
    public function signatureCount(): int
    {
        return $this->bindings->pdfDocumentGetSignatureCount($this->requireHandle());
    }

    /**
     * The document's signatures, each freed with {@see Signature::close()}
     * or when collected.
     *
     * @return list<Signature>
     */
    public function signatures(): array
    {
        $out = [];
        for ($i = 0, $n = $this->signatureCount(); $i < $n; $i++) {
            $out[] = new Signature($this->bindings->pdfDocumentGetSignature($this->requireHandle(), $i));
        }
        return $out;
    }

    /**
     * The document security store (/DSS): `certs`, `crls` and `ocsps` (DER
     * byte strings) and `vri_count`, or null when the document has none.
     *
     * @return array{certs: list<string>, crls: list<string>, ocsps: list<string>, vri_count: int}|null
     */
    public function dss(): ?array
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $store = $ffi->pdf_document_get_dss($this->requireHandle(), \FFI::addr($err));
        Native::check($err, 'dss');
        if (Native::isNull($store)) {
            return null;
        }
        try {
            $read = static function (int $count, callable $get): array {
                $items = [];
                for ($i = 0; $i < $count; $i++) {
                    $items[] = $get($i);
                }
                return $items;
            };
            $len = $ffi->new('uintptr_t');
            return [
                'certs' => $read((int) $ffi->pdf_dss_cert_count($store), function (int $i) use ($ffi, $store, $len, $err): string {
                    $ptr = $ffi->pdf_dss_get_cert($store, $i, \FFI::addr($len), \FFI::addr($err));
                    return Native::takeBytes($ptr, (int) $len->cdata, $err, 'dss');
                }),
                'crls' => $read((int) $ffi->pdf_dss_crl_count($store), function (int $i) use ($ffi, $store, $len, $err): string {
                    $ptr = $ffi->pdf_dss_get_crl($store, $i, \FFI::addr($len), \FFI::addr($err));
                    return Native::takeBytes($ptr, (int) $len->cdata, $err, 'dss');
                }),
                'ocsps' => $read((int) $ffi->pdf_dss_ocsp_count($store), function (int $i) use ($ffi, $store, $len, $err): string {
                    $ptr = $ffi->pdf_dss_get_ocsp($store, $i, \FFI::addr($len), \FFI::addr($err));
                    return Native::takeBytes($ptr, (int) $len->cdata, $err, 'dss');
                }),
                'vri_count' => (int) $ffi->pdf_dss_vri_count($store),
            ];
        } finally {
            $ffi->pdf_dss_free($store);
        }
    }

    /**
     * Open a document encrypted to a public key (ISO 32000-1 §7.6.4) with the
     * recipient's DER certificate and PKCS#8 DER private key. True once the
     * document is readable (and for a document that is not encrypted); a key
     * that does not open it throws.
     */
    public function authenticateWithCertificate(string $certificateDer, string $privateKeyDer): bool
    {
        $ffi = Native::ffi();
        $err = Native::err();
        $cert = Native::bytes($certificateDer);
        $key = Native::bytes($privateKeyDer);
        $ok = $ffi->pdf_document_authenticate_with_certificate(
            $this->requireHandle(),
            $cert,
            strlen($certificateDer),
            $key,
            strlen($privateKeyDer),
            \FFI::addr($err),
        );
        Native::check($err, 'authenticateWithCertificate');
        return (bool) $ok;
    }

    /** Whether the document carries a logical structure tree (PDF/UA prereq). */
    public function hasStructureTree(): bool
    {
        return $this->bindings->pdfDocumentHasStructureTree($this->requireHandle());
    }

    /**
     * Whether the document has any AcroForm/XFA form fields. The
     * C ABI doesn't expose a direct `has_form_fields` predicate; this
     * counts via `pdf_document_get_form_fields` and reads the list
     * length (frees the list before returning).
     */
    public function hasFormFields(): bool
    {
        $ffi = \PdfOxide\FFI\NativeLibrary::getInstance();
        $errorCode = $ffi->new('int32_t');
        $list = $ffi->pdf_document_get_form_fields($this->requireHandle(), \FFI::addr($errorCode));
        \PdfOxide\FFI\ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_get_form_fields');
        if ($list === null) {
            return false;
        }
        try {
            return ((int) $ffi->pdf_oxide_form_field_count($list)) > 0;
        } finally {
            $ffi->pdf_oxide_form_field_list_free($list);
        }
    }

    /** Whether the document has any embedded digital signatures. */
    public function hasSignatures(): bool
    {
        $ffi = \PdfOxide\FFI\NativeLibrary::getInstance();
        $errorCode = $ffi->new('int32_t');
        $count = (int) $ffi->pdf_document_get_signature_count($this->requireHandle(), \FFI::addr($errorCode));
        \PdfOxide\FFI\ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_get_signature_count');
        return $count > 0;
    }

    // ──────────────── markdown / html shortcuts ────────────

    /** Per-page Markdown conversion. Equivalent to {@see MarkdownConverter::toMarkdown()}. */
    public function toMarkdown(int $pageIndex = 0): string
    {
        return MarkdownConverter::toMarkdown($this, $pageIndex);
    }

    /** Whole-document Markdown conversion. */
    public function toMarkdownAll(): string
    {
        return MarkdownConverter::toMarkdownAll($this);
    }

    /** Per-page HTML conversion. */
    public function toHtml(int $pageIndex = 0): string
    {
        return MarkdownConverter::toHtml($this, $pageIndex);
    }

    /** @param array<string, mixed> $options ConversionOptions fields by their Rust names. */
    private function convert(string $kind, ?int $pageIndex, array $options): string
    {
        return $this->bindings->pdfDocumentConvertWithOptions(
            $this->requireHandle(),
            $kind,
            $pageIndex,
            json_encode((object) $options, JSON_THROW_ON_ERROR),
        );
    }

    /**
     * Per-page Markdown with conversion options (e.g. `['include_artifacts' => false]`);
     * an unknown option throws.
     *
     * @param array<string, mixed> $options
     */
    public function toMarkdownWithOptions(int $pageIndex, array $options): string
    {
        return $this->convert('markdown', $pageIndex, $options);
    }

    /** @param array<string, mixed> $options */
    public function toHtmlWithOptions(int $pageIndex, array $options): string
    {
        return $this->convert('html', $pageIndex, $options);
    }

    /** @param array<string, mixed> $options */
    public function toPlainTextWithOptions(int $pageIndex, array $options): string
    {
        return $this->convert('plain_text', $pageIndex, $options);
    }

    /** @param array<string, mixed> $options */
    public function toMarkdownAllWithOptions(array $options): string
    {
        return $this->convert('markdown', null, $options);
    }

    /** @param array<string, mixed> $options */
    public function toHtmlAllWithOptions(array $options): string
    {
        return $this->convert('html', null, $options);
    }

    /** @param array<string, mixed> $options */
    public function toPlainTextAllWithOptions(array $options): string
    {
        return $this->convert('plain_text', null, $options);
    }

    private const READING_ORDERS = ['top_to_bottom' => 0, 'column_aware' => 1, 'structure' => 2, 'content_stream' => 3];

    private static function readingOrder(string $order): int
    {
        if (!array_key_exists($order, self::READING_ORDERS)) {
            throw new \InvalidArgumentException("unknown reading order {$order}");
        }
        return self::READING_ORDERS[$order];
    }

    /**
     * The characters of a page: box, font, `ascent`, `descent`,
     * `rendered_advance`, `matrix`, `sequence`, `font_ascent` /
     * `font_descent` (the font's own metrics in em, null when it declares
     * none), `color` (the fill colour `[r, g, b]` in 0..1), `stroke_color`
     * (`[r, g, b]`, null when the character does not record one) and
     * `render_mode` (text rendering mode `Tr`, 0..7; 3 is invisible, 7 is
     * clip only). `$readingOrder` is `top_to_bottom` or `content_stream`.
     * With `$useToUnicode` false every font is read as one that has no
     * `/ToUnicode`: by its encoding and by the tables of its own program. It
     * is for a file whose `/ToUnicode` is known to be wrong; where the map is
     * right, the text read without it is poorer.
     *
     * @return list<array<string, mixed>>
     */
    public function chars(int $pageIndex, string $readingOrder = 'top_to_bottom', bool $useToUnicode = true): array
    {
        $order = self::readingOrder($readingOrder);
        if ($order === 1 || $order === 2) {
            throw new \InvalidArgumentException("characters have no {$readingOrder} order");
        }
        return $this->bindings->pdfDocumentExtractCharsWithOptions($this->requireHandle(), $pageIndex, $order, $useToUnicode);
    }

    /**
     * The text spans of a page in a reading order (`top_to_bottom`,
     * `column_aware`, `structure` or `content_stream`, one span per text run,
     * unmerged, in drawing order), each with `text`, its boxes and `sequence`.
     *
     * @return list<array<string, mixed>>
     */
    public function spans(int $pageIndex, string $readingOrder = 'top_to_bottom'): array
    {
        $json = $this->bindings->pdfPageElementsJson($this->requireHandle(), $pageIndex, self::readingOrder($readingOrder));
        $spans = json_decode($json, true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($spans)) {
            throw new \UnexpectedValueException('the spans are not a JSON array');
        }
        return $spans;
    }

    /** One read of the C ABI's pdf_document_read_json, decoded (byte strings as base64). */
    private function documentRead(string $name, int $pageIndex, ?string $arg): mixed
    {
        return json_decode(
            $this->bindings->pdfDocumentReadJson($this->requireHandle(), $name, $pageIndex, $arg),
            true,
            512,
            JSON_THROW_ON_ERROR,
        );
    }

    /** The document information with the XMP metadata's precedence applied. */
    public function effectiveMetadata(): mixed
    {
        return $this->documentRead('effective_metadata', -1, null);
    }

    /** The trailer /ID pair as two base64 strings, or null. */
    public function fileIdentifier(): mixed
    {
        return $this->documentRead('file_identifier', -1, null);
    }

    /** The optional content properties (/OCProperties), or null. */
    public function optionalContent(): mixed
    {
        return $this->documentRead('optional_content', -1, null);
    }

    /** The catalog's additional actions (/AA) as [{event, action}]. */
    public function documentAdditionalActions(): mixed
    {
        return $this->documentRead('document_actions', -1, null);
    }

    /** The /Lock and /SV entries of each signature field. */
    public function signatureFieldConstraints(): mixed
    {
        return $this->documentRead('signature_field_constraints', -1, null);
    }

    /** The developer extensions the catalog declares (/Extensions). */
    public function pdfExtensions(): mixed
    {
        return $this->documentRead('extensions', -1, null);
    }

    /** The items of a portable collection. */
    public function collectionItems(): mixed
    {
        return $this->documentRead('collection_items', -1, null);
    }

    /** The alternate presentations (slide shows). */
    public function alternatePresentations(): mixed
    {
        return $this->documentRead('alternate_presentations', -1, null);
    }

    /** The related-files arrays (/RF) of the embedded files. */
    public function relatedFiles(): mixed
    {
        return $this->documentRead('related_files', -1, null);
    }

    /** The document-level JavaScript as [{name, script}]. */
    public function documentJavascript(): mixed
    {
        return $this->documentRead('document_javascript', -1, null);
    }

    /** The web capture information, or null. */
    public function webCapture(): mixed
    {
        return $this->documentRead('web_capture', -1, null);
    }

    /** The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions). */
    public function nameTree(string $tree): mixed
    {
        return $this->documentRead('name_tree', -1, $tree);
    }

    /** The structure element with this /ID, or null. */
    public function structureElementById(string $id): mixed
    {
        return $this->documentRead('structure_element', -1, $id);
    }

    /** The associated files (/AF) of a page, or of the document when no page is given. */
    public function associatedFiles(?int $pageIndex = null): mixed
    {
        return $this->documentRead('associated_files', $pageIndex ?? -1, null);
    }

    /** The page-piece data (/PieceInfo) of a page, or of the document when no page is given. */
    public function pieceInfo(?int $pageIndex = null): mixed
    {
        return $this->documentRead('piece_info', $pageIndex ?? -1, null);
    }

    /** The page's own XMP metadata, or null. */
    public function pageXmpMetadata(int $pageIndex): mixed
    {
        return $this->documentRead('xmp_metadata', $pageIndex, null);
    }

    /** The page's thumbnail as {width, height, png}, or null. */
    public function pageThumbnail(int $pageIndex): mixed
    {
        return $this->documentRead('thumbnail', $pageIndex, null);
    }

    /** The page's transition (/Trans), or null. */
    public function pageTransition(int $pageIndex): mixed
    {
        return $this->documentRead('transition', $pageIndex, null);
    }

    /** The page's user unit (/UserUnit, 1 when absent). */
    public function pageUserUnit(int $pageIndex): mixed
    {
        return $this->documentRead('user_unit', $pageIndex, null);
    }

    /** The page's tab order (/Tabs), or null. */
    public function pageTabOrder(int $pageIndex): mixed
    {
        return $this->documentRead('tab_order', $pageIndex, null);
    }

    /** The page's display duration in seconds (/Dur), or null. */
    public function pageDisplayDuration(int $pageIndex): mixed
    {
        return $this->documentRead('display_duration', $pageIndex, null);
    }

    /** The page's modification date (/LastModified), or null. */
    public function pageLastModified(int $pageIndex): mixed
    {
        return $this->documentRead('last_modified', $pageIndex, null);
    }

    /** The font descriptors of the page's fonts. */
    public function pageFontDescriptors(int $pageIndex): mixed
    {
        return $this->documentRead('font_descriptors', $pageIndex, null);
    }

    /** The page's viewports (/VP) and their measures. */
    public function pageViewports(int $pageIndex): mixed
    {
        return $this->documentRead('viewports', $pageIndex, null);
    }

    /** The page's separation information, or null. */
    public function separationInfo(int $pageIndex): mixed
    {
        return $this->documentRead('separation_info', $pageIndex, null);
    }

    /** The page's box colour information, or null. */
    public function pageBoxColorInfo(int $pageIndex): mixed
    {
        return $this->documentRead('box_color_info', $pageIndex, null);
    }

    /** The page's additional actions (/AA) as [{event, action}]. */
    public function pageAdditionalActions(int $pageIndex): mixed
    {
        return $this->documentRead('page_actions', $pageIndex, null);
    }

    /** The page's 3D annotations. */
    public function threeD(int $pageIndex): mixed
    {
        return $this->documentRead('three_d', $pageIndex, null);
    }

    /** The page's rich media annotations. */
    public function richMedia(int $pageIndex): mixed
    {
        return $this->documentRead('rich_media', $pageIndex, null);
    }

    // ───────────────────────── search ──────────────────────

    /**
     * Search the whole document for `$term`.
     *
     * Each match has its `bbox`, the union of its `span_boxes` (one box per
     * text run the match touches, so one per line), and `bbox_from_glyphs`
     * (false when a run kept its whole box because its glyph positions were
     * not recorded).
     *
     * @return array<int, array{page: int, text: string, bbox: array{x: float, y: float, width: float, height: float}, span_boxes: list<array{x: float, y: float, width: float, height: float}>, bbox_from_glyphs: bool}>
     */
    public function search(string $term, bool $caseSensitive = false): array
    {
        $resultsHandle = $this->bindings->pdfDocumentSearchAll($this->requireHandle(), $term, $caseSensitive);
        try {
            // One native call for the whole list.
            $ffi = Native::ffi();
            $err = Native::err();
            $json = $ffi->pdf_oxide_search_results_to_json($resultsHandle, \FFI::addr($err));
            Native::check($err, 'search', Native::isNull($json));
            return array_map(
                static fn(array $m): array => [
                    'page' => (int) $m['page'],
                    'text' => (string) $m['text'],
                    'bbox' => [
                        'x' => (float) $m['x'],
                        'y' => (float) $m['y'],
                        'width' => (float) $m['width'],
                        'height' => (float) $m['height'],
                    ],
                    'span_boxes' => array_map(
                        static fn(array $b): array => [
                            'x' => (float) $b['x'],
                            'y' => (float) $b['y'],
                            'width' => (float) $b['width'],
                            'height' => (float) $b['height'],
                        ],
                        $m['span_boxes'],
                    ),
                    'bbox_from_glyphs' => (bool) $m['bbox_from_glyphs'],
                ],
                self::decodeList((string) Native::takeString($json), 'search'),
            );
        } finally {
            $this->bindings->pdfOxideSearchResultFree($resultsHandle);
        }
    }

    /**
     * Build the search index for every page up front, instead of the
     * lazy per-page build {@see search()} otherwise does on first use.
     */
    public function prepareSearch(): void
    {
        $this->bindings->pdfDocumentPrepareSearch($this->requireHandle());
    }

    /**
     * Drop the cached search index, if any, freeing its memory.
     * {@see search()} rebuilds it lazily on next use.
     */
    public function clearSearchIndex(): void
    {
        $this->bindings->pdfDocumentClearSearchIndex($this->requireHandle());
    }

    // ─────────────────────── rendering ──────────────────────

    /**
     * Render a single page to PNG bytes at the supplied DPI.
     *
     * @throws InvalidStateException when the document has been closed
     */
    public function render(int $pageIndex, int $dpi = 150): string
    {
        $imageHandle = $this->bindings->pdfRenderPageZoom($this->requireHandle(), $pageIndex, $dpi / 72.0);
        try {
            return $this->bindings->pdfGetRenderedImageData($imageHandle);
        } finally {
            $this->bindings->pdfRenderedImageFree($imageHandle);
        }
    }

    /**
     * Render a single page with the full render-options surface plus
     * Optional-Content-Group (OCG) layer filtering.
     *
     * @param int $format 0 = PNG, 1 = JPEG
     * @param array{0: float, 1: float, 2: float, 3: float} $background RGBA, each 0.0..1.0
     * @param list<string> $excludedLayers OCG `/Name`s to suppress
     *
     * @throws InvalidStateException when the document has been closed
     */
    public function renderWithLayers(
        int $pageIndex,
        int $dpi = 150,
        int $format = 0,
        array $background = [1.0, 1.0, 1.0, 1.0],
        bool $transparent = false,
        bool $renderAnnotations = true,
        int $jpegQuality = 90,
        array $excludedLayers = []
    ): string {
        [$bgR, $bgG, $bgB, $bgA] = $background;
        $imageHandle = $this->bindings->pdfRenderPageWithOptionsEx(
            $this->requireHandle(),
            $pageIndex,
            $dpi,
            $format,
            $bgR,
            $bgG,
            $bgB,
            $bgA,
            $transparent ? 1 : 0,
            $renderAnnotations ? 1 : 0,
            $jpegQuality,
            $excludedLayers
        );
        try {
            return $this->bindings->pdfGetRenderedImageData($imageHandle);
        } finally {
            $this->bindings->pdfRenderedImageFree($imageHandle);
        }
    }

    // ───────────────────── page iteration ──────────────────

    /**
     * Get a lightweight view of a single page. The {@see PdfPage} is
     * invalidated when the parent document is closed.
     *
     * @throws \OutOfRangeException when `$index` is out of range
     */
    public function page(int $index): PdfPage
    {
        $n = $this->pageCount();
        if ($index < 0 || $index >= $n) {
            throw new \OutOfRangeException("page index {$index} out of range [0, {$n})");
        }
        return new PdfPage($this, $index);
    }

    /**
     * @return array<int, PdfPage> all pages (eager)
     */
    public function pages(): array
    {
        $n = $this->pageCount();
        $out = [];
        for ($i = 0; $i < $n; ++$i) {
            $out[] = new PdfPage($this, $i);
        }
        return $out;
    }

    /**
     * Lazy generator over pages. Prefer for large documents.
     *
     * @return \Generator<int, PdfPage>
     */
    public function pagesIter(): \Generator
    {
        $n = $this->pageCount();
        for ($i = 0; $i < $n; ++$i) {
            yield $i => new PdfPage($this, $i);
        }
    }

    // ────────────────────── lifecycle ──────────────────────

    /** @return bool true if the native handle is still live */
    public function isOpen(): bool
    {
        return $this->handle !== null;
    }

    /**
     * Free the native handle. Idempotent — calling more than once is
     * a no-op.
     */
    public function close(): void
    {
        if ($this->handle !== null) {
            $this->bindings->pdfDocumentFree($this->handle);
            $this->handle = null;
        }
    }

    /** Not copyable: a copy would free the same native handle again. */
    private function __clone() {}

    public function __destruct()
    {
        $this->close();
    }

    /**
     * @internal Accessor used by sibling classes (AutoExtractor,
     *           MarkdownConverter, PdfValidator, PdfPage) that need
     *           the raw handle to pass to their own FFI calls. Same
     *           precondition as the private `requireHandle()`.
     */
    public function getHandle(): CData
    {
        return $this->requireHandle();
    }

    /** @internal */
    public function getSourcePath(): ?string
    {
        return $this->sourcePath;
    }

    private function requireHandle(): CData
    {
        if ($this->handle === null) {
            throw new InvalidStateException('PdfDocument has been closed');
        }
        return $this->handle;
    }
}
