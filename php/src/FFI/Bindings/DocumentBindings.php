<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\Native;
use PdfOxide\FFI\StringMarshaller;

/**
 * PdfDocument open, metadata, extraction and conversion.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait DocumentBindings
{
    /**
     * Open a PDF document.
     *
     * @param string $path Path to the PDF file
     * @return CData|null Document handle or null on error
     */
    public function pdfDocumentOpen(string $path): ?CData
    {
        $cPath = StringMarshaller::toCString($path);
        $errorCode = $this->ffi->new('int');

        try {
            $handle = $this->ffi->pdf_document_open($cPath, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_document_open', ['path' => $path]);
            return $handle;
        } finally {
            unset($cPath);
        }
    }

    /**
     * Open a document from an in-memory byte string. The library copies the
     * bytes, so the buffer is released when this call returns.
     *
     * @return CData|null Document handle or null on error
     */
    public function pdfDocumentOpenFromBytes(string $bytes): ?CData
    {
        $length = strlen($bytes);
        $buffer = $this->ffi->new('uint8_t[' . ($length > 0 ? $length : 1) . ']');
        if ($length > 0) {
            FFI::memcpy($buffer, $bytes, $length);
        }
        $errorCode = $this->ffi->new('int');

        $handle = $this->ffi->pdf_document_open_from_bytes(
            $this->ffi->cast('uint8_t*', $buffer),
            $length,
            FFI::addr($errorCode)
        );
        ErrorHandler::check($errorCode->cdata, 'pdf_document_open_from_bytes');
        return $handle;
    }

    /**
     * Free a document handle.
     *
     * @param CData $handle The document handle to free
     */
    public function pdfDocumentFree(CData $handle): void
    {
        $this->ffi->pdf_document_free($handle);
    }

    /**
     * Get PDF version.
     *
     * @param CData $handle The document handle
     * @return array [major, minor] version numbers
     */
    public function pdfDocumentGetVersion(CData $handle): array
    {
        $major = $this->ffi->new('uint8_t');
        $minor = $this->ffi->new('uint8_t');

        $this->ffi->pdf_document_get_version($handle, FFI::addr($major), FFI::addr($minor));

        return [
            'major' => (int) $major->cdata,
            'minor' => (int) $minor->cdata,
        ];
    }

    /**
     * Get page count.
     *
     * @param CData $handle The document handle
     * @return int Number of pages
     */
    public function pdfDocumentGetPageCount(CData $handle): int
    {
        $errorCode = $this->ffi->new('int');
        $count = $this->ffi->pdf_document_get_page_count($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_page_count');
        return (int) $count;
    }

    /**
     * Get the document information dictionary (/Info) as a JSON object.
     *
     * @param CData $handle The document handle
     * @return string JSON object; absent entries are null
     */
    public function pdfDocumentGetInfoJson(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_get_info_json($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_info_json');
        return StringMarshaller::fromCString($json);
    }

    /**
     * Get the catalog's viewer settings as a JSON object.
     *
     * @param CData $handle The document handle
     * @return string JSON object
     */
    public function pdfDocumentGetViewerSettings(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_get_viewer_settings($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_viewer_settings');
        return StringMarshaller::fromCString($json);
    }

    /**
     * Get the catalog's /OpenAction as JSON (`null` when it has none).
     *
     * @param CData $handle The document handle
     * @return string JSON object, or the JSON literal null
     */
    public function pdfDocumentGetOpenAction(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_get_open_action($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_open_action');
        return StringMarshaller::fromCString($json);
    }

    /**
     * One read of `pdf_document_read_json` as JSON text.
     *
     * @param CData $handle The document handle
     * @param string $name The read's name
     * @param int $pageIndex A page index, or -1 for a document read
     * @param string|null $arg The tree key or element /ID, or null
     */
    public function pdfDocumentReadJson(CData $handle, string $name, int $pageIndex, ?string $arg): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_read_json($handle, Native::text($name), $pageIndex, Native::text($arg), FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_read_json', ['read' => $name]);
        return StringMarshaller::fromCString($json);
    }

    /**
     * One `_with_options` conversion: `$kind` is `markdown`, `html` or
     * `plain_text`; a null page converts every page.
     */
    public function pdfDocumentConvertWithOptions(CData $handle, string $kind, ?int $pageIndex, string $optionsJson): string
    {
        if (!in_array($kind, ['markdown', 'html', 'plain_text'], true)) {
            throw new \InvalidArgumentException("unknown conversion {$kind}");
        }
        $errorCode = $this->ffi->new('int');
        if ($pageIndex === null) {
            $fn = "pdf_document_to_{$kind}_all_with_options";
            $text = $this->ffi->$fn($handle, $optionsJson, FFI::addr($errorCode));
        } else {
            $fn = "pdf_document_to_{$kind}_with_options";
            $text = $this->ffi->$fn($handle, $pageIndex, $optionsJson, FFI::addr($errorCode));
        }
        ErrorHandler::check($errorCode->cdata, $fn);
        return StringMarshaller::fromCString($text);
    }

    /**
     * The text spans of a page in a reading order (the C ABI's
     * PDF_READING_ORDER_* value) as the elements JSON.
     */
    public function pdfPageElementsJson(CData $handle, int $pageIndex, int $readingOrder): string
    {
        $errorCode = $this->ffi->new('int');
        $list = $this->ffi->pdf_page_get_elements_with_reading_order($handle, $pageIndex, $readingOrder, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_page_get_elements_with_reading_order', ['page' => $pageIndex]);
        try {
            $json = $this->ffi->pdf_oxide_elements_to_json($list, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_oxide_elements_to_json');
            return StringMarshaller::fromCString($json);
        } finally {
            $this->ffi->pdf_oxide_elements_free($list);
        }
    }

    /**
     * The characters of a page in a reading order, each with its box, font,
     * metrics, sequence and declared font metrics; read without the fonts'
     * `/ToUnicode` when `$useToUnicode` is false.
     *
     * @return list<array<string, mixed>>
     */
    public function pdfDocumentExtractCharsWithOptions(CData $handle, int $pageIndex, int $readingOrder, bool $useToUnicode): array
    {
        $errorCode = $this->ffi->new('int');
        $list = $this->ffi->pdf_document_extract_chars_with_options($handle, $pageIndex, $readingOrder, $useToUnicode, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_extract_chars_with_options', ['page' => $pageIndex]);
        try {
            // One native call for the whole list; the font names are
            // borrowed from it until it is freed.
            [$records, $count] = \PdfOxide\FFI\Native::records('pdf_oxide_char_list_records', $list, 'pdf_oxide_char_list_records');
            $chars = [];
            $floats = static function (CData $a, int $n): array {
                $out = [];
                for ($k = 0; $k < $n; $k++) {
                    $out[] = $a[$k];
                }
                return $out;
            };
            for ($i = 0; $i < $count; $i++) {
                $r = $records[$i];
                $chars[] = [
                    'char' => $r->character,
                    'bbox' => ['x' => $r->x, 'y' => $r->y, 'width' => $r->width, 'height' => $r->height],
                    'font_name' => (string) \PdfOxide\FFI\Native::borrowedString($r->font_name),
                    'font_size' => $r->font_size,
                    'synthetic' => $r->synthetic !== 0,
                    'ascent' => $r->ascent,
                    'descent' => $r->descent,
                    'rendered_advance' => $r->rendered_advance,
                    'sequence' => $r->sequence,
                    'matrix' => $r->has_matrix !== 0 ? $floats($r->matrix, 6) : null,
                    'font_ascent' => $r->has_font_ascent !== 0 ? $r->font_ascent : null,
                    'font_descent' => $r->has_font_descent !== 0 ? $r->font_descent : null,
                    'color' => $floats($r->color, 3),
                    'stroke_color' => $r->has_stroke_color !== 0 ? $floats($r->stroke_color, 3) : null,
                    'render_mode' => $r->render_mode,
                ];
            }
            return $chars;
        } finally {
            $this->ffi->pdf_oxide_char_list_free($list);
        }
    }

    /**
     * Check if document has structure tree.
     *
     * @param CData $handle The document handle
     * @return bool True if document has structure tree
     */
    public function pdfDocumentHasStructureTree(CData $handle): bool
    {
        return (bool) $this->ffi->pdf_document_has_structure_tree($handle);
    }

    /**
     * Extract text from a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return string Extracted text
     */
    public function pdfDocumentExtractText(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $text = $this->ffi->pdf_document_extract_text($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_extract_text', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($text);
    }

    /**
     * Extract structured page layout as a JSON string.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return string Serialized StructuredPage JSON
     */
    public function pdfDocumentExtractStructuredToJson(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_extract_structured_to_json($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_extract_structured_to_json', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($json);
    }

    /**
     * Convert page to Markdown.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return string Markdown text
     */
    public function pdfDocumentToMarkdown(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $markdown = $this->ffi->pdf_document_to_markdown($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_markdown', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($markdown);
    }

    /**
     * Convert entire document to Markdown.
     *
     * @param CData $handle The document handle
     * @return string Markdown text
     */
    public function pdfDocumentToMarkdownAll(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $markdown = $this->ffi->pdf_document_to_markdown_all($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_markdown_all');
        return StringMarshaller::fromCString($markdown);
    }

    /**
     * Convert page to HTML.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return string HTML content
     */
    public function pdfDocumentToHtml(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $html = $this->ffi->pdf_document_to_html($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_html', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($html);
    }

    /**
     * Convert page to plain text.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return string Plain text
     */
    public function pdfDocumentToPlainText(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $text = $this->ffi->pdf_document_to_plain_text($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_plain_text', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($text);
    }

    /**
     * Get embedded fonts from a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return CData Font list handle
     */
    public function pdfDocumentGetEmbeddedFonts(CData $handle, int $pageIndex): CData
    {
        $errorCode = $this->ffi->new('int');
        $fonts = $this->ffi->pdf_document_get_embedded_fonts($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_embedded_fonts', ['page' => $pageIndex]);
        return $fonts;
    }

    /**
     * Get embedded images from a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return CData Image list handle
     */
    public function pdfDocumentGetEmbeddedImages(CData $handle, int $pageIndex): CData
    {
        $errorCode = $this->ffi->new('int');
        $images = $this->ffi->pdf_document_get_embedded_images($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_embedded_images', ['page' => $pageIndex]);
        return $images;
    }

    /**
     * Check if document is encrypted.
     */
    public function pdfDocumentIsEncrypted(CData $handle): bool
    {
        return (bool) $this->ffi->pdf_document_is_encrypted($handle);
    }

    /**
     * Try a password against the document's encryption. True when it
     * is accepted; the native error code is raised, not dropped.
     */
    public function pdfDocumentAuthenticate(CData $handle, string $password): bool
    {
        $cPassword = StringMarshaller::toCString($password);
        $errorCode = $this->ffi->new('int');

        try {
            $accepted = (bool) $this->ffi->pdf_document_authenticate($handle, $cPassword, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_document_authenticate');
            return $accepted;
        } finally {
            unset($cPassword);
        }
    }

    /**
     * Get page width in user units.
     *
     * <p>The cdylib has no "page handle" concept — width/height live
     * on the document and are indexed by page number. The pre-v0.3.55
     * PHP wrapper took a {@code $pageHandle} and passed it as if it
     * were a {@code PdfDocument*}; the two missing args were read as
     * register garbage.
     */
    public function pdfPageGetWidth(CData $docHandle, int $pageIndex): float
    {
        // C: float pdf_page_get_width(const PdfDocument *handle, int32_t page_index, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $width = $this->ffi->pdf_page_get_width($docHandle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_page_get_width');
        return (float) $width;
    }

    /**
     * Get page height in user units.
     */
    public function pdfPageGetHeight(CData $docHandle, int $pageIndex): float
    {
        $errorCode = $this->ffi->new('int32_t');
        $height = $this->ffi->pdf_page_get_height($docHandle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_page_get_height');
        return (float) $height;
    }

    // Phase 6 / v0.3.50-v0.3.54 bindings — see
    // docs/releases/plans/v0.3.55/feature-php-binding.md §6.
    // Every wrapper below calls a symbol that EXISTS in
    // php/include/pdf_oxide.h (verified at scaffold time);
    // callers must hold the corresponding handle's lifetime.

    // -------- Auto-extraction (v0.3.51) --------

    /**
     * Cheap per-page text-vs-OCR classification → JSON envelope.
     * Caller `json_decode`s the returned string.
     */
    public function pdfDocumentClassifyPage(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_classify_page($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_classify_page', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($json);
    }

    /**
     * Whole-document classification → JSON
     * (per-page kinds + `pages_needing_ocr`).
     */
    public function pdfDocumentClassifyDocument(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_classify_document($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_classify_document');
        return StringMarshaller::fromCString($json);
    }

    /**
     * The document's structured diagnostics as a raw JSON array
     * (`"[]"` when there are none). Non-destructive: a later call returns
     * the same entries plus any raised since. Each entry's `category` is an
     * open-ended snake_case token — tolerate tokens you do not know.
     */
    public function pdfDocumentStructuredWarnings(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_structured_warnings($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_structured_warnings');
        return StringMarshaller::fromCString($json);
    }

    /**
     * As `pdfDocumentStructuredWarnings`, but drains: the returned entries
     * are removed, so a batch pipeline can read per document without the
     * sink growing across the run.
     */
    public function pdfDocumentTakeStructuredWarnings(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_take_structured_warnings($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_take_structured_warnings');
        return StringMarshaller::fromCString($json);
    }

    /**
     * One-shot auto text extraction — auto-routes text vs OCR
     * with graceful native fallback. Never returns the opaque OCR
     * error; per spec the fallback is logged + reflected in the
     * caller's ExtractReason.
     */
    public function pdfDocumentExtractTextAuto(CData $handle, int $pageIndex): string
    {
        $errorCode = $this->ffi->new('int');
        $text = $this->ffi->pdf_document_extract_text_auto($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_extract_text_auto', ['page' => $pageIndex]);
        return StringMarshaller::fromCString($text);
    }

    /**
     * Rich per-page extraction → JSON `PageExtraction`
     * (per-region bbox + typed reason; never bare-empty). `$optionsJson`
     * is `{}`-tolerant `AutoExtractOptions`; empty / null → defaults.
     */
    public function pdfDocumentExtractPageAuto(CData $handle, int $pageIndex, ?string $optionsJson = null): string
    {
        $errorCode = $this->ffi->new('int');
        $cOpts = StringMarshaller::toCString($optionsJson ?? '{}');
        try {
            $json = $this->ffi->pdf_document_extract_page_auto(
                $handle,
                $pageIndex,
                $cOpts,
                FFI::addr($errorCode)
            );
            ErrorHandler::check($errorCode->cdata, 'pdf_document_extract_page_auto', ['page' => $pageIndex]);
            return StringMarshaller::fromCString($json);
        } finally {
            unset($cOpts);
        }
    }

    // -------- Office converter (v0.3.48) --------

    /**
     * Open a PDF document from raw DOCX bytes (converts in-memory).
     */
    public function pdfDocumentOpenFromDocxBytes(string $data): ?CData
    {
        $errorCode = $this->ffi->new('int');
        $len = strlen($data);
        $buf = $this->ffi->new('uint8_t[' . ($len > 0 ? $len : 1) . ']', false);
        if ($len > 0) {
            FFI::memcpy($buf, $data, $len);
        }
        try {
            $handle = $this->ffi->pdf_document_open_from_docx_bytes(
                $this->ffi->cast('uint8_t*', $buf),
                $len,
                FFI::addr($errorCode)
            );
            ErrorHandler::check($errorCode->cdata, 'pdf_document_open_from_docx_bytes');
            return $handle;
        } finally {
            FFI::free($buf);
        }
    }

    public function pdfDocumentOpenFromPptxBytes(string $data): ?CData
    {
        $errorCode = $this->ffi->new('int');
        $len = strlen($data);
        $buf = $this->ffi->new('uint8_t[' . ($len > 0 ? $len : 1) . ']', false);
        if ($len > 0) {
            FFI::memcpy($buf, $data, $len);
        }
        try {
            $handle = $this->ffi->pdf_document_open_from_pptx_bytes(
                $this->ffi->cast('uint8_t*', $buf),
                $len,
                FFI::addr($errorCode)
            );
            ErrorHandler::check($errorCode->cdata, 'pdf_document_open_from_pptx_bytes');
            return $handle;
        } finally {
            FFI::free($buf);
        }
    }

    public function pdfDocumentOpenFromXlsxBytes(string $data): ?CData
    {
        $errorCode = $this->ffi->new('int');
        $len = strlen($data);
        $buf = $this->ffi->new('uint8_t[' . ($len > 0 ? $len : 1) . ']', false);
        if ($len > 0) {
            FFI::memcpy($buf, $data, $len);
        }
        try {
            $handle = $this->ffi->pdf_document_open_from_xlsx_bytes(
                $this->ffi->cast('uint8_t*', $buf),
                $len,
                FFI::addr($errorCode)
            );
            ErrorHandler::check($errorCode->cdata, 'pdf_document_open_from_xlsx_bytes');
            return $handle;
        } finally {
            FFI::free($buf);
        }
    }

    /**
     * Export the PDF as DOCX bytes (forward conversion).
     */
    public function pdfDocumentToDocxBytes(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $outLen = $this->ffi->new('size_t');
        $out = $this->ffi->pdf_document_to_docx($handle, FFI::addr($outLen), FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_docx');
        $length = (int) $outLen->cdata;
        $bytes = FFI::string($out, $length);
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $out));
        return $bytes;
    }

    public function pdfDocumentToPptxBytes(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $outLen = $this->ffi->new('size_t');
        $out = $this->ffi->pdf_document_to_pptx($handle, FFI::addr($outLen), FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_pptx');
        $length = (int) $outLen->cdata;
        $bytes = FFI::string($out, $length);
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $out));
        return $bytes;
    }

    public function pdfDocumentToXlsxBytes(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $outLen = $this->ffi->new('size_t');
        $out = $this->ffi->pdf_document_to_xlsx($handle, FFI::addr($outLen), FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_to_xlsx');
        $length = (int) $outLen->cdata;
        $bytes = FFI::string($out, $length);
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $out));
        return $bytes;
    }

    // -------- Split by bookmarks (v0.3.50) --------

    /**
     * Plan a split by outline bookmarks. Returns a JSON envelope the
     * caller can feed to the binding-side splitter; native side does
     * the planning only (per the v0.3.50 design — keep the cdylib
     * lean).
     *
     * `$optionsJson` is a JSON object: `{ "min_level": 1, "max_level": 2 }`.
     * `null` / empty → defaults.
     */
    public function pdfDocumentPlanSplitByBookmarks(CData $handle, ?string $optionsJson = null): string
    {
        $errorCode = $this->ffi->new('int');
        $cOpts = StringMarshaller::toCString($optionsJson ?? '{}');
        try {
            $json = $this->ffi->pdf_document_plan_split_by_bookmarks(
                $handle,
                $cOpts,
                FFI::addr($errorCode)
            );
            ErrorHandler::check($errorCode->cdata, 'pdf_document_plan_split_by_bookmarks');
            return StringMarshaller::fromCString($json);
        } finally {
            unset($cOpts);
        }
    }

    /**
     * Real outline accessor — returns the full bookmark tree as a JSON
     * array of `{title, dest, children}` records.
     *
     * Replaces the pre-v0.3.55 scaffold's `pdfDocumentGetOutlineCount`
     * / `_Title` / `_Page` / `_Level` family, none of which exist in
     * the real C ABI. Always returns valid JSON (possibly `[]`) — the
     * native side promotes outline-read errors to an empty array.
     */
    public function pdfDocumentGetOutline(CData $handle): string
    {
        $errorCode = $this->ffi->new('int');
        $json = $this->ffi->pdf_document_get_outline($handle, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_document_get_outline');
        return StringMarshaller::fromCString($json);
    }

    /**
     * Extract words from a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return CData Word list handle (free with {@see pdfOxideWordListFree})
     */
    public function pdfDocumentExtractWords(CData $handle, int $pageIndex): CData
    {
        $errorCode = $this->ffi->new('int32_t');
        $words = $this->ffi->pdf_document_extract_words($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_extract_words', ['page' => $pageIndex]);
        return $words;
    }

    /**
     * Extract vector paths from a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @return CData Path list handle (free with {@see pdfOxidePathListFree})
     */
    public function pdfDocumentExtractPaths(CData $handle, int $pageIndex): CData
    {
        $errorCode = $this->ffi->new('int32_t');
        $paths = $this->ffi->pdf_document_extract_paths($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_document_extract_paths', ['page' => $pageIndex]);
        return $paths;
    }
}
