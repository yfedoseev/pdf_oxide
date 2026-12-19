<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * Creating documents: Pdf from Markdown/HTML/text, page builder extras.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait CreationBindings
{
    /**
     * Create PDF from Markdown content.
     */
    public function pdfFromMarkdown(string $markdown): ?CData
    {
        $cMarkdown = StringMarshaller::toCString($markdown);
        $errorCode = $this->ffi->new('int');

        try {
            $handle = $this->ffi->pdf_from_markdown($cMarkdown, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_from_markdown');
            return $handle;
        } finally {
            unset($cMarkdown, $errorCode);
        }
    }

    /**
     * Create PDF from HTML content.
     */
    public function pdfFromHtml(string $html): ?CData
    {
        $cHtml = StringMarshaller::toCString($html);
        $errorCode = $this->ffi->new('int');

        try {
            $handle = $this->ffi->pdf_from_html($cHtml, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_from_html');
            return $handle;
        } finally {
            unset($cHtml, $errorCode);
        }
    }

    /**
     * Create PDF from plain text.
     */
    public function pdfFromText(string $text): ?CData
    {
        $cText = StringMarshaller::toCString($text);
        $errorCode = $this->ffi->new('int');

        try {
            $handle = $this->ffi->pdf_from_text($cText, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_from_text');
            return $handle;
        } finally {
            unset($cText, $errorCode);
        }
    }

    /**
     * Save PDF to file.
     */
    public function pdfSave(CData $handle, string $path): void
    {
        $cPath = StringMarshaller::toCString($path);
        $errorCode = $this->ffi->new('int');

        try {
            $this->ffi->pdf_save($handle, $cPath, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_save', ['path' => $path]);
        } finally {
            unset($cPath, $errorCode);
        }
    }

    /**
     * Save PDF to bytes.
     *
     * <p>C: {@code uint8_t *pdf_save_to_bytes(Pdf *handle,
     * uintptr_t *data_len, int32_t *err)} — the buffer is the RETURN
     * VALUE, with the length written through {@code *data_len}. The
     * pre-v0.3.55 wrapper modelled a phantom {@code char**}
     * out-parameter that doesn't exist in the C ABI; reading
     * {@code $outputPtr->cdata} after the call read uninitialised
     * memory because the cdylib never wrote there. {@see \PdfOxide\Pdf::save}
     * already calls the C symbol directly and correctly — this
     * wrapper now uses the same shape so it can be a drop-in.
     */
    public function pdfSaveToBytes(CData $handle): string
    {
        $outputLen = $this->ffi->new('int32_t');
        $errorCode = $this->ffi->new('int32_t');

        $ptr = $this->ffi->pdf_save_to_bytes(
            $handle,
            FFI::addr($outputLen),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_save_to_bytes');

        $len = (int) $outputLen->cdata;
        if ($ptr === null || $len === 0) {
            return '';
        }
        $bytes = FFI::string($ptr, $len);
        // Owned uint8_t* — free via the cdylib's free_bytes.
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $ptr));
        return $bytes;
    }

    /**
     * Get page count from PDF handle.
     */
    public function pdfGetPageCount(CData $handle): int
    {
        $errorCode = $this->ffi->new('int');
        try {
            $count = (int) $this->ffi->pdf_get_page_count($handle, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_get_page_count');
            return $count;
        } finally {
            unset($errorCode);
        }
    }

    /**
     * Free PDF handle.
     */
    public function pdfFree(CData $handle): void
    {
        $this->ffi->pdf_free($handle);
    }

    // -------- Watermark / stamp builder ops --------

    /**
     * Append a watermark with custom text to the current page-builder.
     */
    public function pdfPageBuilderWatermark(CData $pageBuilder, string $text): int
    {
        $errorCode = $this->ffi->new('int');
        $cText = StringMarshaller::toCString($text);
        try {
            $result = $this->ffi->pdf_page_builder_watermark($pageBuilder, $cText, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'pdf_page_builder_watermark');
            return (int) $result;
        } finally {
            unset($cText);
        }
    }

    /** "CONFIDENTIAL" preset watermark. */
    public function pdfPageBuilderWatermarkConfidential(CData $pageBuilder): int
    {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->pdf_page_builder_watermark_confidential($pageBuilder, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_page_builder_watermark_confidential');
        return (int) $result;
    }

    /** "DRAFT" preset watermark. */
    public function pdfPageBuilderWatermarkDraft(CData $pageBuilder): int
    {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->pdf_page_builder_watermark_draft($pageBuilder, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_page_builder_watermark_draft');
        return (int) $result;
    }
}
