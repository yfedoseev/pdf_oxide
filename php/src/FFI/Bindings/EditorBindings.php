<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * DocumentEditor open/free and redaction.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait EditorBindings
{
    // -------- Document editor open/free (correct ABI names) --------

    /**
     * Open a document for editing — returns a `DocumentEditor*` handle.
     *
     * NOTE: The scaffold's {@see self::pdfDocumentEditorOpen()} calls
     * a symbol named `pdf_document_editor_open` which does NOT exist
     * in the v0.3.55 C ABI. The correct symbol is bare
     * `document_editor_open`. This wrapper uses the right name.
     */
    public function documentEditorOpen(string $path): ?CData
    {
        $cPath = StringMarshaller::toCString($path);
        $errorCode = $this->ffi->new('int');
        try {
            $handle = $this->ffi->document_editor_open($cPath, FFI::addr($errorCode));
            ErrorHandler::check($errorCode->cdata, 'document_editor_open', ['path' => $path]);
            return $handle;
        } finally {
            unset($cPath);
        }
    }

    /** Free a `DocumentEditor*` handle. */
    public function documentEditorFree(CData $editor): void
    {
        $this->ffi->document_editor_free($editor);
    }

    // -------- Destructive redaction (v0.3.50) --------

    /**
     * Mark a rectangle for destructive redaction on the given page.
     * Coordinates are PDF points; color is the fill that replaces
     * the redacted region after {@see pdfRedactionApply()}.
     */
    public function pdfRedactionAdd(
        CData $editor,
        int $page,
        float $x1,
        float $y1,
        float $x2,
        float $y2,
        float $r = 0.0,
        float $g = 0.0,
        float $b = 0.0
    ): int {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->pdf_redaction_add(
            $editor,
            $page,
            $x1,
            $y1,
            $x2,
            $y2,
            $r,
            $g,
            $b,
            FFI::addr($errorCode)
        );
        ErrorHandler::check($errorCode->cdata, 'pdf_redaction_add', ['page' => $page]);
        return (int) $result;
    }

    /**
     * Number of pending redaction marks on a page.
     */
    public function pdfRedactionCount(CData $editor, int $page): int
    {
        $errorCode = $this->ffi->new('int');
        $n = $this->ffi->pdf_redaction_count($editor, $page, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_redaction_count', ['page' => $page]);
        return (int) $n;
    }

    /**
     * Apply all pending redactions destructively (byte-level scrub).
     * SECURITY OP: throws RedactionException on any non-zero error_code
     * — never silently swallows.
     */
    public function pdfRedactionApply(
        CData $editor,
        bool $scrubMetadata = true,
        float $r = 0.0,
        float $g = 0.0,
        float $b = 0.0
    ): int {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->pdf_redaction_apply(
            $editor,
            $scrubMetadata,
            $r,
            $g,
            $b,
            FFI::addr($errorCode)
        );
        ErrorHandler::check($errorCode->cdata, 'pdf_redaction_apply');
        return (int) $result;
    }

    /**
     * Destructively wipe all document metadata (Info dict, XMP, etc.).
     * Independent of any pending rect redactions.
     */
    public function pdfRedactionScrubMetadata(CData $editor): int
    {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->pdf_redaction_scrub_metadata($editor, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_redaction_scrub_metadata');
        return (int) $result;
    }

    /**
     * Apply redactions for a single page only (granular variant).
     */
    public function documentEditorApplyPageRedactions(CData $editor, int $page): int
    {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->document_editor_apply_page_redactions(
            $editor,
            $page,
            FFI::addr($errorCode)
        );
        ErrorHandler::check($errorCode->cdata, 'document_editor_apply_page_redactions', ['page' => $page]);
        return (int) $result;
    }

    /**
     * Apply redactions across every marked page.
     */
    public function documentEditorApplyAllRedactions(CData $editor): int
    {
        $errorCode = $this->ffi->new('int');
        $result = $this->ffi->document_editor_apply_all_redactions($editor, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'document_editor_apply_all_redactions');
        return (int) $result;
    }
}
