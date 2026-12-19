<?php

declare(strict_types=1);

namespace PdfOxide\FFI;

use FFI;
use FFI\CData;

/**
 * Type-safe wrappers for all FFI function calls.
 *
 * Provides a PHP interface to the Rust FFI layer.
 */
class FunctionBindings
{
    use Bindings\SearchBindings;
    use Bindings\SignatureBindings;
    use Bindings\ResultListBindings;
    use Bindings\RenderBindings;
    use Bindings\BarcodeBindings;
    use Bindings\OcrBindings;
    use Bindings\ComplianceBindings;
    use Bindings\CreationBindings;
    use Bindings\EditorBindings;
    use Bindings\DocumentBindings;

    private FFI $ffi;

    public function __construct()
    {
        $this->ffi = NativeLibrary::getInstance();
    }

    /**
     * Free bytes allocated by native code.
     */
    public function freeBytes(CData $ptr): void
    {
        $this->ffi->free_bytes($ptr);
    }

    /**
     * Get the FFI instance directly for advanced usage.
     *
     * @return FFI The FFI instance
     * @internal
     */
    public function getFfi(): FFI
    {
        return $this->ffi;
    }

    /**
     * Set the global content-stream operator cap.
     *
     * `limit < 0` restores the default (1,000,000); any non-negative value
     * (including 0) is used as the explicit cap. There is no error channel —
     * the call returns the previous cap (or -1 if the default was active).
     *
     * @param int $limit New per-stream operator cap (negative = restore default)
     * @return int The previous cap (-1 if the default was active)
     */
    public function pdfOxideSetMaxOpsPerStream(int $limit): int
    {
        return (int) $this->ffi->pdf_oxide_set_max_ops_per_stream($limit);
    }

    /**
     * Toggle the global U+FFFD preservation flag for the high-level
     * extract_text / extract_words / extract_spans accessors.
     *
     * `1` = preserve FFFD chars; `0` = filter (v0.3.54 default). There is no
     * error channel — the call returns the previous value as `0` or `1`.
     *
     * @param int $preserve 1 to preserve unmapped glyphs, 0 to filter them
     * @return int The previous flag value (0 or 1)
     */
    public function pdfOxideSetPreserveUnmappedGlyphs(int $preserve): int
    {
        return (int) $this->ffi->pdf_oxide_set_preserve_unmapped_glyphs($preserve);
    }
}
