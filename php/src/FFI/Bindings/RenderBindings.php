<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * Page rendering and rendered-image handles.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait RenderBindings
{
    /**
     * Render a page to an image.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param CData|null $options Rendering options (NULL for defaults)
     * @return CData Image handle
     */
    public function pdfRenderPage(CData $handle, int $pageIndex, ?CData $options = null): CData
    {
        $errorCode = $this->ffi->new('int');
        $imageHandle = $this->ffi->pdf_render_page($handle, $pageIndex, $options, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_render_page');
        return $imageHandle;
    }

    /**
     * Render a page region (crop).
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param float $x Crop region X coordinate
     * @param float $y Crop region Y coordinate
     * @param float $width Crop region width
     * @param float $height Crop region height
     * @param CData|null $options Rendering options
     * @return CData Image handle
     */
    public function pdfRenderPageRegion(CData $handle, int $pageIndex, float $x, float $y, float $width, float $height, ?CData $options = null): CData
    {
        $errorCode = $this->ffi->new('int');
        $imageHandle = $this->ffi->pdf_render_page_region($handle, $pageIndex, $x, $y, $width, $height, $options, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_render_page_region');
        return $imageHandle;
    }

    /**
     * Render a page with zoom.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param float $zoomLevel Zoom level (1.0 = 100%)
     * @param CData|null $options Rendering options
     * @return CData Image handle
     */
    public function pdfRenderPageZoom(CData $handle, int $pageIndex, float $zoomLevel, ?CData $options = null): CData
    {
        $errorCode = $this->ffi->new('int');
        $imageHandle = $this->ffi->pdf_render_page_zoom($handle, $pageIndex, $zoomLevel, $options, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_render_page_zoom');
        return $imageHandle;
    }

    /**
     * Render a page fitted to specific dimensions.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param int $fitWidth Target width in pixels
     * @param int $fitHeight Target height in pixels
     * @param CData|null $options Rendering options
     * @return CData Image handle
     */
    public function pdfRenderPageFit(CData $handle, int $pageIndex, int $fitWidth, int $fitHeight, ?CData $options = null): CData
    {
        $errorCode = $this->ffi->new('int');
        $imageHandle = $this->ffi->pdf_render_page_fit($handle, $pageIndex, $fitWidth, $fitHeight, $options, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_render_page_fit');
        return $imageHandle;
    }

    /**
     * Render a page thumbnail.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param int $maxSize Maximum width/height in pixels
     * @param CData|null $options Rendering options
     * @return CData Image handle
     */
    public function pdfRenderPageThumbnail(CData $handle, int $pageIndex, int $maxSize, ?CData $options = null): CData
    {
        $errorCode = $this->ffi->new('int');
        $imageHandle = $this->ffi->pdf_render_page_thumbnail($handle, $pageIndex, $maxSize, $options, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_render_page_thumbnail');
        return $imageHandle;
    }

    /**
     * Free rendered image.
     *
     * @param CData $imageHandle The image handle
     */
    public function pdfRenderedImageFree(CData $imageHandle): void
    {
        $this->ffi->pdf_rendered_image_free($imageHandle);
    }

    /**
     * Get the encoded image bytes (PNG or JPEG, per the format the image
     * was rendered with) from a rendered-image handle.
     *
     * @param CData $imageHandle The image handle (from pdfRenderPage*)
     * @return string Encoded image binary data
     */
    public function pdfGetRenderedImageData(CData $imageHandle): string
    {
        // C: uint8_t *pdf_get_rendered_image_data(const FfiRenderedImage *img,
        //        int32_t *data_len, int32_t *error_code)
        $dataLen = $this->ffi->new('int32_t');
        $errorCode = $this->ffi->new('int32_t');
        $dataPtr = $this->ffi->pdf_get_rendered_image_data(
            $imageHandle,
            FFI::addr($dataLen),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_get_rendered_image_data');
        if ($dataPtr === null) {
            return '';
        }
        $bytes = FFI::string($dataPtr, (int) $dataLen->cdata);
        // Caller-owned buffer — must free.
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $dataPtr));
        return $bytes;
    }

    /**
     * Estimate rendering time for a page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Zero-based page index
     * @param CData|null $options Rendering options
     * @return int Estimated time in milliseconds
     * @throws \PdfOxide\Exceptions\UnsupportedException Always: the library computes no estimate.
     * @deprecated The library computes no estimate, so this always throws. Removed in 0.4.0.
     */
    public function pdfEstimateRenderTime(CData $handle, int $pageIndex, ?CData $options = null): int
    {
        // C: int32_t pdf_estimate_render_time(const void *_doc,
        //                                     int32_t _page_index,
        //                                     int32_t *error_code)
        // The underscore-prefixed params signal Rust phantoms — the
        // function is a stub. Pre-fix passed `$options` (a CData
        // pointer) into the *err slot, so the cdylib wrote the error
        // code through wherever `$options` pointed. Pass a proper
        // err buffer here; `$options` retained on the wrapper API for
        // forward-compat once the cdylib implementation lands.
        $errorCode = $this->ffi->new('int32_t');
        unset($options);
        $estimate = $this->ffi->pdf_estimate_render_time($handle, $pageIndex, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_estimate_render_time');
        return (int) $estimate;
    }

    /**
     * Render a page with the full RenderOptions surface plus OCG layer
     * filtering.
     *
     * `$excludedLayers` is a list of Optional Content Group `/Name`s to
     * suppress; pass an empty array to disable filtering (matching
     * {@see pdfRenderPage} behaviour).
     *
     * @param CData       $handle               The document handle
     * @param int         $pageIndex            Zero-based page index
     * @param int         $dpi                  Render resolution
     * @param int         $format               0=PNG, 1=JPEG
     * @param float       $bgR                  Background red   (0.0..=1.0)
     * @param float       $bgG                  Background green (0.0..=1.0)
     * @param float       $bgB                  Background blue  (0.0..=1.0)
     * @param float       $bgA                  Background alpha (0.0..=1.0)
     * @param int         $transparentBackground 1 to drop the fill entirely
     * @param int         $renderAnnotations    1 to render annotations
     * @param int         $jpegQuality          JPEG quality (when format=1)
     * @param list<string> $excludedLayers      OCG `/Name`s to suppress
     * @return CData Image handle
     */
    public function pdfRenderPageWithOptionsEx(
        CData $handle,
        int $pageIndex,
        int $dpi,
        int $format,
        float $bgR,
        float $bgG,
        float $bgB,
        float $bgA,
        int $transparentBackground,
        int $renderAnnotations,
        int $jpegQuality,
        array $excludedLayers = []
    ): CData {
        $errorCode = $this->ffi->new('int32_t');

        $count = count($excludedLayers);
        $layersPtr = null;
        $cStrings = [];
        if ($count > 0) {
            // Build a `const char *const *` — an array of NUL-terminated
            // C strings. Retain the per-string CData in $cStrings so they
            // outlive the native call.
            $arr = $this->ffi->new("char*[{$count}]");
            $i = 0;
            foreach ($excludedLayers as $name) {
                $cStr = StringMarshaller::toCString((string) $name);
                $cStrings[] = $cStr;
                $arr[$i] = $this->ffi->cast('char*', FFI::addr($cStr));
                $i++;
            }
            $layersPtr = $this->ffi->cast('char**', FFI::addr($arr));
        }

        try {
            $imageHandle = $this->ffi->pdf_render_page_with_options_ex(
                $handle,
                $pageIndex,
                $dpi,
                $format,
                $bgR,
                $bgG,
                $bgB,
                $bgA,
                $transparentBackground,
                $renderAnnotations,
                $jpegQuality,
                $layersPtr,
                $count,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_render_page_with_options_ex');
            return $imageHandle;
        } finally {
            unset($cStrings);
        }
    }
}
