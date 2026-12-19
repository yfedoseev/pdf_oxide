<?php

declare(strict_types=1);

namespace PdfOxide\FFI\Bindings;

use FFI;
use FFI\CData;
use PdfOxide\FFI\ErrorHandler;
use PdfOxide\FFI\StringMarshaller;

/**
 * Barcode and QR code generation.
 *
 * Part of {@see \PdfOxide\FFI\FunctionBindings}, which supplies `$this->ffi`.
 */
trait BarcodeBindings
{
    /**
     * Generate a QR code.
     *
     * @param string $data Data to encode in QR code
     * @param int $errorCorrection Error-correction level (0=L, 1=M, 2=Q, 3=H)
     * @param int $sizePx Output bitmap edge in pixels
     * @return CData Barcode handle
     */
    public function pdfGenerateQrCode(string $data, int $errorCorrection = 1, int $sizePx = 256): CData
    {
        // C: FfiBarcodeImage *pdf_generate_qr_code(const char *data,
        //        int32_t error_correction, int32_t size_px, int32_t *err)
        // Pre-fix omitted `error_correction` AND `size_px` — `$size`
        // landed in the EC slot, `*err` landed in `size_px`, and the
        // cdylib wrote to whatever was in the actual `*err` register.
        $cData = StringMarshaller::toCString($data);
        $errorCode = $this->ffi->new('int32_t');

        try {
            $barcodeHandle = $this->ffi->pdf_generate_qr_code(
                $cData,
                $errorCorrection,
                $sizePx,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_generate_qr_code');
            return $barcodeHandle;
        } finally {
            unset($cData);
        }
    }

    /**
     * Generate a barcode.
     *
     * @param string $data Data to encode
     * @param int $format Barcode format ordinal (matches Rust BarcodeFormat enum)
     * @param int $sizePx Output bitmap edge in pixels
     * @return CData Barcode handle
     */
    public function pdfGenerateBarcode(string $data, int $format, int $sizePx = 256): CData
    {
        // C: FfiBarcodeImage *pdf_generate_barcode(const char *data,
        //        int32_t format, int32_t size_px, int32_t *err)
        // Pre-fix omitted `size_px` AND the format was passed as a
        // string instead of the int32 ordinal.
        $cData = StringMarshaller::toCString($data);
        $errorCode = $this->ffi->new('int32_t');

        try {
            $barcodeHandle = $this->ffi->pdf_generate_barcode(
                $cData,
                $format,
                $sizePx,
                FFI::addr($errorCode)
            );
            ErrorHandler::check((int) $errorCode->cdata, 'pdf_generate_barcode');
            return $barcodeHandle;
        } finally {
            unset($cData);
        }
    }

    /**
     * Get barcode image as PNG.
     *
     * @param CData $barcodeHandle Barcode handle
     * @param int $sizePx Output PNG edge in pixels
     * @return string PNG binary data
     */
    public function pdfBarcodeGetImagePng(CData $barcodeHandle, int $sizePx = 256): string
    {
        // C: uint8_t *pdf_barcode_get_image_png(handle, int32_t _size_px,
        //                                       uintptr_t *out_len, int32_t *err)
        // Pre-fix passed only `(handle, FFI::addr($sizePtr))` — `*out_len`
        // landed in `_size_px` slot, `*err` slot was register garbage.
        $outLen = $this->ffi->new('int32_t');
        $errorCode = $this->ffi->new('int32_t');
        $dataPtr = $this->ffi->pdf_barcode_get_image_png(
            $barcodeHandle,
            $sizePx,
            FFI::addr($outLen),
            FFI::addr($errorCode)
        );
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_barcode_get_image_png');
        $size = (int) $outLen->cdata;
        $bytes = FFI::string($dataPtr, $size);
        // PNG buffer is heap-allocated by the cdylib — must free.
        $this->ffi->free_bytes($this->ffi->cast('uint8_t*', $dataPtr));
        return $bytes;
    }

    /**
     * Get barcode as SVG.
     *
     * @param CData $barcodeHandle Barcode handle
     * @param int $sizePx SVG canvas edge in pixels (sizing hint)
     * @return string SVG XML string
     */
    public function pdfBarcodeGetSvg(CData $barcodeHandle, int $sizePx = 256): string
    {
        // C: char *pdf_barcode_get_svg(handle, int32_t _size_px, int32_t *err)
        $errorCode = $this->ffi->new('int32_t');
        $svg = $this->ffi->pdf_barcode_get_svg($barcodeHandle, $sizePx, FFI::addr($errorCode));
        ErrorHandler::check((int) $errorCode->cdata, 'pdf_barcode_get_svg');
        return StringMarshaller::fromCString($svg);
    }

    /**
     * Add barcode to page.
     *
     * @param CData $handle The document handle
     * @param int $pageIndex Page index
     * @param CData $barcodeHandle Barcode handle
     * @param float $x X coordinate
     * @param float $y Y coordinate
     * @param float $width Width
     * @param float $height Height
     */
    public function pdfAddBarcodeToPage(CData $handle, int $pageIndex, CData $barcodeHandle, float $x, float $y, float $width, float $height): void
    {
        $errorCode = $this->ffi->new('int');
        $this->ffi->pdf_add_barcode_to_page($handle, $pageIndex, $barcodeHandle, $x, $y, $width, $height, FFI::addr($errorCode));
        ErrorHandler::check($errorCode->cdata, 'pdf_add_barcode_to_page');
    }

    /**
     * Free barcode handle.
     *
     * @param CData $barcodeHandle The barcode handle
     */
    public function pdfBarcodeFree(CData $barcodeHandle): void
    {
        $this->ffi->pdf_barcode_free($barcodeHandle);
    }
}
